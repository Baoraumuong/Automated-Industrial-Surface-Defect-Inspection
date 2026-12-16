"""Train SSD300 and run the shared NEU-DET detection benchmark."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from dataset.neu_det import NEUDETDataset
from evaluation.metrics import AP_SCORE_FLOOR, MAX_DETECTIONS, TIMING_SCORE_THRESHOLD
from evaluation.runner import collect_detections, evaluate_splits, read_json
from evaluation.runtime import benchmark_runtime
from models import SSDAdapter, build_ssd_vgg16
from src.train_torchvision import LEGACY_SSD_MODEL_NAME, train_ssd


def _split(args, split):
    return NEUDETDataset(args.dataset_root, args.manifest, split)


def _load_checkpoint(path, split_hash):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    run = checkpoint["run"]
    if run["model"] != LEGACY_SSD_MODEL_NAME or run["split_hash"] != split_hash:
        raise ValueError("The checkpoint must be SSD-VGG16 trained with the supplied manifest")
    model = build_ssd_vgg16(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, {**run, "best_epoch": checkpoint["epoch"], "best_validation_map_50_95": checkpoint["validation_map_50_95"]}


def _train(args):
    return train_ssd(
        _split(args, "train"), _split(args, "validation"), args.checkpoint,
        device=args.device, epochs=args.epochs, seed=args.seed, learning_rate=args.lr,
        batch_size=args.batch_size, effective_batch_size=args.effective_batch_size,
        workers=args.workers, pretrained=not args.no_pretrained, use_amp=not args.no_amp,
    )


def _evaluate(args):
    validation, test = _split(args, "validation"), _split(args, "test")
    model, run = _load_checkpoint(args.checkpoint, test.split_hash)
    adapter = SSDAdapter(model, device=args.device, score_threshold=AP_SCORE_FLOOR)
    report = evaluate_splits(
        validation.coco, collect_detections(adapter, validation, batch_size=args.batch_size),
        test.coco, collect_detections(adapter, test, batch_size=args.batch_size),
    )
    return {"run": run, "evaluation_device": args.device, **report}


def _evaluate_coco(args):
    return evaluate_splits(
        read_json(args.validation_annotations), read_json(args.validation_predictions),
        read_json(args.test_annotations), read_json(args.test_predictions),
    )


def _benchmark(args):
    dataset = _split(args, args.split)
    model, run = _load_checkpoint(args.checkpoint, dataset.split_hash)
    images = [dataset[index][0] for index in range(len(dataset))]
    devices = args.devices or (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    measurements = {}
    for device in dict.fromkeys(devices):
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError(f"CUDA is unavailable for the requested {device} benchmark")
        adapter = SSDAdapter(model, device=device, score_threshold=TIMING_SCORE_THRESHOLD)
        measurements[device] = benchmark_runtime(
            adapter, images, warmup=args.warmup, runs=args.runs, repeats=args.repeats, cpu_threads=args.cpu_threads
        )
    return {
        "run": run, "split": args.split, "image_count": len(images),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "protocol": {
            "batch_size": 1, "precision": "FP32", "warmup_images": args.warmup,
            "images_per_repeat": args.runs, "repeats": args.repeats,
            "score_threshold": TIMING_SCORE_THRESHOLD, "max_detections": MAX_DETECTIONS,
            "nms_iou": model.nms_thresh,
        },
        "measurements": measurements,
    }


def _summary(args):
    reports = [read_json(path) for path in args.reports]
    runs = [report["run"] for report in reports]
    if len({run["seed"] for run in runs}) != len(runs):
        raise ValueError("Use one report per training seed")
    for key in ("model", "split_hash", "learning_rate", "input_size", "pretrained_weights", "augmentation"):
        if any(run[key] != runs[0][key] for run in runs):
            raise ValueError(f"All runs must share {key}")

    def summarize(values):
        if any(value is None for value in values):
            return {"mean": None, "std": None}
        return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else None}

    tests = [report["test"] for report in reports]
    return {
        "model": runs[0]["model"], "split_hash": runs[0]["split_hash"], "seeds": [run["seed"] for run in runs],
        "map_50": summarize([test["map_50"] for test in tests]),
        "map_50_95": summarize([test["map_50_95"] for test in tests]),
        "ap_by_class": {
            name: {metric: summarize([test["ap_by_class"][name][metric] for test in tests])
                   for metric in ("ap_50", "ap_50_95")}
            for name in tests[0]["ap_by_class"]
        },
        "operating_point": {
            metric: summarize([test["operating_point"][metric] for test in tests])
            for metric in ("precision", "recall", "f1")
        },
        "at_timing_threshold": {
            metric: summarize([report["test_at_timing_threshold"][metric] for report in reports])
            for metric in ("precision", "recall", "f1")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def dataset_command(name, help_text, handler):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--dataset-root", type=Path, default=Path("dataset/cleaned"))
        command.add_argument("--manifest", type=Path, default=Path("dataset/benchmark/manifest.json"))
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--output", type=Path, help="Write the report as JSON")
        command.set_defaults(handler=handler)
        return command

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    train = dataset_command("train", "Fine-tune SSD-VGG16 using the frozen training and validation sets", _train)
    train.add_argument("--device", default=default_device)
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--lr", type=float, default=0.003)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--effective-batch-size", type=int, default=16)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--no-pretrained", action="store_true", help="Use random initialization for an offline smoke run")
    train.add_argument("--no-amp", action="store_true")
    train.add_argument("--cpu-threads", type=int, default=4)

    evaluate = dataset_command("evaluate", "Select a validation threshold and report test accuracy", _evaluate)
    evaluate.add_argument("--device", default=default_device)
    evaluate.add_argument("--batch-size", type=int, default=4)
    evaluate.add_argument("--cpu-threads", type=int, default=4)

    coco = subparsers.add_parser("evaluate-coco", help="Evaluate saved COCO predictions from any detector")
    coco.set_defaults(handler=_evaluate_coco)
    for split in ("validation", "test"):
        coco.add_argument(f"--{split}-annotations", type=Path, required=True)
        coco.add_argument(f"--{split}-predictions", type=Path, required=True)
    coco.add_argument("--output", type=Path, help="Write the report as JSON")

    benchmark = dataset_command("benchmark", "Measure batch-one GPU and CPU inference", _benchmark)
    benchmark.add_argument("--devices", nargs="+", help="Defaults to CPU and CUDA if available")
    benchmark.add_argument("--split", choices=("validation", "test"), default="test")
    benchmark.add_argument("--warmup", type=int, default=50)
    benchmark.add_argument("--runs", type=int, default=500)
    benchmark.add_argument("--repeats", type=int, default=5)
    benchmark.add_argument("--cpu-threads", type=int, default=4)

    summary = subparsers.add_parser("summarize", help="Report accuracy mean and standard deviation across training seeds")
    summary.set_defaults(handler=_summary)
    summary.add_argument("reports", nargs="+", type=Path)
    summary.add_argument("--output", type=Path, help="Write the summary as JSON")

    args = parser.parse_args()
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint and args.output and checkpoint.resolve() == args.output.resolve():
        parser.error("Use different paths for the checkpoint and report")
    if args.command in ("train", "evaluate"):
        if args.cpu_threads < 1:
            parser.error("CPU thread count must be positive")
        torch.set_num_threads(args.cpu_threads)
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    result = args.handler(args)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Report written to {args.output}")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
