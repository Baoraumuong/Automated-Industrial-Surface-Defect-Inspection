"""Train YOLOv8s with a P2 head and either CIoU or EIoU regression."""

import argparse
import gc
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.metrics import _prepare_inputs, select_score_threshold
from evaluation.validation_diagnostics import traced_matches
from src.artifacts import read_json, sha256_path, write_bytes, write_csv, write_json
from src.config import ROOT
from src.overnight import configure, environment
from src.overnight_compare import CONFIDENCE, measure, plots
from src.overnight_protocol import (
    EIOU_VAL,
    HISTORICAL,
    SPLIT,
    export_validation,
    prepare_view,
    require_digest,
    specification,
    verify_inputs,
)
from src.validation_capture import validation_samples


def controls(archive, hybrid, p2):
    """Load verified prior validation exports only. The P2-only run is optional."""
    for name in ("training.json", "val.json"):
        require_digest(archive / name, HISTORICAL[name])
    if not hybrid:
        return {"YOLOv8s": read_json(archive / "val.json")}
    require_digest(archive / "eiou-val.json", EIOU_VAL)
    rows = {"Baseline": read_json(archive / "val.json"), "EIoU": read_json(archive / "eiou-val.json")}
    if p2 is not None:
        spec = read_json(p2 / "spec.json")
        if (
            spec.get("architecture") != "yolov8s-neu-p2"
            or spec["regression"] != "ciou"
            or spec["manifest_sha256"] != SPLIT
            or spec["smoke"]
        ):
            raise ValueError("Expected a completed four-scale CIoU run on the same split")
        require_digest(p2 / "val.json", read_json(p2 / "completed.json")["predictions_sha256"])
        rows["P2"] = read_json(p2 / "val.json")
    return rows


def compare(folder, archive, records, variant, predictions, history):
    samples = validation_samples()
    baseline = next(iter(records))
    records = {**records, variant: predictions}
    curves, metrics = {}, {}
    target = None
    for label, detections in records.items():
        gt, kept = _prepare_inputs(samples.coco, detections)
        row, _, curves[label] = measure(gt, kept, target)
        if target is None:
            target = row["Fixed TP"]
        _, matches = traced_matches(gt, kept, CONFIDENCE)
        for low, high in ((0, 20), (20, 40), (40, 201)):
            ids = [a["id"] for a in gt["annotations"] if low <= min(a["bbox"][2:]) < high]
            key = f"Fixed short side {low}-{high - 1} px"
            row[f"{key} references"] = len(ids)
            row[f"{key} recall (%)"] = 100 * sum(i in matches for i in ids) / len(ids) if ids else None
        selected = select_score_threshold(gt, kept)
        row["Best macro F1 threshold"] = selected["score_threshold"]
        row["Best macro F1 (%)"] = sum(c["f1"] for c in selected["by_class"].values()) / 6
        metrics[label] = row

    table = []
    for key, base in metrics[baseline].items():
        item = {"metric": key, **{name: row[key] for name, row in metrics.items()}}
        if variant == "YOLOv8s-P2":
            value = item[variant]
            item["delta"] = value - base if base is not None and value is not None else None
        table.append(item)
    write_csv(folder / "comparison.csv", table)
    pair = (baseline, variant)
    histories = {baseline: read_json(archive / "training.json")["history"], variant: history}
    plots(folder, samples, {k: curves[k] for k in pair}, histories, {k: records[k] for k in pair})
    return {name: row["mAP50:95 (%)"] for name, row in metrics.items()}


def main(*, hybrid=False):
    kind = "hybrid" if hybrid else "p2"
    label = "Hybrid" if hybrid else "YOLOv8s-P2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, default=ROOT / "outputs" / f"{kind}-runs")
    parser.add_argument("--run-id", default=f"seed42-{kind}-01")
    parser.add_argument("--batch", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--initial", type=Path, default=ROOT / "coco/yolov8s.pt")
    parser.add_argument(
        "--archive" if hybrid else "--baseline", dest="archive", type=Path, default=ROOT / "historical"
    )
    parser.set_defaults(p2=None)
    if hybrid:
        parser.add_argument("--p2", type=Path, help="Optional completed P2-only result folder")
    parser.add_argument(
        "--no-controls", action="store_true", help="Train and export without archived comparisons"
    )
    parser.add_argument("--launch", action="store_true", help="Train the full model on a GPU")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.run_id):
        parser.error("Use a simple run ID")
    smoke = not args.launch
    gpu = torch.cuda.is_available()
    if not gpu and args.launch:
        parser.error("Select a GPU runtime in Colab for the full experiment")
    device = "cuda:0" if gpu else "cpu"
    stage = f"smoke-gpu-{args.batch}" if gpu else "smoke-cpu"
    local = ROOT / "outputs" / kind / args.run_id / (stage if smoke else "full")
    folder = local / "checkpoints" if smoke else args.drive.resolve() / args.run_id / kind
    if not gpu:
        os.environ["YOLO_OFFLINE"] = "true"
    configure(local)
    from ultralytics.nn.tasks import load_checkpoint

    from src.overnight_train import train_condition
    from src.yolov8s_hybrid import HybridTrainer, check_hybrid
    from src.yolov8s_p2 import ARCHITECTURE, P2Trainer, check_p2

    initial = args.initial.resolve()
    verify_inputs(initial)
    prior_runs = None if smoke or args.no_controls else controls(args.archive, hybrid, args.p2)
    spec = specification("E1" if hybrid else "B0", smoke=smoke, gpu=gpu)
    spec["architecture"] = "yolov8s-neu-p2"
    sources = [ARCHITECTURE, ROOT / "src/yolov8s_p2.py", Path(__file__)]
    if hybrid:
        sources.append(ROOT / "src/yolov8s_hybrid.py")
    for path in sources:
        spec["source"][path.name] = sha256_path(path)
    if gpu:
        spec["args"]["batch"] = args.batch
    print(label, device, spec["args"]["imgsz"], "px, batch", spec["args"]["batch"])
    state = train_condition(
        folder,
        spec,
        prepare_view(local, spec),
        initial,
        local / "native",
        device,
        pause=smoke,
        trainer_class=HybridTrainer if hybrid else P2Trainer,
    )
    if not state["finished"]:
        if smoke and state["epoch"] == 1:
            print("First smoke epoch committed. Repeat this command to verify resume.")
            return
        raise RuntimeError("Training interrupted. Resume with the same run ID.")
    gc.collect()
    torch.cuda.empty_cache()
    best = folder / state["best"]
    model, _ = load_checkpoint(best)
    check = check_hybrid if hybrid else check_p2
    check(model)
    with torch.inference_mode():
        decoded, raw = model.eval()(torch.zeros(1, 3, 640, 640))
        grids = [x.shape[-1] for x in raw]
        if grids != [160, 80, 40, 20] or decoded.shape != (1, 10, 34000):
            raise RuntimeError("Unexpected four-scale prediction shape")
    summary = {
        "best_epoch": state["best_epoch"],
        "epochs": state["epoch"],
        "grids": grids,
        "parameters": sum(p.numel() for p in model.parameters()),
        "regression": spec["regression"],
        "environment": environment(),
        "best_sha256": state["best_sha256"],
    }
    if smoke:
        if state["epoch"] != 2 or state["updates"] < 1 or len(state["batch_seconds"]) != 4:
            raise RuntimeError("Expected two smoke epochs and four training batches")
        expected = "EfficientBboxLoss" if hybrid else "BboxLoss"
        for start in (0, 1):
            if read_json(folder / f"first-step-{start}.json")["box"] != expected:
                raise RuntimeError(f"{expected} missing before or after resume")
        records = export_validation(best, folder / "val.json", device, smoke=True)
        summary.update(detections=len(records), batch_seconds=state["batch_seconds"])
        write_json(folder / "smoke.json", summary)
    else:
        published = folder / ("yolov8s-p2-eiou-best.pt" if hybrid else "yolov8s-p2-best.pt")
        write_bytes(published, best.read_bytes())
        require_digest(published, state["best_sha256"])
        write_csv(folder / "history.csv", state["history"])
        path = folder / "val.json"
        done = folder / "completed.json"
        prior = read_json(done) if done.exists() else {}
        if (
            prior.get("best_sha256") == state["best_sha256"]
            and path.is_file()
            and prior.get("predictions_sha256") == sha256_path(path)
        ):
            records = read_json(path)
        else:
            with TemporaryDirectory(dir=local) as scratch:
                records = export_validation(published, Path(scratch) / "val.json", device)
            write_json(path, records)
        summary["predictions_sha256"] = sha256_path(path)
        if prior_runs:
            summary["validation_map"] = compare(
                folder, args.archive, prior_runs, label, records, state["history"]
            )
        write_json(done, summary)
    print("Verified", label, summary, folder)


if __name__ == "__main__":
    main()
