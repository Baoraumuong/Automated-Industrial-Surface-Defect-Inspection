"""Unified NEU-DET Surface Defect Detection Benchmark CLI.
End-to-End Pipeline Workflow:
  1. Prepare   : Audit raw NEU-DET images, enforce leak-free grouped splits, and
                 export standardized COCO & YOLO formats (`data/processed/`).
                 Example: python main.py prepare

  2. Train     : Fine-tune baseline detectors (`retinanet`, `fasterrcnn`, `ssd300`,
                 `yolov8s`, `yolov8m`) and save checkpoints (`outputs/checkpoints/`).
                 Example: python main.py train --model retinanet --variant baseline

  3. Evaluate  : Export validation/test COCO predictions, pick the optimal F1
                 confidence threshold on validation, and score held-out test AP.
                 Example: python main.py evaluate --model retinanet

  4. Benchmark : Measure batch-1 CPU/CUDA throughput (FPS), p50/p95 latency,
                 parameter count, checkpoint size, and peak VRAM.
                 Example: python main.py benchmark --model retinanet

  5. Ablation  : Select the top baseline detector and evaluate `baseline`,
                 `minimal`, and `domain` augmentation variants.
                 Example: python main.py ablation

  6. Report    : Compile CSV/Markdown summary tables and publication figures
                 Example: python main.py report

Tip: Append `--smoke-test` to any step above for a fast 1-epoch verification run.
"""


import argparse
from pathlib import Path
import subprocess
import sys

from src.benchmark_efficiency import benchmark
from src.config import DATA, MODELS, ROOT, VARIANTS
from src.detectors import auto_device
from src.evaluate import evaluate
from src.export_predictions import export
from src.generate_report import generate
from src.prepare_data import prepare
from src.run_ablation import run as run_ablation


def _cmd_prepare(args):
    prepare(args.raw, args.smoke_test)


def _cmd_train(args):
    trainer = "train_yolo.py" if args.model.startswith("yolo") else "train_torchvision.py"
    cmd = [
        sys.executable,
        str(ROOT / "src" / trainer),
        "--model",
        args.model,
        "--variant",
        args.variant,
        "--device",
        args.device,
    ]
    if args.smoke_test:
        cmd.append("--smoke-test")
    subprocess.run(cmd, check=True)


def _cmd_export(args):
    export(args.model, args.variant, args.smoke_test, args.device)


def _cmd_evaluate(args):
    if not args.skip_export:
        export(args.model, args.variant, args.smoke_test, args.device)
    evaluate(args.model, args.variant, args.smoke_test)


def _cmd_benchmark(args):
    targets = [args.model] if args.model else list(MODELS)
    for name in targets:
        benchmark(name, args.smoke_test)


def _cmd_ablation(args):
    run_ablation(args.top_model, args.smoke_test, args.device)


def _cmd_report(args):
    generate(args.smoke_test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    device_default = auto_device()
    model_choices = tuple(MODELS)

    def add_common(cmd, require_model=True):
        cmd.add_argument("--smoke-test", action="store_true", help="Run a 1-epoch verification pass")
        if require_model:
            cmd.add_argument("--model", choices=model_choices, required=True)
            cmd.add_argument("--variant", choices=VARIANTS, default="baseline")

    # Prepare
    p_prep = subparsers.add_parser("prepare", help="Audit raw NEU-DET and export COCO/YOLO splits")
    default_raw = ROOT / DATA["raw"]
    p_prep.add_argument(
        "--raw",
        type=Path,
        default=default_raw if any(default_raw.rglob("*.xml")) else ROOT / "dataset" / "raw",
    )
    add_common(p_prep, require_model=False)
    p_prep.set_defaults(handler=_cmd_prepare)

    # Train (automatically routes to src/train_torchvision.py or src/train_yolo.py)
    p_train = subparsers.add_parser("train", help="Train any Torchvision or YOLOv8 detector")
    add_common(p_train, require_model=True)
    p_train.add_argument("--device", default=device_default)
    p_train.set_defaults(handler=_cmd_train)

    # Export
    p_exp = subparsers.add_parser("export", help="Export validation and test COCO predictions")
    add_common(p_exp, require_model=True)
    p_exp.add_argument("--device", default=device_default)
    p_exp.set_defaults(handler=_cmd_export)

    # Evaluate (exports predictions automatically unless --skip-export is passed)
    p_eval = subparsers.add_parser("evaluate", help="Select validation threshold and score test split")
    add_common(p_eval, require_model=True)
    p_eval.add_argument("--device", default=device_default)
    p_eval.add_argument("--skip-export", action="store_true", help="Reuse existing *_preds.json files")
    p_eval.set_defaults(handler=_cmd_evaluate)

    # Benchmark
    p_bench = subparsers.add_parser("benchmark", help="Measure batch-1 CPU/CUDA FPS and latency")
    p_bench.add_argument("--model", choices=model_choices, default=None, help="Defaults to all models")
    add_common(p_bench, require_model=False)
    p_bench.set_defaults(handler=_cmd_benchmark)

    # 6. ablation
    p_abl = subparsers.add_parser("ablation", help="Run augmentation ablation on the top model")
    p_abl.add_argument("--top-model", choices=model_choices, default=None)
    p_abl.add_argument("--device", default=device_default)
    add_common(p_abl, require_model=False)
    p_abl.set_defaults(handler=_cmd_ablation)

    # 7. report
    p_rep = subparsers.add_parser("report", help="Generate summary tables and figures")
    add_common(p_rep, require_model=False)
    p_rep.set_defaults(handler=_cmd_report)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
