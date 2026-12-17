"""Preflight, recover and evaluate the one-night experiment. Launch is opt-in."""

import argparse
import gc
import os
import platform
import re
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

import torch

from src.artifacts import read_json, sha256_path, write_json
from src.config import ROOT
from src.detectors import setup
from src.overnight_compare import compare, update_log
from src.overnight_protocol import (
    BRANCHES,
    HISTORICAL,
    export_validation,
    prepare_view,
    specification,
    verify_baseline,
    verify_inputs,
)


def environment():
    packages = {}
    for name in (
        "ultralytics",
        "torch",
        "torchvision",
        "numpy",
        "pycocotools",
        "opencv-python",
        "albumentations",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def configure(local):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    local.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(local / "config")
    os.environ["MPLCONFIGDIR"] = str(local / "matplotlib")
    os.environ["WANDB_MODE"] = "disabled"
    setup()
    from ultralytics import settings

    settings.update(
        {
            key: False
            for key in ("wandb", "mlflow", "comet", "hub", "tensorboard", "clearml", "neptune", "dvc")
            if key in settings
        }
    )


def plan_run(folder, baseline, initial, mode, device):
    from src.overnight_train import checkpoint_state

    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder) as probe:
        probe.write(b"Drive write probe")
        probe.flush()
    audit = verify_inputs(initial)
    write_json(folder / "split.json", audit)
    specs = {label: specification(label) for label in BRANCHES}
    diff = {
        key: [specs["B0"][key], specs["E1"][key]]
        for key in specs["B0"]
        if specs["B0"][key] != specs["E1"][key]
    }
    if diff != {"regression": ["ciou", "eiou"]}:
        raise RuntimeError(f"Unexpected condition differences {diff}")
    print("B0 / E1 training config diff", diff, flush=True)
    print(
        "AdamW 0.001, betas 0.9/0.999, nbs 64, batch 8, CUDA AMP, 640 px, seed 42, 80 epochs, patience 20, close_mosaic 10"
    )
    manifest = folder / "plan.json"
    prior = read_json(manifest) if manifest.exists() else None
    if prior and mode == "reuse" and not prior["reuse"]:
        raise ValueError("This ID belongs to a fresh pair. Restore its mode or choose a new ID.")
    reuse = mode != "pair" and (prior is None or prior["reuse"])
    if reuse:
        try:
            records, history = verify_baseline(baseline, folder / "B0", device)
        except (ValueError, FileNotFoundError) as error:
            if prior or mode == "reuse":
                raise
            print(
                f"Historical baseline unavailable ({error}). AUTO will train a fresh matched B0 and E1.",
                flush=True,
            )
            reuse = False
    control = "Historical CIoU B0, native best epoch 79" if reuse else "Fresh same-recipe CIoU B0"
    plan = {
        "run_id": folder.name,
        "reuse": reuse,
        "control": control,
        "specs": specs,
        "diff": diff,
        "baseline_hashes": HISTORICAL if reuse else {},
        "native_best": "maximum native mAP50:95, latest tie",
        "export": {
            "split": "val",
            "floor": 0.001,
            "max_det": 100,
            "nms": 0.70,
            "match_iou": 0.50,
            "confidence": 0.31,
        },
        "runtime_versions": environment()["packages"],
    }
    if prior and plan != prior:
        raise ValueError(
            "Incompatible plan, source files or runtime versions. Restore the previous setup or change RUN_ID."
        )
    if not prior and any((folder / label / "progress.json").exists() for label in BRANCHES):
        raise ValueError("A run with checkpoints requires its original plan.json")
    if not prior:
        write_json(manifest, plan)
    if reuse:
        write_json(folder / "B0" / "val.json", records)
        write_json(folder / "B0" / "history.json", history)
    remaining = {}
    for label, spec in specs.items():
        if label == "B0" and reuse:
            continue
        state = checkpoint_state(folder / label, spec)
        if not state.get("finished"):
            remaining[label] = spec["args"]["epochs"] - state.get("epoch", 0)
    print(control, "· remaining training epochs (maximum)", remaining, flush=True)
    return plan, remaining


def gpu_probe(local, initial, remaining, hours):
    from torchvision.ops import nms

    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]], device="cuda")
    nms(boxes, torch.ones(1, device="cuda"), 0.7)
    smoke = local / "smoke"
    command = [
        sys.executable,
        "-m",
        "src.overnight_smoke",
        "--folder",
        str(smoke),
        "--initial",
        str(initial),
        "--device",
        "cuda:0",
    ]
    if not all((smoke / label / "smoke.json").exists() for label in BRANCHES):
        for step in (1, 2):
            print(f"GPU smoke stage {step}/2", flush=True)
            subprocess.run(command, check=True, cwd=ROOT)
    timings = {}
    for label in BRANCHES:
        result = read_json(smoke / label / "smoke.json")
        if result["batches"] != 4 or result["updates"] < 1:
            raise RuntimeError("GPU smoke did not complete successfully")
        # Skip the first (warm-up) minibatch in each fresh interpreter.
        timings[label] = result["timings"][1::2]
    total_low = total_high = 0
    for label, epochs in remaining.items():
        seconds = timings[label]
        # 158 batches/epoch. Include validation, file transfers and checkpoint writes.
        low = (158 * median(seconds) * 1.10 + 5) * epochs / 60
        high = (158 * max(seconds) * 1.50 + 15) * epochs / 60
        total_low += low
        total_high += high
        print(
            f"{label} approximate remaining minutes {low:.0f}–{high:.0f}, timed GPU batches {seconds}"
        )
    reserve = 15
    print(
        f"Conservative plan including {reserve} min final evaluation reserve: "
        f"{total_low + reserve:.0f}–{total_high + reserve:.0f} min. Budget {hours * 60:.0f} min."
    )
    if total_high + reserve > hours * 60:
        print(
            "WARNING — estimated duration exceeds the budget. Settings stay fixed. Resume with this run ID if disconnected."
        )
    return {
        "timed_batches_seconds": timings,
        "reserve_minutes": reserve,
        "hours": hours,
        "estimated_minutes": [total_low + reserve, total_high + reserve],
    }


def finish(folder, plan, initial, local, device):
    from src.overnight_train import train_condition

    completed = folder / "completed.json"
    products = (
        "comparison.csv",
        "comparison.md",
        "paired_examples.png",
        "validation_curves.png",
        "associations.json",
        "bottleneck_analysis.md",
    )
    if completed.exists() and all((folder / name).is_file() for name in products):
        stored = read_json(completed)
        if all(sha256_path(folder / name) == stored["artifacts"][name] for name in products):
            print("Verified completed comparison", folder)
            return
    predictions, histories, stages = {}, {}, {}
    for label, spec in plan["specs"].items():
        condition = folder / label
        path = condition / "val.json"
        if label == "B0" and plan["reuse"]:
            history = read_json(condition / "history.json")
            checkpoint_hash = HISTORICAL["best.pt"]
            best_epoch = 79
        else:
            view = prepare_view(local, spec)
            state = train_condition(condition, spec, view, initial, local / "native", device)
            if not state["finished"]:
                raise RuntimeError(f"{label} stopped before a completed native run")
            history = state["history"]
            best_epoch = state["best_epoch"]
            checkpoint_hash = state["best_sha256"]
            gc.collect()
            torch.cuda.empty_cache()
            provenance = condition / "export.json"
            if path.exists() and provenance.exists():
                expected = {"checkpoint": checkpoint_hash, "predictions": sha256_path(path)}
                if read_json(provenance) != expected:
                    raise ValueError(f"Incompatible cached validation export for {label}")
            else:
                export_validation(condition / state["best"], path, device)
                write_json(
                    provenance, {"checkpoint": checkpoint_hash, "predictions": sha256_path(path)}
                )
        predictions[label] = read_json(path)
        histories[label] = history
        stages[label] = {
            "best_epoch": best_epoch,
            "epochs": len(history),
            "checkpoint_sha256": checkpoint_hash,
            "validation_sha256": sha256_path(path),
        }
    report = compare(folder, predictions, histories, plan["control"])
    update_log(folder, report, plan["control"])
    write_json(
        completed,
        {
            "stages": stages,
            "environment": environment(),
            "artifacts": {name: sha256_path(folder / name) for name in products},
        },
    )
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT / "historical")
    parser.add_argument("--initial", type=Path, default=ROOT / "coco/yolov8s.pt")
    parser.add_argument("--mode", choices=["auto", "reuse", "pair"], default="auto")
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.run_id) or not 0 < args.hours < 1000:
        parser.error("Use a simple run ID and a positive hour budget")
    folder = args.drive.resolve() / args.run_id
    local = ROOT / "outputs" / "overnight" / args.run_id
    configure(local)
    runtime = environment()
    print(runtime, flush=True)
    device = "cuda:0" if runtime["gpu"] else "cpu"
    plan, remaining = plan_run(
        folder, args.baseline.resolve(), args.initial.resolve(), args.mode, device
    )
    if remaining and not runtime["gpu"]:
        write_json(
            folder / "preflight.json", {"runtime": runtime, "estimate": None, "remaining": remaining}
        )
        if args.launch:
            raise RuntimeError("Select a GPU runtime in Colab, then Run all. CPU training is disabled.")
        print(
            "CPU preflight complete. Select a GPU runtime for the mandatory timed smoke before launch."
        )
        return
    estimate = {}
    if remaining:
        if shutil.disk_usage(local).free < 2_000_000_000:
            raise RuntimeError("Free at least 2 GB on the local runtime before training")
        estimate = gpu_probe(local, args.initial.resolve(), remaining, args.hours)
    write_json(
        folder / "preflight.json", {"runtime": runtime, "estimate": estimate, "remaining": remaining}
    )
    if not args.launch:
        print("Preflight complete. Full training remains disabled.")
        return
    finish(folder, plan, args.initial.resolve(), local, device)


if __name__ == "__main__":
    main()
