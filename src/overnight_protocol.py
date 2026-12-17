"""Frozen inputs and validation-only IO for the one-night YOLOv8s comparison."""

from importlib.metadata import version
from pathlib import Path
from shutil import copyfile

import torch
import yaml

from evaluation.metrics import average_precision
from evaluation.runner import collect_detections
from src.artifacts import read_json, sha256_path, write_json
from src.config import CLASSES, MODELS, ROOT, config, processed
from src.detectors import Detector
from src.samples import Samples, split_hash
from src.validation_capture import ULTRALYTICS_VERSION, validation_samples
from src.validation_dataset_audit import audit_dataset

SPLIT = "b7551affa06eb9101676af24aedecbd9a1d418f44abbb3ad51f3cc5ddf9ec4da"
COCO = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"
HISTORICAL = {
    "best.pt": "6dc6052eeb3edeacc448ee290c8705641b2fed752dbbe9e4293396367242502e",
    "training.json": "64a60ff250bb0f01f674a99af8e80ecb05999e8a866d9b4cdc38726dcc1975b0",
    "val.json": "b840c3cb6740a2f44cff506d72b3b59bc79a218a6d3ac5c038673c5af647f28f",
}
EIOU_VAL = "6a04eb4d05bfd9de7cd2908bae797a0b4160777734cae8dd5b40b53a21c0cbe5"
BRANCHES = {"B0": "ciou", "E1": "eiou"}


def require_digest(path, digest):
    if not path.is_file() or sha256_path(path) != digest:
        raise ValueError(
            f"Missing or unexpected file {path}. Check the input path and SHA-256 against the recorded run."
        )


def verify_inputs(initial):
    if version("ultralytics") != ULTRALYTICS_VERSION or version("pycocotools") != "2.0.11":
        raise ValueError("Use ultralytics 8.3.221 and pycocotools 2.0.11")
    require_digest(initial, COCO)
    if split_hash(False) != SPLIT or MODELS["yolov8s"]["nms"] != 0.70:
        raise ValueError("Frozen grouped split or YOLO NMS settings differ")
    audit = audit_dataset(processed(False), development_only=True)
    for split, expected in (("train", (1259, 2947)), ("val", (270, 604))):
        row = audit["splits"][split]
        if (row["images"], row["boxes"]) != expected or audit["groups"] != 1780:
            raise ValueError(f"Unexpected grouped split counts for {split}")
    validation_samples()
    return audit


def specification(label, smoke=False, gpu=True):
    args = config("overnight")
    if smoke:
        args.update(epochs=2, close_mosaic=0, amp=gpu, batch=8 if gpu else 2, imgsz=640 if gpu else 160)
    return {
        "regression": BRANCHES[label],
        "smoke": smoke,
        "args": args,
        "initial_sha256": COCO,
        "manifest_sha256": SPLIT,
        "ultralytics": ULTRALYTICS_VERSION,
        "source": {
            name: sha256_path(ROOT / "src" / name)
            for name in ("overnight_loss.py", "overnight_train.py", "overnight_protocol.py")
        },
    }


def prepare_view(local, spec):
    # Use explicit file lists, excluding any unrelated files in a prepared directory.
    base = processed(False) / "yolo"
    view = local.resolve() / "view"
    view.mkdir(parents=True, exist_ok=True)
    settings = {"path": str(view), "names": CLASSES}
    for split in ("train", "val"):
        images = Samples(split, False).images
        if spec["smoke"]:
            images = images[: 2 * spec["args"]["batch"] if split == "train" else 4]
        paths = []
        for item in images:
            image = base / "images" / split / f"{item['id']}.jpg"
            if spec["smoke"]:
                for kind, suffix in (("images", ".jpg"), ("labels", ".txt")):
                    relative = Path(kind) / split / image.with_suffix(suffix).name
                    (view / relative).parent.mkdir(parents=True, exist_ok=True)
                    copyfile(base / relative, view / relative)
                image = view / "images" / split / image.name
            paths.append(str(image))
        index = view / f"{split}.txt"
        index.write_text("\n".join(paths) + "\n", encoding="utf-8")
        settings[split] = index.name
    path = view / "data.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


def export_validation(checkpoint, path, device, smoke=False):
    if path.exists():
        return read_json(path)
    samples = validation_samples()
    if smoke:
        samples.images = samples.images[:4]
    detector = Detector.load("yolov8s", checkpoint, device)
    if list(detector.model.names.items()) != list(enumerate(CLASSES)):
        raise ValueError("Expected six NEU-DET classes in canonical order")
    records = collect_detections(detector, samples, batch_size=1)
    write_json(path, records)
    return records


def verify_baseline(baseline, destination, device):
    for name in ("best.pt", "training.json"):
        require_digest(baseline / name, HISTORICAL[name])
    report = read_json(baseline / "training.json")
    recipe = report["recipe"]
    if recipe != {
        "model": "yolov8s",
        "variant": "baseline",
        "seed": 42,
        "split": SPLIT,
        "cfg": MODELS["yolov8s"],
        "smoke": False,
    }:
        raise ValueError("Baseline training recipe differs")
    history = report["history"]
    peak = max(history, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    if len(history) != 80 or int(peak["epoch"]) != 79 or float(peak["metrics/mAP50-95(B)"]) != 0.43841:
        raise ValueError("Baseline training history differs")
    checkpoint = torch.load(baseline / "best.pt", map_location="cpu", weights_only=False)
    args = checkpoint["train_args"]
    expected = dict(config("overnight"), warmup_bias_lr=0.0, model="yolov8s.pt")
    diff = {key: (value, args.get(key)) for key, value in expected.items() if args.get(key) != value}
    if (
        diff
        or checkpoint["version"] != ULTRALYTICS_VERSION
        or list(checkpoint["model"].names.values()) != CLASSES
    ):
        raise ValueError(f"Baseline checkpoint metadata differs {diff}")
    if (baseline / "val.json").exists():
        require_digest(baseline / "val.json", HISTORICAL["val.json"])
        predictions = read_json(baseline / "val.json")
    else:
        predictions = export_validation(
            baseline / "best.pt", destination / "regenerated_val.json", device
        )
    ap = average_precision(validation_samples().coco, predictions)
    if abs(ap["map_50_95"] - 41.71042) > 0.02:
        raise ValueError(f"Historical validation mismatch {ap['map_50_95']}")
    return predictions, history
