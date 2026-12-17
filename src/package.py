"""Build the source submission or a data-bearing Colab bundle."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from dataset.data import index_files
from src.artifacts import atomic_writer, read_json, sha256_path
from src.config import DATA, ROOT, processed

ARCHIVES = {
    "code": "neu-det-code.zip",
    "benchmark": "neu-det-colab.zip",
    "overnight": "YOLOv8s_overnight.zip",
    "p2": "YOLOv8s_P2.zip",
    "hybrid": "YOLOv8s_Hybrid.zip",
}


def source_files():
    """Include source by directory and extension, independent of the Git index."""
    files = {name: ROOT / name for name in ("README.md", "requirements.txt", "app.py", ".gitignore")}
    for pattern in (
        "configs/*.yaml",
        "dataset/*.py",
        "evaluation/*.py",
        "models/*.py",
        "src/*.py",
        "report/*.py",
        "tests/*.py",
        "notebooks/*.ipynb",
    ):
        for path in ROOT.glob(pattern):
            files[path.relative_to(ROOT).as_posix()] = path
    return files


def experiment_files(kind, initial, archive):
    """Bind each experiment to the original split, weights and validation controls."""
    from src.overnight_protocol import COCO, EIOU_VAL, HISTORICAL, SPLIT, require_digest

    data = processed(False)
    require_digest(initial, COCO)
    require_digest(data / "splits.json", SPLIT)
    files = {"coco/yolov8s.pt": initial, "data/processed/splits.json": data / "splits.json"}
    controls = {
        "training.json": archive / "metrics/yolov8s_training.json",
        "val.json": archive / "predictions/yolov8s_val_preds.json",
    }
    if kind == "overnight":
        controls["best.pt"] = archive / "checkpoints/yolov8s.pt"
        if not controls["val.json"].exists():
            del controls["val.json"]
    if kind == "hybrid":
        controls["eiou-val.json"] = ROOT / "runs/seed42-ciou-eiou-01/E1/val.json"
    for name, path in controls.items():
        require_digest(path, EIOU_VAL if name == "eiou-val.json" else HISTORICAL[name])
        files[f"historical/{name}"] = path
    for split in ("train", "val"):
        coco = data / "coco" / f"{split}.json"
        files[coco.relative_to(ROOT).as_posix()] = coco
        for image in read_json(coco)["images"]:
            for directory, suffix in (("images", "jpg"), ("labels", "txt")):
                path = data / "yolo" / directory / split / f"{image['id']}.{suffix}"
                files[path.relative_to(ROOT).as_posix()] = path
    return files


def package(kind, destination, *, initial=None, archive=None):
    if destination.exists():
        raise FileExistsError(f"Choose a fresh --output path. Already present: {destination}")
    files = source_files()
    if kind == "benchmark":
        raw = ROOT / DATA["raw"] / "NEU-DET"
        for folder, suffixes in (("images", {".jpg", ".jpeg"}), ("annotations", {".xml"})):
            for path in index_files(raw, folder, suffixes).values():
                files[path.relative_to(ROOT).as_posix()] = path
    elif kind != "code":
        files.update(experiment_files(kind, initial, archive))
    with atomic_writer(destination) as stream, ZipFile(stream, "w", ZIP_DEFLATED) as bundle:
        for name, path in sorted(files.items()):
            bundle.write(path, name)
    print(f"{destination} ({len(files)} files) SHA-256 {sha256_path(destination)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=ARCHIVES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--initial", type=Path, default=ROOT / "coco/yolov8s.pt")
    parser.add_argument("--archive", type=Path, default=ROOT / "runs/outputs")
    args = parser.parse_args()
    package(
        args.kind, args.output or ROOT / ARCHIVES[args.kind], initial=args.initial, archive=args.archive
    )
