import json
from pathlib import Path
import shutil

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "dataset" / "benchmark" / "manifest.json"
CLEANED = ROOT / "dataset" / "cleaned"
OUTPUT = ROOT / "dataset" / "yolov8_p2"


def prepare_dataset():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists; remove or rename it before regenerating."
        )

    splits = ("train", "validation", "test")
    annotations = {}
    for annotation in manifest["annotations"]:
        annotations.setdefault(annotation["image_id"], []).append(annotation)

    OUTPUT.mkdir(parents=True)
    for image in manifest["images"]:
        split = image["split"]
        if split not in splits:
            raise ValueError(f"Unknown split: {split}")

        parts = Path(image["file_name"]).parts
        if len(parts) < 3 or parts[1] != "images" or parts[0] != split:
            raise ValueError(f"Unexpected manifest image path: {image['file_name']}")

        relative_image = Path(*parts[2:])
        source = CLEANED / Path(*parts)
        destination = OUTPUT / "images" / split / relative_image
        label_path = (
            OUTPUT / "labels" / split / relative_image.with_suffix(".txt")
        )

        destination.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

        width, height = image["width"], image["height"]
        rows = []
        for annotation in annotations.get(image["id"], []):
            class_id = annotation["category_id"] - 1
            x, y, box_width, box_height = annotation["bbox"]
            center_x = (x + box_width / 2) / width
            center_y = (y + box_height / 2) / height
            rows.append(
                f"{class_id} {center_x:.6f} {center_y:.6f} "
                f"{box_width / width:.6f} {box_height / height:.6f}"
            )
        label_path.write_text("\n".join(rows), encoding="utf-8")

    categories = sorted(manifest["categories"], key=lambda item: item["id"])
    if [item["id"] for item in categories] != list(range(1, len(categories) + 1)):
        raise ValueError("Manifest category IDs must be contiguous and start at 1.")

    data = {
        "path": str(OUTPUT.resolve()),
        "train": "images/train",
        "val": "images/validation",
        "test": "images/test",
        "names": [item["name"] for item in categories],
    }
    data_yaml = OUTPUT / "data.yaml"
    # JSON is valid YAML and avoids an extra YAML-writing dependency.
    data_yaml.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data_yaml


if __name__ == "__main__":
    data_yaml = prepare_dataset()
    model = YOLO(str(ROOT / "models" / "yolov8s-p2.yaml"))
    model.load("yolov8s.pt")
    model.train(
        data=str(data_yaml),
        imgsz=640,
        epochs=100,
        batch=4,
        seed=42,
        deterministic=True,
        workers=0,
        project=str(ROOT / "runs" / "detect"),
        name="yolov8s-p2-seed42",
    )