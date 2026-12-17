"""Verify the prepared grouped split against its COCO and YOLO exports."""

from collections import Counter, defaultdict
from hashlib import sha256

from PIL import Image

from dataset.neu_det import coco_view
from src.artifacts import read_json, sha256_path
from src.config import CLASSES
from src.prepare_data import verify_split_isolation


def audit_dataset(root, *, development_only=False):
    manifest_path = root / "splits.json"
    manifest = read_json(manifest_path)
    verify_split_isolation(manifest)
    if len({image["id"] for image in manifest["images"]}) != len(manifest["images"]):
        raise ValueError("Manifest contains duplicate image IDs")
    categories = manifest["categories"]
    if [(category["id"], category["name"]) for category in categories] != list(enumerate(CLASSES, 1)):
        raise ValueError("Manifest category order differs from the configured benchmark")
    image_metadata = {image["id"]: image for image in manifest["images"]}
    splits = {}
    for split, manifest_split in (("train", "train"), ("val", "validation"), ("test", "test")):
        if development_only and split == "test":
            continue
        coco_path = root / "coco" / f"{split}.json"
        actual = read_json(coco_path)
        expected = coco_view(manifest, manifest_split)
        for image in expected["images"]:
            image["file_name"] = f"yolo/images/{split}/{image['id']}.jpg"
        if any(actual[field] != expected[field] for field in ("images", "annotations", "categories")):
            raise ValueError(f"COCO export for {split} differs from the manifest")
        by_image = defaultdict(list)
        for annotation in actual["annotations"]:
            by_image[annotation["image_id"]].append(annotation)
        if split in ("train", "val"):
            for image in actual["images"]:
                source = root / image["file_name"]
                reference = image_metadata[image["id"]]
                if sha256_path(source) != reference["image_sha256"]:
                    raise ValueError(f"Image bytes differ from manifest for {source}")
                with Image.open(source) as decoded:
                    pixels = decoded.convert("L").tobytes()
                if sha256(pixels).hexdigest() != reference["pixel_sha256"]:
                    raise ValueError(f"Decoded pixels differ from manifest for {source}")
                iw, ih = image["width"], image["height"]
                labels = []
                for annotation in by_image[image["id"]]:
                    x, y, w, h = annotation["bbox"]
                    labels.append(
                        f"{annotation['category_id'] - 1} {(x + w / 2) / iw:.8f} "
                        f"{(y + h / 2) / ih:.8f} {w / iw:.8f} {h / ih:.8f}"
                    )
                label_file = root / "yolo" / "labels" / split / f"{image['id']}.txt"
                if labels != label_file.read_text(encoding="utf-8").splitlines():
                    raise ValueError(f"YOLO labels differ from COCO for {label_file}")
        splits[split] = {
            "images": len(actual["images"]),
            "boxes": len(actual["annotations"]),
            "coco_sha256": sha256_path(coco_path),
            "boxes_by_coco_category_id": dict(Counter(a["category_id"] for a in actual["annotations"])),
            "image_bytes_decoded_pixels_and_yolo_labels_verified": split in ("train", "val"),
        }
    return {
        "manifest_sha256": sha256_path(manifest_path),
        "split_seed": manifest["seed"],
        "categories": categories,
        "groups": len({image["group_id"] for image in manifest["images"]}),
        "cross_split_groups": 0,
        "duplicate_manifest_pixel_hashes": 0,
        "splits": splits,
    }
