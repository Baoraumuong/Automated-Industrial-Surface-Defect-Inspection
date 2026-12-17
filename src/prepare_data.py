"""Build the grouped canonical split and consistent COCO and YOLO exports."""

import random
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from dataset.data import export_dataset, get_raw_dataset
from dataset.neu_det import CLASS_NAMES, build_manifest, coco_view
from src.artifacts import write_json
from src.config import CLASSES, DATA, ROOT, parser, processed


def verify_split_isolation(manifest: dict) -> None:
    seen_groups, seen_pixels = {}, set()
    for im in manifest["images"]:
        if (
            seen_groups.setdefault(im["group_id"], im["split"]) != im["split"]
            or im["pixel_sha256"] in seen_pixels
        ):
            raise ValueError("Duplicate pixels or a group crossing split boundaries.")
        seen_pixels.add(im["pixel_sha256"])


def smoke_subset(coco: dict, by_image: dict, images_per_class: int) -> dict:
    rng = random.Random(DATA["training_seed"])
    ids = set()
    for cat in coco["categories"]:
        candidates = [
            i for i, boxes in by_image.items() if any(a["category_id"] == cat["id"] for a in boxes)
        ]
        ids.update(rng.sample(candidates, min(images_per_class, len(candidates))))
    coco["images"] = [im for im in coco["images"] if im["id"] in ids]
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
    return coco


def export_split(
    clean: Path, dest: Path, manifest: dict, original_split: str, split: str, smoke: bool
) -> set[int]:
    coco = coco_view(manifest, original_split)
    by_id = defaultdict(list)
    for a in coco["annotations"]:
        by_id[a["image_id"]].append(a)
    if smoke:
        coco = smoke_subset(coco, by_id, images_per_class=2 if split == "train" else 1)
    label_dir = dest / "yolo" / "labels" / split
    img_dir = dest / "yolo" / "images" / split
    label_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    expected = set()
    for im in coco["images"]:
        key = str(im["id"])
        expected.add(key)
        path = img_dir / f"{key}.jpg"
        path.write_bytes((clean / im["file_name"]).read_bytes())
        im["file_name"] = path.relative_to(dest).as_posix()
        lines = []
        for a in by_id[im["id"]]:
            x, y, w, h = a["bbox"]
            iw, ih = im["width"], im["height"]
            lines.append(
                f"{a['category_id'] - 1} {(x + w / 2) / iw:.8f} {(y + h / 2) / ih:.8f} {w / iw:.8f} {h / ih:.8f}\n"
            )
        (label_dir / f"{key}.txt").write_text("".join(lines))
    labels = list(label_dir.glob("*.txt"))
    if expected != {p.stem for p in labels} or expected != {p.stem for p in img_dir.glob("*.jpg")}:
        raise ValueError(f"Unexpected files in {split} export. Use a clean processed directory.")
    count = sum(len(p.read_text().splitlines()) for p in labels)
    if count != len(coco["annotations"]):
        raise ValueError(f"{split} COCO/YOLO count mismatch")
    write_json(dest / "coco" / f"{split}.json", coco)
    print(f"{split}: {len(expected)} images, {count} boxes in both formats")
    return {image["id"] for image in coco["images"]}


def prepare(raw: Path, smoke: bool) -> None:
    if (raw / "NEU-DET").is_dir():
        raw = raw / "NEU-DET"
    if not (raw / "train").is_dir():
        raise FileNotFoundError(f"Expected a read-only NEU-DET archive under {raw}. Supply --raw.")
    if list(CLASS_NAMES) != CLASSES:
        raise ValueError("Dataset config differs from the canonical NEU-DET category map.")
    dest = processed(smoke)
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        clean = Path(tmp) / "cleaned"
        export_dataset(raw, clean)
        manifest = build_manifest(clean, seed=DATA["split_seed"], fractions=DATA["split_ratios"])
        verify_split_isolation(manifest)
        ids = set()
        for original_split, split in (("train", "train"), ("validation", "val"), ("test", "test")):
            ids.update(export_split(clean, dest, manifest, original_split, split, smoke))
        if smoke:
            manifest["images"] = [im for im in manifest["images"] if im["id"] in ids]
            manifest["annotations"] = [a for a in manifest["annotations"] if a["image_id"] in ids]
            manifest["smoke_subset_of_full_audit"] = True
        write_json(dest / "splits.json", manifest)
        (dest / "yolo" / "data.yaml").write_text(
            yaml.safe_dump(
                {
                    "path": str((dest / "yolo").resolve()),
                    "train": "images/train",
                    "val": "images/val",
                    "test": "images/test",
                    "names": CLASSES,
                }
            )
        )
    print("Verified unique decoded pixels and disjoint duplicate groups.")


if __name__ == "__main__":
    p = parser(__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--raw", type=Path, help="Directory containing NEU-DET or its train and validation folders"
    )
    source.add_argument(
        "--download", action="store_true", help="Fetch NEU-DET with KaggleHub if needed"
    )
    args = p.parse_args()
    default_raw = ROOT / DATA["raw"]
    if not (default_raw / "NEU-DET").is_dir() and (ROOT / "data/raw/NEU-DET").is_dir():
        default_raw = ROOT / "data/raw"
    raw = get_raw_dataset(ROOT / DATA["raw"]) if args.download else args.raw or default_raw
    prepare(raw, args.smoke_test)
