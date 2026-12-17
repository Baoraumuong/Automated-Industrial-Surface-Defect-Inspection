from collections import Counter
from filecmp import cmp
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import shutil
from tempfile import TemporaryDirectory
from time import time
import xml.etree.ElementTree as ET


DATASET_DIR = Path(__file__).resolve().parent
RAW_DIR = DATASET_DIR / "raw"
EXPORT_DIR = DATASET_DIR / "cleaned"
DATASET_SLUG = "kaustubhdikshit/neu-surface-defect-database"
SPLITS = ("train", "validation")


def get_raw_dataset():
    raw_dataset = RAW_DIR / "NEU-DET"
    if not raw_dataset.is_dir():
        import kagglehub

        RAW_DIR.mkdir(parents=True, exist_ok=True)
        kagglehub.dataset_download(DATASET_SLUG, output_dir=str(RAW_DIR))
    return raw_dataset


def index_files(dataset, subfolder, suffixes):
    by_stem = {}
    for split in SPLITS:
        folder = dataset / split / subfolder
        paths = sorted(
            path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in suffixes
        )
        if not paths:
            raise FileNotFoundError(f"No {subfolder} found in {folder}")
        for path in paths:
            key = (split, path.stem.casefold())
            if key in by_stem:
                raise ValueError(f"Ambiguous {subfolder} stem: {by_stem[key]} and {path}")
            by_stem[key] = path
    return by_stem


def pair_annotations(images, annotations):
    # This XML is in the validation folder in the downloaded dataset.
    train_crazing = ("train", "crazing_240")
    validation_crazing = ("validation", "crazing_240")
    if (
        train_crazing in images and train_crazing not in annotations
        and validation_crazing not in images and validation_crazing in annotations
    ):
        annotations[train_crazing] = annotations.pop(validation_crazing)

    missing = images.keys() - annotations.keys()
    orphaned = annotations.keys() - images.keys()
    if missing or orphaned:
        raise ValueError(
            f"Unmatched dataset files. Images without XML: {sorted(missing)}. "
            f"XMLs without images: {sorted(orphaned)}."
        )


def remove_duplicate_image(images, annotations):
    keep = ("train", "patches_101")
    drop = ("train", "patches_105")
    if drop not in images:
        return
    if keep not in images:
        raise ValueError("Cannot remove patches_105.jpg because patches_101.jpg is missing.")
    if sha256(images[keep].read_bytes()).digest() != sha256(images[drop].read_bytes()).digest():
        raise ValueError("Expected patches_105.jpg to be byte-identical to patches_101.jpg.")
    del images[drop]
    del annotations[drop]


def clean_annotation(annotation, image):
    xml = annotation.read_bytes()
    root = ET.fromstring(xml)
    filename = root.find("filename")
    declared_name = (filename.text or "").strip() if filename is not None else ""
    if root.tag != "annotation" or Path(declared_name).stem.casefold() != image.stem.casefold():
        raise ValueError(f"{annotation} declares image {declared_name!r}, expected {image.name!r}.")

    objects = root.findall("object")
    seen = set()
    for obj in objects:
        signature = ET.canonicalize(ET.tostring(obj, encoding="unicode"), strip_text=True)
        if signature in seen:
            root.remove(obj)
        else:
            seen.add(signature)

    duplicates = len(objects) - len(seen)
    if filename.text != image.name or duplicates:
        filename.text = image.name
        ET.indent(root, space="\t")
        xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return xml, len(seen), duplicates


def same_export(staged, destination):
    if not destination.is_dir() or destination.is_symlink():
        return False
    staged_files = {path.relative_to(staged) for path in staged.rglob("*") if path.is_file()}
    existing_files = {path.relative_to(destination) for path in destination.rglob("*") if path.is_file()}
    return staged_files == existing_files and all(
        cmp(staged / path, destination / path, shallow=False) for path in staged_files
    )


def export_dataset(raw_dataset, destination):
    images = index_files(raw_dataset, "images", {".jpg", ".jpeg"})
    annotations = index_files(raw_dataset, "annotations", {".xml"})
    pair_annotations(images, annotations)
    remove_duplicate_image(images, annotations)

    image_counts, box_counts = Counter(), Counter()
    removed_objects = 0
    with TemporaryDirectory(prefix=".neu-det-export-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "cleaned"
        for key, image in images.items():
            split, _ = key
            annotation = annotations[key]
            xml, boxes, duplicates = clean_annotation(annotation, image)

            image_output = staged / image.relative_to(raw_dataset)
            xml_output = staged / split / "annotations" / annotation.name
            image_output.parent.mkdir(parents=True, exist_ok=True)
            xml_output.parent.mkdir(parents=True, exist_ok=True)
            copyfile(image, image_output)
            xml_output.write_bytes(xml)
            image_counts[split] += 1
            box_counts[split] += boxes
            removed_objects += duplicates

        if destination.exists() or destination.is_symlink():
            if not same_export(staged, destination):
                raise FileExistsError(f"{destination} already contains a different export.")
            print(f"Cleaned dataset is up to date at {destination}")
        else:
            for attempt in range(5):
                try:
                    staged.rename(destination)
                    break
                except PermissionError:
                    if attempt == 4:
                        shutil.move(str(staged), str(destination))
                    else:
                        time.sleep(0.5)

            print(f"Cleaned dataset saved to {destination}")

    for split in SPLITS:
        print(f"{split}: {image_counts[split]:,} images, {box_counts[split]:,} boxes")
    print(f"Removed {removed_objects:,} repeated object records")


if __name__ == "__main__":
    export_dataset(get_raw_dataset(), EXPORT_DIR)
