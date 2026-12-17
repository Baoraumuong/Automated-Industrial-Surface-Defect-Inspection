"""Freeze an audited NEU-DET split and build COCO annotations."""

import xml.etree.ElementTree as ET
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .data import index_files

CLASS_NAMES = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES, start=1)}
SPLITS = ("train", "validation", "test")
FRACTIONS = (0.70, 0.15, 0.15)
SEED = 2026
MANIFEST_VERSION = 1
IMAGE_SIZE = (200, 200)
THUMBNAIL_SIZE = (32, 32)
NEAR_DUPLICATE_CORRELATION = 0.98


def _read_annotations(path, image, width, height):
    source = path.read_bytes()
    root = ET.fromstring(source)
    filename = Path((root.findtext("filename") or "").strip())
    if root.tag != "annotation" or filename.stem.casefold() != image.stem.casefold():
        raise ValueError(f"{path} does not identify {image.name}.")
    if (int(root.findtext("size/width")), int(root.findtext("size/height"))) != (width, height):
        raise ValueError(f"{path} dimensions differ from the decoded image {image}.")

    annotations = []
    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip().casefold()
        if label not in CLASS_TO_ID:
            raise ValueError(f"{path} contains unknown defect class {label!r}.")
        try:
            xmin, ymin, xmax, ymax = (
                int(obj.findtext(f"bndbox/{coordinate}"))
                for coordinate in ("xmin", "ymin", "xmax", "ymax")
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path} contains a missing or invalid box coordinate.") from error
        if not (1 <= xmin <= xmax <= width and 1 <= ymin <= ymax <= height):
            raise ValueError(f"{path} has an invalid VOC box {(xmin, ymin, xmax, ymax)}.")

        # NEU-DET uses one-based inclusive VOC pixel indices. COCO uses pixel edges.
        x, y = xmin - 1, ymin - 1
        box_width, box_height = xmax - x, ymax - y
        annotations.append(
            {
                "category_id": CLASS_TO_ID[label],
                "bbox": [x, y, box_width, box_height],
                "area": box_width * box_height,
                "iscrowd": 0,
                "voc_difficult": obj.findtext("difficult") == "1",
            }
        )
    if not annotations:
        raise ValueError(f"{path} contains no annotated defects.")
    return sha256(source).hexdigest(), annotations


def _near_duplicate_matches(thumbs):
    # Correlation screens pairs with extremely similar spatial intensity patterns.
    features = np.asarray(thumbs, dtype=np.float64)
    features -= features.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    np.divide(features, norms, out=features, where=norms > 0)
    for start in range(0, len(features), 256):
        scores = features[start : start + 256] @ features.T
        rows, cols = np.nonzero(scores >= NEAR_DUPLICATE_CORRELATION)
        for row, col in zip(rows, cols):
            left, right = start + int(row), int(col)
            if left < right:
                yield left, right, round(float(scores[row, col]), 6)


def _group_images(images, thumbs, image_indices, supplied_groups):
    parent = list(range(len(images)))

    def find(index):
        while index != parent[index]:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(left, right):
        left, right = find(left), find(right)
        parent[max(left, right)] = min(left, right)

    candidates = []
    for left, right, score in _near_duplicate_matches(thumbs):
        join(left, right)
        candidates.append(
            {
                "images": [images[left]["file_name"], images[right]["file_name"]],
                "correlation": score,
            }
        )

    known_groups = {}
    for filename, group_id in sorted(supplied_groups.items()):
        if filename not in image_indices:
            raise ValueError(f"The supplied group lists an unknown image: {filename}.")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"Invalid acquisition group for {filename}: {group_id!r}.")
        index = image_indices[filename]
        join(index, known_groups.setdefault(group_id, index))

    members = defaultdict(list)
    for index in range(len(images)):
        members[find(index)].append(index)
    for group in members.values():
        group_id = images[group[0]]["file_name"]
        for index in group:
            images[index]["group_id"] = group_id
    return list(members.values()), candidates


def _stratify(images, labels, groups, seed=SEED, fractions=FRACTIONS):
    # Balance image totals and per-class image incidence. An image can have several labels.
    features = np.zeros((len(images), len(CLASS_NAMES) + 1), dtype=np.int64)
    features[:, 0] = 1
    for index, classes in enumerate(labels):
        features[index, sorted(classes)] = 1
    total = features.sum(axis=0)
    targets = np.asarray(fractions)[:, None] * total
    capacities = targets[:, 0].astype(int)
    remainders = targets[:, 0] - capacities
    for split_index in np.argsort(-remainders, kind="stable")[: len(images) - capacities.sum()]:
        capacities[split_index] += 1
    targets[:, 0] = capacities

    counts = np.zeros_like(targets, dtype=np.int64)
    contributions = [features[group].sum(axis=0) for group in groups]
    rarity = 1 / np.maximum(total[1:], 1)
    rng = np.random.default_rng(seed)
    ordering = sorted(
        rng.permutation(len(groups)).tolist(),
        key=lambda index: (-contributions[index][0], -float(contributions[index][1:] @ rarity)),
    )
    scale = np.maximum(targets, 1)
    for index in ordering:
        contribution = contributions[index]
        residual = counts - targets
        cost = (((residual + contribution) ** 2 - residual**2) / scale).sum(axis=1)
        fits = counts[:, 0] + contribution[0] <= capacities
        if fits.any():
            cost[~fits] = np.inf
        split_index = int(np.argmin(cost))
        counts[split_index] += contribution
        for image_index in groups[index]:
            images[image_index]["split"] = SPLITS[split_index]


def build_manifest(root, supplied_groups=None, *, seed=SEED, fractions=FRACTIONS):
    """Audit the cleaned export, group related images, and build the project split."""
    root = Path(root)
    image_paths = index_files(root, "images", {".jpg", ".jpeg"})
    xml_paths = index_files(root, "annotations", {".xml"})
    if image_paths.keys() != xml_paths.keys():
        missing = sorted(image_paths.keys() - xml_paths.keys())
        orphaned = sorted(xml_paths.keys() - image_paths.keys())
        raise ValueError(f"Unpaired cleaned files. Missing XML: {missing}. Orphaned XML: {orphaned}.")

    images, annotations, labels, thumbs = [], [], [], []
    pixel_indices, image_indices = {}, {}
    duplicates = []
    for key, path in sorted(image_paths.items(), key=lambda pair: pair[1].as_posix()):
        filename = path.relative_to(root).as_posix()
        xml_path = xml_paths[key]
        image_bytes = path.read_bytes()
        with Image.open(BytesIO(image_bytes)) as decoded:
            gray = decoded.convert("L")
            if gray.size != IMAGE_SIZE:
                raise ValueError(f"{path} has size {gray.size}, expected {IMAGE_SIZE}.")
            width, height = gray.size
            pixel_hash = sha256(gray.tobytes()).hexdigest()
            thumbnail = gray.resize(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
        annotation_hash, boxes = _read_annotations(xml_path, path, width, height)

        if pixel_hash in pixel_indices:
            index = pixel_indices[pixel_hash]
            image_indices[filename] = index
            duplicates.append({"keep": images[index]["file_name"], "drop": filename})
            continue

        image_id = len(images) + 1
        pixel_indices[pixel_hash] = image_indices[filename] = len(images)
        images.append(
            {
                "id": image_id,
                "file_name": filename,
                "width": width,
                "height": height,
                "image_sha256": sha256(image_bytes).hexdigest(),
                "pixel_sha256": pixel_hash,
                "annotation_file": xml_path.relative_to(root).as_posix(),
                "annotation_sha256": annotation_hash,
            }
        )
        thumbs.append(np.asarray(thumbnail).ravel())
        labels.append({box["category_id"] for box in boxes})
        for box in boxes:
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, **box})

    if supplied_groups is not None and not isinstance(supplied_groups, dict):
        raise ValueError("The supplied group JSON must map image paths to group names.")
    groups, candidates = _group_images(images, thumbs, image_indices, supplied_groups or {})
    if len(fractions) != len(SPLITS) or min(fractions) <= 0 or not np.isclose(sum(fractions), 1.0):
        raise ValueError("Expected three positive split fractions summing to 1.")
    _stratify(images, labels, groups, seed, fractions)

    summary = {
        split: {
            "images": 0,
            "groups": 0,
            "boxes": 0,
            "images_by_class": dict.fromkeys(CLASS_NAMES, 0),
            "boxes_by_class": dict.fromkeys(CLASS_NAMES, 0),
        }
        for split in SPLITS
    }
    for image, classes in zip(images, labels):
        split_summary = summary[image["split"]]
        split_summary["images"] += 1
        split_summary["groups"] += int(image["file_name"] == image["group_id"])
        for category_id in classes:
            split_summary["images_by_class"][CLASS_NAMES[category_id - 1]] += 1
    for annotation in annotations:
        split_summary = summary[images[annotation["image_id"] - 1]["split"]]
        split_summary["boxes"] += 1
        split_summary["boxes_by_class"][CLASS_NAMES[annotation["category_id"] - 1]] += 1

    return {
        "version": MANIFEST_VERSION,
        "seed": seed,
        "split_fractions": dict(zip(SPLITS, fractions)),
        "source": "Cleaned NEU-DET export with archive source partitions",
        "source_box_convention": "one-based inclusive Pascal VOC",
        "categories": [{"id": value, "name": name} for name, value in CLASS_TO_ID.items()],
        "images": images,
        "annotations": annotations,
        "audit": {
            "source_images": len(image_paths),
            "exact_pixel_duplicates": duplicates,
            "near_duplicate_screen": {
                "method": "Pearson correlation on 32x32 grayscale thumbnails",
                "minimum_correlation": NEAR_DUPLICATE_CORRELATION,
                "pairs_grouped": candidates,
            },
            "supplied_acquisition_groups": supplied_groups or {},
            "splits": summary,
        },
    }


def coco_view(manifest, split):
    images = [image for image in manifest["images"] if image["split"] == split]
    image_ids = {image["id"] for image in images}
    return {
        "info": {"description": f"NEU-DET project {split} split"},
        "images": [
            {key: image[key] for key in ("id", "file_name", "width", "height")} for image in images
        ],
        "annotations": [box for box in manifest["annotations"] if box["image_id"] in image_ids],
        "categories": manifest["categories"],
    }
