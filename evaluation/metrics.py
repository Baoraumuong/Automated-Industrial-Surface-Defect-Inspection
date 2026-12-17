"""Shared accuracy metrics for detectors that emit COCO bounding box results.

Ground truth is a COCO dataset dictionary. Detections are an iterable of
``image_id``, ``category_id``, ``bbox`` (original-image XYWH), and ``score``
records. Metrics are percentages except confidence and IoU thresholds.
"""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from math import isfinite

AP_SCORE_FLOOR = 0.001
MAX_DETECTIONS = 100
MATCH_IOU_THRESHOLD = 0.50
TIMING_SCORE_THRESHOLD = 0.25
CONFIDENCE_GRID = tuple(step / 100 for step in range(5, 96))


def _box(box, *, allow_empty=False):
    coordinates = [float(coordinate) for coordinate in box]
    if len(coordinates) != 4 or not all(map(isfinite, coordinates)):
        raise ValueError(f"Expected a finite COCO XYWH box, got {box!r}")
    smallest_dimension = min(coordinates[2:])
    if smallest_dimension < 0 or (not allow_empty and smallest_dimension == 0):
        raise ValueError(f"Invalid COCO box dimensions, got {box!r}")
    return coordinates


def _prepare_inputs(ground_truth, detections):
    images = ground_truth["images"]
    categories = ground_truth["categories"]
    image_ids = {image["id"] for image in images}
    category_ids = {category["id"] for category in categories}
    category_names = {category["name"] for category in categories}
    if not image_ids or len(image_ids) != len(images):
        raise ValueError("Ground truth needs at least one image and unique image IDs")
    if (
        not category_ids
        or len(category_ids) != len(categories)
        or len(category_names) != len(categories)
    ):
        raise ValueError("Ground truth needs categories with unique IDs and names")

    def validate_ids(record):
        if record["image_id"] not in image_ids:
            raise ValueError(f"Unknown COCO image ID {record['image_id']!r}")
        if record["category_id"] not in category_ids:
            raise ValueError(f"Unknown COCO category ID {record['category_id']!r}")

    annotations = []
    annotation_ids = set()
    for annotation in ground_truth["annotations"]:
        validate_ids(annotation)
        annotation_id = annotation["id"]
        if annotation_id <= 0 or annotation_id in annotation_ids:
            raise ValueError(f"COCO annotation IDs must be positive and unique, got {annotation_id!r}")
        annotation_ids.add(annotation_id)
        box = _box(annotation["bbox"])
        area = float(annotation.get("area", box[2] * box[3]))
        if not isfinite(area) or area <= 0:
            raise ValueError(f"Invalid area for COCO annotation {annotation_id!r}")
        annotations.append(
            {
                **annotation,
                "bbox": box,
                "area": area,
                "iscrowd": int(annotation.get("iscrowd", 0)),
            }
        )

    by_image = defaultdict(list)
    for detection in detections:
        validate_ids(detection)
        score = float(detection["score"])
        if not 0 <= score <= 1:
            raise ValueError(f"Detection score must be between 0 and 1, got {score!r}")
        if score >= AP_SCORE_FLOOR:
            by_image[detection["image_id"]].append(
                {
                    "image_id": detection["image_id"],
                    "category_id": detection["category_id"],
                    "bbox": _box(detection["bbox"], allow_empty=True),
                    "score": score,
                }
            )

    # The cap applies across classes. COCOeval alone caps each category.
    retained = []
    for group in by_image.values():
        group.sort(key=lambda detection: detection["score"], reverse=True)
        retained.extend(group[:MAX_DETECTIONS])
    return {**ground_truth, "annotations": annotations}, retained


def _coco_evaluator(ground_truth, detections):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(StringIO()):
        actual = COCO()
        actual.dataset = ground_truth
        actual.createIndex()

        predicted = COCO()
        predicted.dataset = {
            "images": ground_truth["images"],
            "categories": ground_truth["categories"],
            "annotations": [
                {
                    **detection,
                    "id": index,
                    "area": detection["bbox"][2] * detection["bbox"][3],
                    "iscrowd": 0,
                }
                for index, detection in enumerate(detections, start=1)
            ],
        }
        predicted.createIndex()

        evaluator = COCOeval(actual, predicted, "bbox")
        evaluator.params.maxDets = [1, 10, MAX_DETECTIONS]
        evaluator.evaluate()
        evaluator.accumulate()
    return evaluator


def _average_precision(ground_truth, detections):
    return _ap_summary(_coco_evaluator(ground_truth, detections))


def _ap_summary(evaluator):
    # Axes are IoU, recall, category, area range, and maximum detections.
    precision = evaluator.eval["precision"][:, :, :, 0, -1]

    def percent(precision_values):
        valid = precision_values[precision_values >= 0]
        return float(valid.mean() * 100) if valid.size else None

    return {
        "map_50_95": percent(precision),
        "map_50": percent(precision[0]),
        "ap_by_class": {
            evaluator.cocoGt.cats[category_id]["name"]: {
                "category_id": int(category_id),
                "ap_50_95": percent(precision[:, :, index]),
                "ap_50": percent(precision[0, :, index]),
            }
            for index, category_id in enumerate(evaluator.params.catIds)
        },
        "num_images": len(evaluator.cocoGt.imgs),
        "num_detections": len(evaluator.cocoDt.anns),
    }


def average_precision(coco_ground_truth, detections):
    """Return COCO AP at IoU 0.50 and 0.50–0.95, overall and by class.

    Categories without evaluable ground truth have AP ``None`` and are excluded
    from mAP, following COCOeval conventions.
    """
    return _average_precision(*_prepare_inputs(coco_ground_truth, detections))


def precision_recall(ground_truth, detections):
    """Compute AP and the IoU 0.50 and 0.75 curves from one COCO evaluation."""
    ground_truth, detections = _prepare_inputs(ground_truth, detections)
    evaluator = _coco_evaluator(ground_truth, detections)
    ap = _ap_summary(evaluator)
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    rows = []
    for iou in (0.50, 0.75):
        index = abs(evaluator.params.iouThrs - iou).argmin()
        ap_values = precision[index]
        if iou == 0.75:
            valid = ap_values[ap_values >= 0]
            ap["map_75"] = float(valid.mean() * 100) if valid.size else None
        for category_index, category_id in enumerate(evaluator.params.catIds):
            name = evaluator.cocoGt.cats[category_id]["name"]
            values = ap_values[:, category_index]
            if iou == 0.75:
                ap["ap_by_class"][name]["ap_75"] = (
                    float(values.mean() * 100) if (values >= 0).any() else None
                )
            if not (values >= 0).any():
                continue
            rows.extend(
                {
                    "class": name,
                    "iou": iou,
                    "recall": round(100 * recall, 8),
                    "precision": 100 * float(value),
                }
                for recall, value in zip(evaluator.params.recThrs, values, strict=True)
            )
    return ap, rows


def _iou(box, target, crowd):
    left = max(box[0], target[0])
    top = max(box[1], target[1])
    right = min(box[0] + box[2], target[0] + target[2])
    bottom = min(box[1] + box[3], target[1] + target[3])
    intersection = max(right - left, 0) * max(bottom - top, 0)
    prediction_area = box[2] * box[3]
    union = prediction_area if crowd else prediction_area + target[2] * target[3] - intersection
    return intersection / union if union > 0 else 0.0


def _match_detections(ground_truth, detections, *, trace=None):
    by_image = defaultdict(list)
    for annotation in ground_truth["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    reference_counts = Counter(
        annotation["category_id"]
        for annotation in ground_truth["annotations"]
        if not annotation["iscrowd"]
    )
    matched = set()
    events = []
    for index, detection in enumerate(detections):
        category_id = detection["category_id"]
        target_id = None
        overlaps = [
            (target, _iou(detection["bbox"], target["bbox"], target["iscrowd"]))
            for target in by_image[detection["image_id"]]
        ]
        same_class = [(target, iou) for target, iou in overlaps if target["category_id"] == category_id]
        candidates = [
            (target, iou)
            for target, iou in same_class
            if iou >= MATCH_IOU_THRESHOLD and not target["iscrowd"] and target["id"] not in matched
        ]
        if candidates:
            best, _ = max(candidates, key=lambda candidate: candidate[1])
            target_id = best["id"]
            matched.add(target_id)
            outcome = "true_positives"
        elif any(iou >= MATCH_IOU_THRESHOLD and target["iscrowd"] for target, iou in same_class):
            if trace is not None:
                trace[index] = ("crowd_ignored", None)
            continue
        elif any(iou >= MATCH_IOU_THRESHOLD for _, iou in same_class):
            outcome = "duplicate"
        elif any(iou >= MATCH_IOU_THRESHOLD for target, iou in overlaps if not target["iscrowd"]):
            outcome = "incorrect_class"
        elif any(iou >= 0.10 for target, iou in same_class if not target["iscrowd"]):
            outcome = "localization"
        else:
            outcome = "background"
        events.append((detection["score"], category_id, outcome))
        if trace is not None:
            trace[index] = (outcome, target_id)
    return reference_counts, events


def _percentage(numerator, denominator):
    return 100 * numerator / denominator if denominator else 0.0


def _counts_report(counts, num_ground_truth):
    true_positives = counts["true_positives"]
    false_positives = sum(counts.values()) - true_positives
    false_negatives = num_ground_truth - true_positives
    return {
        "precision": _percentage(true_positives, true_positives + false_positives),
        "recall": _percentage(true_positives, num_ground_truth),
        "f1": _percentage(2 * true_positives, 2 * true_positives + false_positives + false_negatives),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "false_positive_breakdown": {
            outcome: counts[outcome]
            for outcome in ("duplicate", "incorrect_class", "localization", "background")
        },
    }


def _confidence(value):
    value = float(value)
    if not AP_SCORE_FLOOR <= value <= 1:
        raise ValueError(f"Score threshold must be between {AP_SCORE_FLOOR} and 1, got {value!r}")
    return value


def _operating_point(categories, reference_counts, events, threshold):
    counts = Counter()
    by_category = defaultdict(Counter)
    for score, category_id, outcome in events:
        if score >= threshold:
            counts[outcome] += 1
            by_category[category_id][outcome] += 1
    return {
        "score_threshold": threshold,
        "iou_threshold": MATCH_IOU_THRESHOLD,
        **_counts_report(counts, sum(reference_counts.values())),
        "by_class": {
            category["name"]: _counts_report(
                by_category[category["id"]], reference_counts[category["id"]]
            )
            for category in categories
        },
    }


def operating_point_metrics(coco_ground_truth, detections, *, score_threshold):
    """Return micro-averaged precision, recall, and F1 at a fixed confidence.

    Assign detections in descending confidence order to the highest-IoU available
    target of the same class at IoU >= 0.50. Break score and IoU ties by input order.
    An unmatched detection is counted as a duplicate if it overlaps a matched
    same-class target at IoU >= 0.50, incorrect class if it overlaps a different
    class at IoU >= 0.50, localization if it has same-class IoU >= 0.10, and
    background otherwise. Non-crowd targets without a match are missed defects.
    A detection matching only a same-class crowd region is ignored. Zero-area
    detections have zero IoU and count as false positives.
    """
    threshold = _confidence(score_threshold)
    ground_truth, retained = _prepare_inputs(coco_ground_truth, detections)
    return _operating_point(
        ground_truth["categories"], *_match_detections(ground_truth, retained), threshold
    )


def select_score_threshold(coco_ground_truth, detections, *, thresholds=CONFIDENCE_GRID, macro=True):
    """Select one confidence threshold by macro F1, or micro F1 when requested.

    The smallest threshold wins a tie. Pass the selected score threshold to
    test evaluation without another search.
    """
    grid = sorted({_confidence(threshold) for threshold in thresholds})
    if not grid:
        raise ValueError("At least one confidence threshold is required")
    ground_truth, retained = _prepare_inputs(coco_ground_truth, detections)
    reference_counts, events = _match_detections(ground_truth, retained)
    results = (
        _operating_point(ground_truth["categories"], reference_counts, events, threshold)
        for threshold in grid
    )

    def objective(result):
        if macro:
            return sum(row["f1"] for row in result["by_class"].values()) / len(result["by_class"])
        return result["f1"]

    return {**max(results, key=objective), "threshold_grid": grid}


def evaluate_detections(coco_ground_truth, detections, *, score_threshold):
    """Return shared AP and operating-point metrics for a frozen threshold."""
    threshold = _confidence(score_threshold)
    ground_truth, retained = _prepare_inputs(coco_ground_truth, detections)
    return {
        **_average_precision(ground_truth, retained),
        "operating_point": _operating_point(
            ground_truth["categories"], *_match_detections(ground_truth, retained), threshold
        ),
    }
