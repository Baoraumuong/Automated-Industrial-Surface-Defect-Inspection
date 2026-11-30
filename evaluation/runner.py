"""Run the same accuracy protocol with a model adapter or saved COCO results."""

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from .metrics import (
    AP_SCORE_FLOOR,
    MAX_DETECTIONS,
    TIMING_SCORE_THRESHOLD,
    evaluate_detections,
    operating_point_metrics,
    select_score_threshold,
)


class DetectionAdapter(Protocol):
    def predict(self, images: list[np.ndarray]) -> list[dict[str, torch.Tensor]]:
        """Return CPU XYXY boxes in original coordinates with canonical IDs and scores."""
        ...


@torch.inference_mode()
def collect_detections(adapter: DetectionAdapter, dataset, *, batch_size: int = 4):
    """Convert predictions on a NEU-DET split to COCO detection records."""
    if batch_size < 1:
        raise ValueError("Inference batch size must be positive")

    detections = []
    for start in range(0, len(dataset), batch_size):
        batch = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
        images, targets = zip(*batch)
        predictions = adapter.predict(list(images))
        for target, prediction in zip(targets, predictions, strict=True):
            image_id = int(target["image_id"])
            for box, label, score in zip(
                prediction["boxes"].tolist(),
                prediction["labels"].tolist(),
                prediction["scores"].tolist(),
                strict=True,
            ):
                x1, y1, x2, y2 = box
                detections.append({
                    "image_id": image_id,
                    "category_id": label,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": score,
                })
    return detections


def evaluate_splits(validation_ground_truth, validation_detections, test_ground_truth, test_detections):
    """Freeze the validation F1 operating point and report test accuracy."""
    validation_ids = {image["id"] for image in validation_ground_truth["images"]}
    test_ids = {image["id"] for image in test_ground_truth["images"]}
    if validation_ids & test_ids:
        raise ValueError("Validation and test must have disjoint image IDs")
    validation_names = {category["id"]: category["name"] for category in validation_ground_truth["categories"]}
    test_names = {category["id"]: category["name"] for category in test_ground_truth["categories"]}
    if validation_names != test_names:
        raise ValueError("Validation and test must use the same category map")

    selection = select_score_threshold(validation_ground_truth, validation_detections)
    accuracy = evaluate_detections(test_ground_truth, test_detections, score_threshold=selection["score_threshold"])
    return {
        "ap_score_floor": AP_SCORE_FLOOR,
        "max_detections_per_image": MAX_DETECTIONS,
        "validation_threshold_selection": selection,
        "test": accuracy,
        "test_at_timing_threshold": operating_point_metrics(
            test_ground_truth, test_detections, score_threshold=TIMING_SCORE_THRESHOLD
        ),
    }


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
