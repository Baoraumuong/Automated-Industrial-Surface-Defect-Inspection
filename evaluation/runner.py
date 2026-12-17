"""Run the same accuracy protocol with a model adapter or saved COCO results."""

from typing import Protocol

import numpy as np
import torch

from .metrics import (
    average_precision,
    evaluate_detections,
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
                detections.append(
                    {
                        "image_id": image_id,
                        "category_id": label,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": score,
                    }
                )
    return detections


def averages(point: dict) -> dict:
    return {
        f"{kind}_{metric}": value
        for metric in ("precision", "recall", "f1")
        for kind, value in (
            ("micro", point[metric]),
            ("macro", sum(row[metric] for row in point["by_class"].values()) / len(point["by_class"])),
        )
    }


def evaluate_splits(validation_ground_truth, validation_detections, test_ground_truth, test_detections):
    """Freeze the validation F1 operating point and report test accuracy."""
    validation_ids = {image["id"] for image in validation_ground_truth["images"]}
    test_ids = {image["id"] for image in test_ground_truth["images"]}
    if validation_ids & test_ids:
        raise ValueError("Validation and test must have disjoint image IDs")
    validation_names = {
        category["id"]: category["name"] for category in validation_ground_truth["categories"]
    }
    test_names = {category["id"]: category["name"] for category in test_ground_truth["categories"]}
    if validation_names != test_names:
        raise ValueError("Validation and test must use the same category map")

    selection = select_score_threshold(validation_ground_truth, validation_detections)
    accuracy = evaluate_detections(
        test_ground_truth, test_detections, score_threshold=selection["score_threshold"]
    )
    return {
        "threshold": selection["score_threshold"],
        "validation": {
            **average_precision(validation_ground_truth, validation_detections),
            **averages(selection),
        },
        "test": {**accuracy, **averages(accuracy["operating_point"])},
    }
