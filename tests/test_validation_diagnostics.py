import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch

from evaluation.metrics import _prepare_inputs, operating_point_metrics
from evaluation.runner import collect_detections
from evaluation.validation_diagnostics import (
    Candidates,
    associate_boxes,
    traced_matches,
)
from src.config import CLASSES
from src.validation_capture import original_xyxy, validation_samples


def target(annotation_id, image_id, box, category=1):
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category,
        "bbox": box,
        "iscrowd": 0,
    }


def ground_truth(*annotations):
    return {
        "images": [{"id": 91}, {"id": 7}],
        "annotations": list(annotations),
        "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
    }


def detection(image_id, box, score=0.8, category=1):
    return {"image_id": image_id, "category_id": category, "bbox": box, "score": score}


def dense(boxes, scores, kept, final):
    xyxy = np.asarray(boxes, dtype=np.float32)
    xywh = np.column_stack(((xyxy[:, 2:] + xyxy[:, :2]) / 2, xyxy[:, 2:] - xyxy[:, :2]))
    return Candidates(
        {
            "original_xyxy": xyxy,
            "input_xywh": xywh,
            "class_scores": np.asarray(scores, dtype=np.float32),
            "nms_indices": np.asarray(kept, dtype=int),
            "final_indices": np.asarray(final, dtype=int),
        },
        0.70,
    )


class ValidationDiagnosticsTest(TestCase):
    def test_stable_image_ids_and_pixel_edges(self):
        class Adapter:
            def predict(self, images):
                return [
                    {
                        "boxes": torch.tensor([[1.5, 2, 11.5, 6]]),
                        "labels": torch.tensor([label]),
                        "scores": torch.tensor([0.5]),
                    }
                    for label in images
                ]

        dataset = [(2, {"image_id": 91}), (1, {"image_id": 7})]
        predictions = collect_detections(Adapter(), dataset, batch_size=2)
        self.assertEqual(
            predictions, [detection(91, [1.5, 2, 10, 4], 0.5, 2), detection(7, [1.5, 2, 10, 4], 0.5)]
        )
        _prepare_inputs(ground_truth(), predictions)
        with self.assertRaisesRegex(ValueError, "Unknown COCO image ID"):
            _prepare_inputs(ground_truth(), [detection(0, [1, 1, 3, 3])])

    def test_validation_guard_rejects_test_path_even_with_valid_id(self):
        image = {"id": 91, "height": 200, "width": 200, "file_name": "yolo/images/test/91.jpg"}
        canonical = [{"id": i, "name": name} for i, name in enumerate(CLASSES, 1)]

        class FakeSamples:
            root = Path("unused")

            def __init__(self):
                self.images = [image]
                self.coco = {"categories": canonical}

            def __len__(self):
                return 1

        manifest = {"images": [{**image, "split": "validation"}]}
        with (
            mock.patch("src.validation_capture.Samples", return_value=FakeSamples()) as samples,
            mock.patch("src.validation_capture.read_json", return_value=manifest),
        ):
            with self.assertRaisesRegex(ValueError, "Invalid validation export path"):
                validation_samples()
            samples.assert_called_once_with("val", False)

    def test_letterbox_to_original_coordinates_with_clipping(self):
        with (
            TemporaryDirectory() as directory,
            mock.patch.dict(os.environ, {"YOLO_CONFIG_DIR": directory, "YOLO_OFFLINE": "true"}),
        ):
            boxes = torch.tensor([[200.0, 198.0, 360.0, 108.0], [320.0, 320.0, 800.0, 800.0]])
            converted = original_xyxy(boxes, (640, 640), (100, 200))
        torch.testing.assert_close(
            converted, torch.tensor([[6.25, 0, 118.75, 28.75], [0, 0, 200, 100.0]])
        )

    def test_low_confidence_classification_and_mixed_evidence(self):
        reference = target(11, 91, [0, 0, 20, 20])
        for scores, expected in (
            ([0.20, 0.1], "low_confidence"),
            ([0.31, 0.7], "classification"),
            ([0.15, 0.7], "ambiguous_score_and_class"),
        ):
            with self.subTest(scores=scores):
                result = dense([[0, 0, 20, 20]], [scores], [0], [0]).trace(reference, 0.30, None, {})
                self.assertEqual(result["stage"], expected)
        result = dense([[0, 0, 20, 20]], [[0.001, 0]], [], []).trace(reference, 0.001, None, {})
        self.assertEqual(result["stage"], "export_score_floor")
        self.assertEqual(result["above_export_floor_count"], 0)

    def test_nms_suppression_is_distinct_from_competition(self):
        from ultralytics.utils.nms import non_max_suppression

        missed = target(11, 91, [0, 0, 10, 10])
        # Both decoded boxes overlap each other above NMS IoU, but only box 0 reaches 0.50 with the reference.
        # An overlapping box in the other class survives class-aware NMS.
        boxes = [[3, 0, 13, 10], [4, 0, 14, 10], [4, 0, 14, 10]]
        scores = [[0.7, 0], [0.8, 0], [0, 0.6]]
        raw = torch.tensor(
            [[8, 5, 10, 10, *scores[0]], [9, 5, 10, 10, *scores[1]], [9, 5, 10, 10, *scores[2]]]
        ).T[None]
        _, indices = non_max_suppression(raw, conf_thres=0.001, iou_thres=0.70, return_idxs=True)
        self.assertEqual(indices[0].tolist(), [1, 2])
        candidate = dense(boxes, scores, indices[0], indices[0])
        outcome = candidate.trace(missed, 0.31, None, {})
        self.assertEqual(outcome["stage"], "nms")
        self.assertEqual(outcome["possible_suppressors_by_raw_id"], {0: [1]})
        self.assertEqual(outcome["competing_candidate_owners"], {})

        other = target(12, 91, [2, 0, 12, 10])
        surviving = dense([[2, 0, 12, 10]], [[0.8, 0]], [0], [0])
        gt, detections = _prepare_inputs(ground_truth(missed, other), list(surviving.records(91)))
        _, matched = traced_matches(gt, detections, 0.31)
        self.assertEqual(matched, {12: 0})
        outcome = surviving.trace(missed, 0.31, None, {0: 12})
        self.assertEqual(outcome["stage"], "competition")
        self.assertEqual(outcome["competing_candidate_owners"], {0: 12})

    def test_cap_and_unexplained_nms_rejection(self):
        reference = target(11, 91, [0, 0, 10, 10])
        boxes = [[0, 0, 10, 10], [20, 20, 30, 30]]
        scores = [[0.4, 0], [0.8, 0]]
        self.assertEqual(
            dense(boxes, scores, [1, 0], [1]).trace(reference, 0.31, None, {})["stage"], "detection_cap"
        )
        self.assertEqual(
            dense(boxes, scores, [1], [1]).trace(reference, 0.31, None, {})["stage"],
            "unknown_nms_rejection",
        )

    def test_common_false_positive_partition_and_stable_ties(self):
        reference = target(11, 91, [0, 0, 20, 20])
        second = target(12, 91, [0, 0, 20, 20])
        gt = ground_truth(reference, second, target(13, 7, [0, 0, 20, 20]))
        detections = [
            detection(91, [0, 0, 20, 20]),
            detection(91, [0, 0, 20, 20]),
            detection(91, [0, 0, 20, 20]),
            detection(91, [0, 0, 20, 20], category=2),
            detection(7, [11, 0, 20, 20]),
            detection(7, [40, 0, 20, 20]),
        ]
        report = operating_point_metrics(gt, detections, score_threshold=0.31)
        events, _ = traced_matches(*_prepare_inputs(gt, detections), threshold=0.31)
        self.assertEqual(events[0], ("true_positives", 11))
        self.assertEqual(events[1], ("true_positives", 12))
        self.assertEqual(report["true_positives"] + report["false_negatives"], 3)
        self.assertEqual(
            report["false_positive_breakdown"],
            {"duplicate": 1, "incorrect_class": 1, "localization": 1, "background": 1},
        )
        self.assertEqual(sum(report["false_positive_breakdown"].values()), report["false_positives"])

    def test_near_miss_association_is_one_to_one_with_signed_errors(self):
        references = [target(11, 91, [0, 0, 20, 20]), target(12, 91, [0, 0, 20, 20])]
        associations = associate_boxes(references, [(5, detection(91, [7, 3, 16, 12]))])
        self.assertEqual(list(associations), [11])
        match = associations[11]
        self.assertTrue(0.10 < match["iou"] < 0.50)
        self.assertAlmostEqual(match["dx"], 0.25)
        self.assertAlmostEqual(match["dy"], -0.05)
        self.assertAlmostEqual(match["log_width"], np.log(0.8))
        self.assertAlmostEqual(match["log_height"], np.log(0.6))
