import json
import unittest

from evaluation.metrics import operating_point_metrics, precision_recall
from evaluation.runner import evaluate_splits


def _ground_truth(image_id):
    return {
        "images": [{"id": image_id, "width": 200, "height": 200}],
        "categories": [{"id": 6, "name": "scratches"}],
        "annotations": [
            {"id": image_id, "image_id": image_id, "category_id": 6, "bbox": [10, 20, 30, 40]}
        ],
    }


def _detection(image_id, score):
    return {"image_id": image_id, "category_id": 6, "bbox": [10, 20, 30, 40], "score": score}


class EvaluationReportTest(unittest.TestCase):
    def test_report_serializes_with_distinct_operating_points(self):
        report = evaluate_splits(
            _ground_truth(1),
            [_detection(1, 0.6), _detection(1, 0.31)],
            _ground_truth(2),
            [_detection(2, 0.3)],
        )
        report = json.loads(json.dumps(report, allow_nan=False))

        self.assertEqual(report["threshold"], 0.32)
        self.assertAlmostEqual(report["test"]["map_50_95"], 100)
        self.assertEqual(report["test"]["ap_by_class"]["scratches"]["category_id"], 6)
        self.assertEqual(report["test"]["operating_point"]["recall"], 0)
        self.assertEqual(report["validation"]["macro_f1"], 100)
        point = operating_point_metrics(_ground_truth(2), [_detection(2, 0.3)], score_threshold=0.25)
        self.assertEqual(point["recall"], 100)

    def test_rejects_overlapping_splits(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            evaluate_splits(_ground_truth(1), [], _ground_truth(1), [])

    def test_empty_predictions_produce_zero_ap(self):
        report = evaluate_splits(_ground_truth(1), [], _ground_truth(2), [])

        self.assertEqual(report["test"]["map_50_95"], 0)
        self.assertEqual(report["test"]["operating_point"]["false_negatives"], 1)

    def test_precision_curves_and_ap75_share_the_same_predictions(self):
        # A horizontal shift of six pixels gives IoU 2/3 for a box of width 30.
        prediction = _detection(1, 0.8)
        prediction["bbox"][0] += 6
        summary, curves = precision_recall(_ground_truth(1), [prediction])
        self.assertAlmostEqual(summary["map_50"], 100)
        self.assertEqual(summary["map_75"], 0)
        self.assertEqual(summary["ap_by_class"]["scratches"]["ap_75"], 0)
        self.assertEqual(len(curves), 202)
        self.assertEqual({r["precision"] for r in curves if r["iou"] == 0.75}, {0.0})
