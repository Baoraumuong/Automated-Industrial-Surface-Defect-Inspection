import json
import unittest

from evaluation.runner import evaluate_splits


def _ground_truth(image_id):
    return {
        "images": [{"id": image_id, "width": 200, "height": 200}],
        "categories": [{"id": 6, "name": "scratches"}],
        "annotations": [{"id": image_id, "image_id": image_id, "category_id": 6, "bbox": [10, 20, 30, 40]}],
    }


def _detection(image_id, score):
    return {"image_id": image_id, "category_id": 6, "bbox": [10, 20, 30, 40], "score": score}


class EvaluationReportTest(unittest.TestCase):
    def test_report_serializes_with_distinct_operating_points(self):
        report = evaluate_splits(
            _ground_truth(1), [_detection(1, 0.6), _detection(1, 0.31)],
            _ground_truth(2), [_detection(2, 0.3)],
        )
        report = json.loads(json.dumps(report, allow_nan=False))

        self.assertEqual(report["validation_threshold_selection"]["score_threshold"], 0.35)
        self.assertAlmostEqual(report["test"]["map_50_95"], 100)
        self.assertEqual(report["test"]["ap_by_class"]["scratches"]["category_id"], 6)
        self.assertEqual(report["test"]["operating_point"]["recall"], 0)
        self.assertEqual(report["test_at_timing_threshold"]["recall"], 100)

    def test_empty_predictions_produce_zero_ap(self):
        report = evaluate_splits(_ground_truth(1), [], _ground_truth(2), [])

        self.assertEqual(report["test"]["map_50_95"], 0)
        self.assertEqual(report["test"]["operating_point"]["false_negatives"], 1)
