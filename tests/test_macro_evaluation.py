import unittest

from evaluation.metrics import operating_point_metrics, select_score_threshold


class ThresholdTests(unittest.TestCase):
    def test_macro_threshold_preserves_rare_class(self):
        images = [{"id": i} for i in range(1, 6)]
        truth = {
            "images": images,
            "categories": [{"id": 1, "name": "common"}, {"id": 2, "name": "rare"}],
            "annotations": [
                {"id": i, "image_id": i, "category_id": 1 if i < 5 else 2, "bbox": [0, 0, 4, 4]}
                for i in range(1, 6)
            ],
        }
        preds = [
            {
                "image_id": a["image_id"],
                "category_id": a["category_id"],
                "bbox": a["bbox"],
                "score": 0.9 if a["category_id"] == 1 else 0.2,
            }
            for a in truth["annotations"]
        ]
        preds.extend(
            {"image_id": i, "category_id": 1, "bbox": [8, 8, 4, 4], "score": 0.3} for i in range(1, 4)
        )
        for macro, expected in ((False, 0.5), (True, 0.2)):
            point = select_score_threshold(truth, preds, thresholds=[0.5, 0.2], macro=macro)
            self.assertEqual(point["score_threshold"], expected)

    def test_duplicate_and_wrong_class(self):
        truth = {
            "images": [{"id": 1}],
            "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [2, 3, 5, 4]}],
        }
        preds = [
            {"image_id": 1, "category_id": c, "bbox": [2, 3, 5, 4], "score": s}
            for c, s in [(1, 0.7), (2, 0.9), (1, 0.8)]
        ]
        row = operating_point_metrics(truth, preds, score_threshold=0.5)
        self.assertEqual((row["true_positives"], row["false_positives"]), (1, 2))
        self.assertEqual(row["false_positive_breakdown"]["duplicate"], 1)
        self.assertEqual(row["false_positive_breakdown"]["incorrect_class"], 1)
        self.assertEqual(
            select_score_threshold(truth, preds, thresholds=[0.5, 0.75], macro=True)["score_threshold"],
            0.75,
        )
