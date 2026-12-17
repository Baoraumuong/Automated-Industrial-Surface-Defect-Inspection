import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.artifacts import write_json
from src.config import ROOT
from src.overnight_compare import closest_threshold, update_log
from src.overnight_protocol import COCO, HISTORICAL, specification


class OvernightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.environment = patch.dict(
            os.environ, {"YOLO_CONFIG_DIR": cls.work.name, "YOLO_OFFLINE": "true"}
        )
        cls.environment.start()
        cls.addClassCleanup(cls.work.cleanup)
        cls.addClassCleanup(cls.environment.stop)
        torch.set_num_threads(2)

    def test_geometry_gradients_and_stability(self):
        from ultralytics.utils.metrics import bbox_iou

        from src.overnight_loss import eiou_loss

        pred = torch.tensor([[0.0, 0.0, 2.0, 2.0]] * 4, requires_grad=True)
        target = torch.tensor(
            [[0.0, 0.0, 2.0, 2.0], [1.0, 0.0, 3.0, 2.0], [3.0, 0.0, 5.0, 2.0], [0.5, 0.5, 1.5, 1.5]]
        )
        values = eiou_loss(pred, target)
        expected = torch.tensor([[0.0], [2 / 3 + 1 / 13], [1 + 9 / 29], [1.25]])
        torch.testing.assert_close(values, expected)
        ciou = 1 - bbox_iou(pred, target, xywh=False, CIoU=True)
        self.assertAlmostEqual(ciou[-1].item(), 0.75, places=6)
        values.sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad[1:].abs().sum(-1) > 0).all())
        zero = torch.zeros(3, 4, dtype=torch.float16, requires_grad=True)
        result = eiou_loss(zero, zero)
        self.assertTrue(result.dtype == torch.float32 and torch.isfinite(result).all())
        result.sum().backward()
        self.assertTrue(torch.isfinite(zero.grad).all())
        with self.assertRaises(ValueError):
            eiou_loss(pred, target[:1])

    def test_fixed_predictions_and_empty_foreground(self):
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils.loss import v8DetectionLoss

        from src.overnight_loss import EfficientDetectionModel

        torch.manual_seed(42)
        native = DetectionModel("yolov8s.yaml", nc=6, verbose=False)
        native.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        trial = EfficientDetectionModel("yolov8s.yaml", nc=6, verbose=False)
        trial.args = native.args
        trial.load_state_dict(native.state_dict())
        images = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            predictions = native(images)
            torch.testing.assert_close(predictions, trial(images), rtol=0, atol=0)
        batch = {
            "batch_idx": torch.tensor([0.0, 1.0]),
            "cls": torch.tensor([[0.0], [4.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.8, 0.8], [0.4, 0.4, 0.5, 0.6]]),
        }
        baseline, treatment = native.init_criterion(), trial.init_criterion()
        assigned = []

        def save_assignment(module, args, result):
            assigned.append(tuple(tensor.clone() for tensor in result))

        baseline.assigner.register_forward_hook(save_assignment)
        treatment.assigner.register_forward_hook(save_assignment)
        original = v8DetectionLoss(native)(predictions, batch)
        ciou = baseline(predictions, batch)
        eiou = treatment(predictions, batch)
        torch.testing.assert_close(original, ciou, rtol=0, atol=0)
        torch.testing.assert_close(assigned[0], assigned[1], rtol=0, atol=0)
        self.assertTrue(assigned[0][3].any())
        torch.testing.assert_close(ciou[1][1:], eiou[1][1:], rtol=0, atol=0)
        self.assertNotEqual(ciou[1][0].item(), eiou[1][0].item())
        empty = {name: tensor[:0] for name, tensor in batch.items()}
        empty_loss = treatment(predictions, empty)
        torch.testing.assert_close(empty_loss, baseline(predictions, empty))
        self.assertTrue(torch.isfinite(empty_loss[1]).all())
        self.assertEqual(empty_loss[1][[0, 2]].tolist(), [0.0, 0.0])

    def test_spec_and_resume_guard(self):
        from src.overnight_train import checkpoint_state

        base, trial = specification("B0"), specification("E1")
        self.assertEqual({k for k in base if base[k] != trial[k]}, {"regression"})
        self.assertNotEqual(HISTORICAL["best.pt"], COCO)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "spec.json", base)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                checkpoint_state(root, trial)
            write_json(root / "progress.json", {"last": "missing.pt"})
            with self.assertRaisesRegex(ValueError, "Damaged"):
                checkpoint_state(root, base)

    def test_recall_ties_and_log_idempotence(self):
        events = [
            (0.9, 1, "true_positives"),
            (0.8, 2, "duplicate"),
            (0.7, 1, "true_positives"),
            (0.7, 1, "true_positives"),
        ]
        self.assertEqual(closest_threshold(events, 2), 0.9)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            log = folder / "bottleneck_analysis.md"
            log.write_text("Earlier evidence\n", encoding="utf-8")
            update_log(folder, "# Comparison\nTest content", "fixture")
            previous = log.read_bytes()
            update_log(folder, "# Comparison\nTest content", "fixture")
            self.assertEqual(previous, log.read_bytes())
            self.assertTrue(previous.startswith(b"Earlier evidence"))

    def test_notebook_launch_requires_explicit_flag(self):
        notebook = json.loads((ROOT / "notebooks/YOLOv8s_overnight.ipynb").read_text(encoding="utf-8"))
        cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for cell in cells:
            ast.parse(cell)
        launch = [cell for cell in cells if "--launch" in cell or "START_FULL_RUN" in cell]
        self.assertEqual(len(launch), 1)
        flag, guard = ast.parse(launch[0]).body
        self.assertEqual(flag.targets[0].id, "START_FULL_RUN")
        self.assertIs(ast.literal_eval(flag.value), False)
        self.assertIsInstance(guard, ast.If)
        self.assertEqual(guard.test.id, "START_FULL_RUN")
        self.assertEqual(guard.body[0].value.func.id, "run_project")
        self.assertEqual(guard.orelse[0].value.func.id, "print")

    def test_export_accepts_only_validation(self):
        from src.overnight_protocol import export_validation

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.overnight_protocol.validation_samples", return_value=[]) as samples,
            patch("src.overnight_protocol.Detector.load") as load,
        ):
            from src.config import CLASSES

            load.return_value.model.names = dict(enumerate(CLASSES))
            path = Path(directory) / "val.json"
            self.assertEqual(export_validation(Path("fixture.pt"), path, "cpu"), [])
            self.assertEqual(export_validation(Path("fixture.pt"), path, "cpu"), [])
            samples.assert_called_once_with()
            load.assert_called_once()
