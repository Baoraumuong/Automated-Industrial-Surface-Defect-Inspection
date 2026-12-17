"""Verify the hybrid loss, feature gradients and isolation from other variants."""

import unittest
from types import SimpleNamespace

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss

from src.overnight_loss import EfficientBboxLoss
from src.yolov8s_hybrid import check_hybrid, install_eiou
from src.yolov8s_p2 import ARCHITECTURE


class TestHybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_eiou_changes_only_box_loss_and_reaches_p2(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = DetectionModel(str(ARCHITECTURE), verbose=False)
            model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
            raw = model(torch.randn(2, 3, 160, 160))
        batch = {
            "batch_idx": torch.tensor([0.0, 1.0]),
            "cls": torch.tensor([[0.0], [4.0]]),
            "bboxes": torch.tensor([[0.51, 0.48, 0.23, 0.36], [0.4, 0.4, 0.25, 0.48]]),
        }
        ciou = model.init_criterion()
        with torch.no_grad():
            _, native = ciou(raw, batch)
        install_eiou(model)
        check_hybrid(model)
        self.assertIs(type(model.criterion.bbox_loss), EfficientBboxLoss)
        self.assertIs(type(ciou.bbox_loss), BboxLoss)
        total, hybrid = model.loss(batch, raw)
        torch.testing.assert_close(native[1:], hybrid[1:], rtol=0, atol=0)
        self.assertNotEqual(native[0].item(), hybrid[0].item())
        self.assertTrue(torch.isfinite(hybrid).all())
        # Only the regression term contributes to this gradient.
        weights = [model.model[24].cv2.conv.weight, model.model[-1].cv2[0][-1].weight]
        for grad in torch.autograd.grad(total[0], weights):
            self.assertTrue(torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0)

    def test_reject_other_variants(self):
        with self.assertRaises(ValueError):
            check_hybrid(DetectionModel(str(ARCHITECTURE), verbose=False))
        with self.assertRaises(ValueError):
            install_eiou(DetectionModel("yolov8s.yaml", nc=6, verbose=False))
