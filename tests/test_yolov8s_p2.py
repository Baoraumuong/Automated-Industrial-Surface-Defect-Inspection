"""Regression checks for the parallel P2 path. No network or training data needed."""

import unittest

import torch
from ultralytics.nn.tasks import DetectionModel

from src.yolov8s_p2 import build_p2, check_p2


class TestP2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(min(4, previous))
        cls.base = DetectionModel("yolov8s.yaml", verbose=False).eval()
        cls.p2 = build_p2(cls.base).eval()

    def test_four_scales(self):
        check_p2(self.p2)
        self.assertEqual(self.p2.model[22].f, 15)
        self.assertEqual(self.p2.model[23].f, [-1, 2])
        with torch.inference_mode():
            decoded, raw = self.p2(torch.zeros(1, 3, 640, 640))
        self.assertEqual(tuple(decoded.shape), (1, 10, 34000))
        self.assertEqual([tuple(x.shape) for x in raw], [(1, 70, s, s) for s in (160, 80, 40, 20)])

    def test_original_scales_and_weight_transfer(self):
        self.assertEqual(self.base.stride.tolist(), [8, 16, 32])
        with torch.inference_mode():
            x = torch.rand(1, 3, 160, 160)
            _, old = self.base(x)
            _, new = self.p2(x)
            for i in range(3):
                # Regression outputs and both pre-classifier layers must survive the index shift.
                torch.testing.assert_close(old[i][:, :64], new[i + 1][:, :64], rtol=0, atol=0)
                source = self.base.model[-1].cv3[i][:-1]
                target = self.p2.model[-1].cv3[i + 1][:-1]
                for a, b in zip(source.parameters(), target.parameters(), strict=True):
                    self.assertNotEqual(a.data_ptr(), b.data_ptr())
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            check_p2(self.base)

    def test_p2_receives_gradients(self):
        _, raw = self.p2(torch.randn(1, 3, 128, 128))
        branch = self.p2.model[-1]
        weights = [
            self.p2.model[24].cv2.conv.weight,
            branch.cv2[0][-1].weight,
            branch.cv3[0][-1].weight,
        ]
        for grad in torch.autograd.grad(raw[0].sum(), weights):
            self.assertTrue(torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0)


if __name__ == "__main__":
    unittest.main()
