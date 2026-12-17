"""Native detector construction and a shared decoded-image inference interface."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from evaluation.metrics import AP_SCORE_FLOOR, MAX_DETECTIONS
from models.ssd_vgg16 import build_ssd_vgg16
from src.config import CLASSES, DATA, MODELS, outputs
from src.samples import grayscale_to_rgb_tensor


def setup() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(DATA["training_seed"])
    np.random.seed(DATA["training_seed"])
    torch.manual_seed(DATA["training_seed"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(outputs(False) / ".ultralytics"))
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(outputs(False) / ".matplotlib"))


def auto_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _ignore_background(module, args, logits):
    if not module.training:
        logits[..., 0] = -torch.inf
    return logits


def build_tv(name: str, pretrained: bool, smoke: bool):
    cfg = MODELS[name]
    classes = len(CLASSES) + 1
    if name == "ssd300":
        return build_ssd_vgg16(pretrained=pretrained, num_classes=classes, nms=cfg["nms"])
    kwargs = {
        "min_size": 320 if smoke else cfg["min_size"],
        "max_size": 320 if smoke else cfg["max_size"],
        "weights": "DEFAULT" if pretrained else None,
        "weights_backbone": None,
    }
    if name == "fasterrcnn":
        model = detection.fasterrcnn_resnet50_fpn_v2(**kwargs, box_score_thresh=AP_SCORE_FLOOR)
        model.roi_heads.box_predictor = FastRCNNPredictor(
            model.roi_heads.box_predictor.cls_score.in_features, classes
        )
    elif name == "retinanet":
        model = detection.retinanet_resnet50_fpn_v2(
            **kwargs, score_thresh=AP_SCORE_FLOOR, detections_per_img=MAX_DETECTIONS
        )
        head = model.head.classification_head
        head.num_classes = classes
        head.cls_logits = nn.Conv2d(
            head.cls_logits.in_channels, head.num_anchors * classes, 3, padding=1
        )
        nn.init.normal_(head.cls_logits.weight, std=0.01)
        nn.init.constant_(head.cls_logits.bias, -math.log(99))
        head.register_forward_hook(_ignore_background)
    else:
        raise ValueError(name)
    return model


class Detector:
    def __init__(self, name: str, model, device: str, smoke: bool = False):
        self.name, self.model, self.device, self.smoke = name, model, device, smoke
        self.score = AP_SCORE_FLOOR
        self.nms = MODELS[name]["nms"]

    @classmethod
    def load(cls, name: str, path: Path, device: str, smoke: bool = False):
        if name.startswith("yolo"):
            from ultralytics import YOLO

            model = YOLO(str(path))
        else:
            model = build_tv(name, False, smoke)
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
            )
        model.to(device)
        return cls(name, model, device, smoke)

    @torch.inference_mode()
    def predict(self, images: list[np.ndarray]) -> list[dict]:
        if self.name.startswith("yolo"):
            rgb = [np.repeat(im[..., None], 3, axis=2) for im in images]
            results = self.model.predict(
                rgb,
                imgsz=320 if self.smoke else MODELS[self.name]["imgsz"],
                # A torch.device keeps native CPU inference from hiding CUDA for later models.
                device=torch.device(self.device),
                conf=self.score,
                iou=self.nms,
                max_det=MAX_DETECTIONS,
                verbose=False,
            )
            return [
                {
                    "boxes": r.boxes.xyxy.cpu(),
                    "labels": r.boxes.cls.long().cpu() + 1,
                    "scores": r.boxes.conf.cpu(),
                }
                for r in results
            ]
        post = self.model.roi_heads if self.name == "fasterrcnn" else self.model
        post.score_thresh, post.nms_thresh = self.score, self.nms
        inputs = [grayscale_to_rgb_tensor(im).to(self.device) for im in images]
        return [{k: v.cpu() for k, v in pred.items()} for pred in self.model.eval()(inputs)]
