"""Torchvision RetinaNet v2 (ResNet50-FPN) with six NEU-DET foreground classes."""

import numpy as np
import torch
from torch import Tensor, nn
from torchvision.models.detection import RetinaNet_ResNet50_FPN_V2_Weights, retinanet_resnet50_fpn_v2
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.retinanet import RetinaNet
from torchvision.ops.misc import FrozenBatchNorm2d

from .ssd_vgg16 import grayscale_to_rgb_tensor


RETINANET_WEIGHTS_NAME = "RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1"
NUM_CLASSES = 6  # No background column: training labels are 0-5, adapters return canonical IDs 1-6.
NMS_IOU = 0.60
MAX_DETECTIONS = 100
INPUT_SIZE = 640
TRAIN_SIZES = (512, 576, 704, 768)  # Multi-scale training. Evaluation always uses INPUT_SIZE.
TRAINABLE_BACKBONE = ("layer2", "layer3", "layer4")
CLASSIFIER_PREFIX = "head.classification_head.cls_logits."


def _validate_score_threshold(score_threshold: float) -> None:
    if not 0 <= score_threshold <= 1:
        raise ValueError("The score threshold must be in [0, 1].")


def _freeze_batch_norm(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=child.eps))
        else:
            _freeze_batch_norm(child)


def build_retinanet(*, pretrained: bool = True, score_threshold: float = 0.001) -> RetinaNet:
    """Build RetinaNet v2 using COCO transfer weights or a network-free initialization.

    Both paths share one architecture (frozen batch norm, frozen stem and layer1), so a
    checkpoint trained with pretrained weights loads into ``pretrained=False``.
    """
    _validate_score_threshold(score_threshold)
    model = retinanet_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None,
        num_classes=NUM_CLASSES,
        score_thresh=score_threshold,
        nms_thresh=NMS_IOU,
        detections_per_img=MAX_DETECTIONS,
        min_size=(*TRAIN_SIZES, INPUT_SIZE),
        max_size=max(TRAIN_SIZES),
    )
    _freeze_batch_norm(model.backbone)
    for name, parameter in model.backbone.body.named_parameters():
        parameter.requires_grad_(name.startswith(TRAINABLE_BACKBONE))
    if pretrained:
        weights = RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1.get_state_dict(check_hash=True, weights_only=True)
        transferable = {key: value for key, value in weights.items() if not key.startswith(CLASSIFIER_PREFIX)}
        missing, unexpected = model.load_state_dict(transferable, strict=False)
        expected_missing = {key for key in model.state_dict() if key.startswith(CLASSIFIER_PREFIX)}
        if set(missing) != expected_missing or unexpected:
            raise RuntimeError(
                f"Incompatible {RETINANET_WEIGHTS_NAME} checkpoint. "
                f"Missing transfer weights: {sorted(set(missing) - expected_missing)}. "
                f"Unexpected weights: {unexpected}."
            )
    return model


def _canonical_labels(detections: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
    return [{**detection, "labels": detection["labels"] + 1} for detection in detections]


class RetinaNetAdapter:
    """Run native RetinaNet inference from host grayscale arrays or prepared tensors."""

    def __init__(self, model: RetinaNet, *, device: str | torch.device, score_threshold: float):
        _validate_score_threshold(score_threshold)
        self.device = torch.device(device)
        self.model = model.eval().float().to(self.device)
        self.model.score_thresh = score_threshold

    @property
    def candidate_limits(self) -> dict[str, int]:
        return {"topk_candidates_per_level": self.model.topk_candidates}

    @torch.inference_mode()
    def predict(self, images: list[np.ndarray]) -> list[dict[str, Tensor]]:
        inputs = [grayscale_to_rgb_tensor(image).to(self.device) for image in images]
        if not inputs:
            return []
        return [
            {key: value.cpu() for key, value in detection.items()}
            for detection in _canonical_labels(self.model(inputs))
        ]

    @torch.inference_mode()
    def prepare(self, image: np.ndarray) -> tuple[ImageList, list[tuple[int, int]]]:
        """Prepare one image outside the prepared-tensor timing region."""
        prepared, _ = self.model.transform([grayscale_to_rgb_tensor(image).to(self.device)])
        height, width = image.shape
        return prepared, [(height, width)]

    @torch.inference_mode()
    def predict_prepared(
        self, prepared: tuple[ImageList, list[tuple[int, int]]]
    ) -> list[dict[str, Tensor]]:
        """Run the native RetinaNet inference stages after the input transform."""
        images, original_sizes = prepared
        features = list(self.model.backbone(images.tensors).values())
        head_outputs = self.model.head(features)
        anchors = self.model.anchor_generator(images, features)
        locations = [feature.shape[2] * feature.shape[3] for feature in features]
        per_location = head_outputs["cls_logits"].shape[1] // sum(locations)
        sizes = [count * per_location for count in locations]
        split_outputs = {key: list(value.split(sizes, dim=1)) for key, value in head_outputs.items()}
        split_anchors = [list(image_anchors.split(sizes)) for image_anchors in anchors]
        detections = self.model.postprocess_detections(split_outputs, split_anchors, images.image_sizes)
        detections = self.model.transform.postprocess(detections, images.image_sizes, original_sizes)
        return _canonical_labels(detections)