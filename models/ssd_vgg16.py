"""Torchvision SSD300 with a VGG16 backbone and six NEU-DET foreground classes."""

import numpy as np
import torch
from torch import Tensor
from torchvision.models.detection import SSD300_VGG16_Weights, ssd300_vgg16
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.ssd import SSD


SSD_WEIGHTS_NAME = "SSD300_VGG16_Weights.COCO_V1"
NUM_CLASSES = 7  # Background is ID 0.
NMS_IOU = 0.60
MAX_DETECTIONS = 100


def build_ssd_vgg16(*, pretrained: bool = True, score_threshold: float = 0.001) -> SSD:
    """Build SSD300 using COCO transfer weights or a network-free initialization.

    The native detector resizes and normalizes three-channel float32 inputs
    in [0, 1]. Targets and predictions use original-image XYXY coordinates.
    """
    _validate_score_threshold(score_threshold)
    model = ssd300_vgg16(
        weights=None,
        weights_backbone=None,
        num_classes=NUM_CLASSES,
        score_thresh=score_threshold,
        nms_thresh=NMS_IOU,
        detections_per_img=MAX_DETECTIONS,
    )
    if pretrained:
        # Transfer the COCO backbone and class-agnostic box regression head.
        weights = SSD300_VGG16_Weights.COCO_V1.get_state_dict(check_hash=True, weights_only=True)
        classification_prefix = "head.classification_head."
        transferable_weights = {
            key: value for key, value in weights.items() if not key.startswith(classification_prefix)
        }
        missing, unexpected = model.load_state_dict(transferable_weights, strict=False)
        expected_missing = {
            key for key in model.state_dict() if key.startswith(classification_prefix)
        }
        if set(missing) != expected_missing or unexpected:
            raise RuntimeError(
                f"Incompatible {SSD_WEIGHTS_NAME} checkpoint. "
                f"Missing transfer weights: {sorted(set(missing) - expected_missing)}. "
                f"Unexpected weights: {unexpected}."
            )
    return model


def grayscale_to_rgb_tensor(image: np.ndarray) -> Tensor:
    """Replicate a decoded uint8 grayscale image into a float32 CHW tensor."""
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected a nonempty 2D uint8 grayscale image.")
    rgb = np.repeat(image[None, :, :], 3, axis=0)
    return torch.from_numpy(rgb).to(dtype=torch.float32).div_(255)


def _validate_score_threshold(score_threshold: float) -> None:
    if not 0 <= score_threshold <= 1:
        raise ValueError("The score threshold must be in [0, 1].")


class SSDAdapter:
    """Run native SSD inference from host grayscale arrays or prepared tensors."""

    def __init__(self, model: SSD, *, device: str | torch.device, score_threshold: float):
        _validate_score_threshold(score_threshold)
        self.device = torch.device(device)
        self.model = model.eval().float().to(self.device)
        self.model.score_thresh = score_threshold

    @property
    def candidate_limits(self) -> dict[str, int]:
        return {"topk_candidates_per_class": self.model.topk_candidates}

    @torch.inference_mode()
    def predict(self, images: list[np.ndarray]) -> list[dict[str, Tensor]]:
        inputs = [grayscale_to_rgb_tensor(image).to(self.device) for image in images]
        if not inputs:
            return []
        return [
            {key: value.cpu() for key, value in detection.items()}
            for detection in self.model(inputs)
        ]

    @torch.inference_mode()
    def prepare(self, image: np.ndarray) -> tuple[ImageList, list[tuple[int, int]]]:
        """Prepare one image outside the prepared-tensor timing region."""
        inputs = [grayscale_to_rgb_tensor(image).to(self.device)]
        height, width = image.shape
        prepared, _ = self.model.transform(inputs)
        return prepared, [(height, width)]

    @torch.inference_mode()
    def predict_prepared(
        self, prepared: tuple[ImageList, list[tuple[int, int]]]
    ) -> list[dict[str, Tensor]]:
        """Run the native SSD inference stages after the input transform."""
        images, original_sizes = prepared
        features = list(self.model.backbone(images.tensors).values())
        head_outputs = self.model.head(features)
        anchors = self.model.anchor_generator(images, features)
        detections = self.model.postprocess_detections(head_outputs, anchors, images.image_sizes)
        return self.model.transform.postprocess(detections, images.image_sizes, original_sizes)
