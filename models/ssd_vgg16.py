"""Torchvision SSD300 with a VGG16 backbone and six NEU-DET foreground classes."""

from torchvision.models.detection import SSD300_VGG16_Weights, ssd300_vgg16
from torchvision.models.detection.ssd import SSD

from evaluation.metrics import AP_SCORE_FLOOR, MAX_DETECTIONS

SSD_WEIGHTS_NAME = "SSD300_VGG16_Weights.COCO_V1"


def build_ssd_vgg16(*, pretrained: bool, num_classes: int, nms: float) -> SSD:
    """Build SSD300 using COCO transfer weights or a network-free initialization.

    The native detector resizes and normalizes three-channel float32 inputs
    in [0, 1]. Targets and predictions use original-image XYXY coordinates.
    """
    model = ssd300_vgg16(
        weights=None,
        weights_backbone=None,
        num_classes=num_classes,
        score_thresh=AP_SCORE_FLOOR,
        nms_thresh=nms,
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
        expected_missing = {key for key in model.state_dict() if key.startswith(classification_prefix)}
        if set(missing) != expected_missing or unexpected:
            raise RuntimeError(
                f"Incompatible {SSD_WEIGHTS_NAME} checkpoint. "
                f"Missing transfer weights: {sorted(set(missing) - expected_missing)}. "
                f"Unexpected weights: {unexpected}."
            )
    return model
