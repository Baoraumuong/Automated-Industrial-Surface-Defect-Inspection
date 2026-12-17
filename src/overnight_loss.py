"""Local YOLOv8 detection model for the EIoU treatment (Ultralytics 8.3.221)."""

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import bbox2dist


def eiou_loss(pred, target):
    """Aligned XYXY boxes, returning one FP32 loss per row with a trailing singleton."""
    if pred.shape != target.shape or pred.ndim < 2 or pred.shape[-1] != 4:
        raise ValueError("EIoU requires aligned (..., 4) XYXY tensors")
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p0, p1 = pred.float().chunk(2, -1)
        t0, t1 = target.float().chunk(2, -1)
        pred_size = (p1 - p0).clamp_min(0)
        true_size = (t1 - t0).clamp_min(0)
        overlap = (torch.minimum(p1, t1) - torch.maximum(p0, t0)).clamp_min(0)
        intersection = overlap.prod(-1, keepdim=True)
        union = pred_size.prod(-1, keepdim=True) + true_size.prod(-1, keepdim=True) - intersection
        iou = intersection / union.clamp_min(1e-7)
        enclosing = torch.maximum(p1, t1) - torch.minimum(p0, t0)
        center_delta = (p0 + p1 - t0 - t1) * 0.5
        center = center_delta.square().sum(-1, keepdim=True) / enclosing.square().sum(
            -1, keepdim=True
        ).clamp_min(1e-7)
        size = (pred_size - true_size).square() / enclosing.square().clamp_min(1e-7)
        return 1 - iou + center + size.sum(-1, keepdim=True)


class EfficientBboxLoss(BboxLoss):
    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
    ):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        penalty = eiou_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_box = (penalty * weight).sum() / target_scores_sum
        # Same target distances, native DFL module and normalization as pinned BboxLoss.forward.
        if self.dfl_loss:
            distances = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            distribution = pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max)
            loss_dfl = (
                self.dfl_loss(distribution, distances[fg_mask]) * weight
            ).sum() / target_scores_sum
        else:
            loss_dfl = pred_dist.new_zeros(())
        return loss_box, loss_dfl


class EfficientDetectionModel(DetectionModel):
    """Importable type preserves loss choice even when strip_optimizer clears criterion."""

    def init_criterion(self):
        criterion = v8DetectionLoss(self)
        criterion.bbox_loss = EfficientBboxLoss(criterion.reg_max).to(criterion.device)
        return criterion
