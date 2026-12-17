"""Four-scale YOLOv8s with the overnight EIoU penalty for all positive boxes."""

from ultralytics.nn.tasks import DetectionModel

from src.overnight_loss import EfficientBboxLoss
from src.yolov8s_p2 import ARCHITECTURE, P2Trainer, build_p2, check_p2


def install_eiou(model):
    """Build on the final training device, preserving native assignment, BCE and DFL."""
    check_p2(model)
    criterion = model.init_criterion()
    criterion.bbox_loss = EfficientBboxLoss(criterion.reg_max).to(criterion.device)
    model.criterion = criterion
    # This simple marker survives optimizer stripping without custom inference classes.
    model.neu_regression = "eiou"


def check_hybrid(model):
    check_p2(model)
    if getattr(model, "neu_regression", None) != "eiou":
        raise ValueError("Expected a P2 + EIoU checkpoint")


class HybridTrainer(P2Trainer):
    """Use the original P2 initialization and reattach EIoU after each resume."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        if not self.resume:
            return build_p2(weights, verbose)
        check_hybrid(weights)
        model = DetectionModel(str(ARCHITECTURE), verbose=verbose)
        model.load_state_dict(weights.state_dict(), strict=True)
        return model

    def verify_setup(self, trainer):
        if self.regression != "eiou":
            raise ValueError("The hybrid trainer requires the EIoU specification")
        super().verify_setup(trainer)
        # The validator computes its losses with the moving-average copy. Both
        # copies must use EIoU, including on the first minibatch after recovery.
        install_eiou(self.model)
        install_eiou(self.ema.ema)
