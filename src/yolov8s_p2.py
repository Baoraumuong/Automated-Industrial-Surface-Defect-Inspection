"""Four-scale YOLOv8s with native Ultralytics layers and COCO weight transfer."""

import torch
from ultralytics.nn.tasks import DetectionModel

from src.artifacts import write_csv, write_json
from src.config import CLASSES, ROOT
from src.overnight_train import OvernightTrainer

ARCHITECTURE = ROOT / "configs/yolov8s-neu-p2.yaml"


def check_p2(model):
    if (
        type(model) is not DetectionModel
        or model.model[-1].nc != len(CLASSES)
        or model.model[-1].f != [24, 15, 18, 21]
        or model.stride.tolist() != [4, 8, 16, 32]
    ):
        raise ValueError("Expected the six-class NEU P2/P3/P4/P5 model")


def build_p2(coco, verbose=False):
    """Copy compatible tensors by scale, leaving COCO's 80-class outputs behind."""
    old = coco.model[-1]
    if old.nc != 80 or old.f != [15, 18, 21] or coco.stride.tolist() != [8, 16, 32]:
        raise ValueError("Initialize from the original COCO yolov8s.pt")
    model = DetectionModel(str(ARCHITECTURE), verbose=verbose)
    check_p2(model)
    # Layers 0..21 are unchanged. The Detect module moved from 22 to 25
    # and each original scale moved one index to the right inside Detect.
    model.model[:22].load_state_dict(coco.model[:22].state_dict(), strict=True)
    head = model.model[-1]
    for i in range(3):
        head.cv2[i + 1].load_state_dict(old.cv2[i].state_dict())
        head.cv3[i + 1][:-1].load_state_dict(old.cv3[i][:-1].state_dict())
    head.dfl.load_state_dict(old.dfl.state_dict())
    return model


class P2Trainer(OvernightTrainer):
    """Reuse the overnight trainer's atomic checkpoints and CIoU checks."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.resume:
            check_p2(weights)
            return super().get_model(cfg, weights, verbose)
        return build_p2(weights, verbose)

    def verify_setup(self, trainer):
        # The original trainer assumes exactly three towers when counting parameters.
        check_p2(self.model)
        if self.start_epoch != self.state.get("epoch", 0):
            raise RuntimeError("Unexpected resume epoch")
        if self.state:
            self.stopper.best_epoch = self.state["stopper_epoch"]
            self.stopper.best_fitness = self.state["best_fitness"]
            write_csv(self.csv, self.state["history"])
        args = self.spec["args"]
        sizes = (len(self.train_loader.dataset), len(self.test_loader.dataset))
        if sizes != ((2 * args["batch"], 4) if self.spec["smoke"] else (1259, 270)):
            raise RuntimeError(f"Unexpected train and validation sizes {sizes}")
        if not isinstance(self.optimizer, torch.optim.AdamW) or self.amp != args["amp"]:
            raise RuntimeError("Unexpected optimizer or mixed precision setting")
        if any(group["initial_lr"] != 0.001 for group in self.optimizer.param_groups):
            raise RuntimeError("Expected the six-class AdamW learning rate")
        if list(self.data["names"].values()) != CLASSES:
            raise ValueError("Unexpected NEU-DET category order")
        write_json(
            self.folder / f"resolved-{self.start_epoch}.json",
            {
                "args": vars(self.args),
                "optimizer": type(self.optimizer).__name__,
                "accumulate": self.accumulate,
                "strides": self.model.stride.tolist(),
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "transforms": str(self.train_loader.dataset.transforms),
            },
        )
