"""RetinaNet training recipe using AdamW."""

import torch
from src.trainers.common_trainer import default_augment, run_tv_training


def _retinanet_optimizer(model, cfg):
    lr = cfg["lr"]
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0005), lr


def train_retinanet(variant: str, smoke: bool, device: str) -> None:
    run_tv_training(
        "retinanet",
        variant,
        smoke,
        device,
        build_optimizer_fn=_retinanet_optimizer,
        augment_fn=default_augment,
    )
