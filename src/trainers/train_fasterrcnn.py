# src/trainers/train_fasterrcnn.py
import torch
from src.trainers.common_trainer import MOMENTUM, WEIGHT_DECAY, run_tv_training


def _sgd_optimizer(model, cfg):
    return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=MOMENTUM, weight_decay=WEIGHT_DECAY), cfg["lr"]


def train_fasterrcnn(variant: str, smoke: bool, device: str) -> None:
    run_tv_training("fasterrcnn", variant, smoke, device, build_optimizer_fn=_sgd_optimizer)
