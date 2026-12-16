"""Torchvision training helpers shared by the SSD and benchmark trainers."""

import math
from pathlib import Path

import torch

from models.ssd_vgg16 import grayscale_to_rgb_tensor
from src.artifacts import atomic_writer

FLIP_PROBABILITY = 0.5


def collate_detections(batch):
    return tuple(zip(*batch))


def flipped_sample(image, target):
    image = grayscale_to_rgb_tensor(image)
    boxes = target["boxes"].clone()
    if torch.rand(()).item() < FLIP_PROBABILITY:
        image = image.flip(-1)
        boxes[:, [0, 2]] = image.shape[-1] - boxes[:, [2, 0]]
    if torch.rand(()).item() < FLIP_PROBABILITY:
        image = image.flip(-2)
        boxes[:, [1, 3]] = image.shape[-2] - boxes[:, [3, 1]]
    return image, {"boxes": boxes, "labels": target["labels"]}


def warmup_cosine_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return 0.1 + 0.9 * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    return 0.5 * (1 + math.cos(math.pi * progress))


def write_checkpoint(path: Path, state: dict) -> None:
    with atomic_writer(path) as file:
        torch.save(state, file)
