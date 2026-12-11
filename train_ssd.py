"""Fine-tune SSD300 and retain the checkpoint with the best validation COCO AP."""

import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.metrics import AP_SCORE_FLOOR, average_precision
from evaluation.runner import collect_detections
from evaluation.runtime import hardware_info
from models import SSD_WEIGHTS_NAME, SSDAdapter, build_ssd_vgg16, grayscale_to_rgb_tensor


MODEL_NAME = "ssd-vgg16"
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 3
FLIP_PROBABILITY = 0.5


def _collate(batch):
    return tuple(zip(*batch))


def _training_sample(image, target):
    image = grayscale_to_rgb_tensor(image)
    boxes = target["boxes"].clone()
    if torch.rand(()).item() < FLIP_PROBABILITY:
        image = image.flip(-1)
        boxes[:, [0, 2]] = image.shape[-1] - boxes[:, [2, 0]]
    if torch.rand(()).item() < FLIP_PROBABILITY:
        image = image.flip(-2)
        boxes[:, [1, 3]] = image.shape[-2] - boxes[:, [3, 1]]
    return image, {"boxes": boxes, "labels": target["labels"]}


def _lr_factor(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return 0.1 + 0.9 * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    return 0.5 * (1 + math.cos(math.pi * progress))


def _save_checkpoint(path, model, run, epoch, validation_map):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".ssd-", delete=False) as file:
            temporary = Path(file.name)
            torch.save({
                "model_state_dict": model.state_dict(),
                "run": run,
                "epoch": epoch,
                "validation_map_50_95": validation_map,
            }, file)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def train_ssd(
    training, validation, checkpoint, *, device, epochs=100, seed=42, learning_rate=0.003,
    batch_size=4, effective_batch_size=16, workers=0, pretrained=True, use_amp=True,
):
    if min(epochs, batch_size, effective_batch_size) < 1 or workers < 0:
        raise ValueError("Epochs and batch sizes must be positive and workers must be nonnegative")
    if effective_batch_size % batch_size:
        raise ValueError("The physical batch size must divide the effective batch size")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("The learning rate must be finite and positive")
    if not len(training) or not len(validation) or training.split_hash != validation.split_hash:
        raise ValueError("Training and validation must be nonempty and share a frozen manifest")
    if {image["id"] for image in training.coco["images"]} & {image["id"] for image in validation.coco["images"]}:
        raise ValueError("Training and validation must have disjoint image IDs")

    checkpoint = Path(checkpoint)
    if checkpoint.exists() or checkpoint.is_symlink():
        raise FileExistsError(f"Choose a new checkpoint path. Already exists: {checkpoint}")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    amp = use_amp and device.type == "cuda"
    run = {
        "model": MODEL_NAME,
        "pretrained_weights": SSD_WEIGHTS_NAME if pretrained else None,
        "split_hash": training.split_hash,
        "seed": seed,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "input_size": [300, 300],
        "physical_batch_size": batch_size,
        "effective_batch_size": effective_batch_size,
        "augmentation": {"horizontal_flip": FLIP_PROBABILITY, "vertical_flip": FLIP_PROBABILITY},
        "optimization": {
            "optimizer": "SGD", "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY,
            "warmup_epochs": min(WARMUP_EPOCHS, epochs), "schedule": "linear warmup then cosine decay",
        },
        "amp": amp,
        "hardware": hardware_info(device, torch.get_num_threads()),
    }
    loader = DataLoader(
        training, batch_size=batch_size, shuffle=True, num_workers=workers,
        collate_fn=_collate, generator=torch.Generator().manual_seed(seed),
        persistent_workers=workers > 0,
    )
    model = build_ssd_vgg16(pretrained=pretrained).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    steps_per_epoch = math.ceil(len(training) / effective_batch_size)
    warmup_steps = steps_per_epoch * min(WARMUP_EPOCHS, epochs)
    accumulation_steps = effective_batch_size // batch_size
    step = 0
    best_ap, best_epoch, history = -math.inf, None, []
    started = perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for index, (images, targets) in enumerate(loader):
            group_offset = index % accumulation_steps
            if group_offset == 0:
                group_size = min(effective_batch_size, len(training) - index * batch_size)
                optimizer.param_groups[0]["lr"] = learning_rate * _lr_factor(
                    step, warmup_steps, epochs * steps_per_epoch
                )
                optimizer.zero_grad(set_to_none=True)

            samples = [_training_sample(image, target) for image, target in zip(images, targets, strict=True)]
            inputs = [image.to(device) for image, _ in samples]
            annotations = [{key: value.to(device) for key, value in target.items()} for _, target in samples]
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = sum(model(inputs, annotations).values())
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite training loss in epoch {epoch}, minibatch {index + 1}")
            total_loss += loss_value * len(images)
            scaler.scale(loss * (len(images) / group_size)).backward()

            if group_offset == accumulation_steps - 1 or index == len(loader) - 1:
                scaler.step(optimizer)
                scaler.update()
                step += 1

        optimizer.zero_grad(set_to_none=True)
        adapter = SSDAdapter(model, device=device, score_threshold=AP_SCORE_FLOOR)
        detections = collect_detections(adapter, validation, batch_size=batch_size)
        ap = average_precision(validation.coco, detections)["map_50_95"]
        if ap is None:
            raise ValueError("Validation requires at least one evaluable ground-truth box")
        loss_value = total_loss / len(training)
        history.append({"epoch": epoch, "training_loss": loss_value, "validation_map_50_95": ap})
        print(f"Epoch {epoch}/{epochs}  loss {loss_value:.4f}  validation mAP@0.5:0.95 {ap:.2f}", flush=True)
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            _save_checkpoint(checkpoint, model, run, epoch, ap)

    return {
        **run, "checkpoint": str(checkpoint), "best_epoch": best_epoch, "best_validation_map_50_95": best_ap,
        "training_seconds": perf_counter() - started, "history": history,
    }
