"""Fine-tune RetinaNet and retain the EMA checkpoint with the best validation COCO AP."""

import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from evaluation.metrics import AP_SCORE_FLOOR, average_precision
from evaluation.runner import collect_detections
from evaluation.runtime import hardware_info
from models import RetinaNetAdapter, build_retinanet, grayscale_to_rgb_tensor
from models.retina_net import INPUT_SIZE, RETINANET_WEIGHTS_NAME, TRAIN_SIZES
from train_ssd import _collate, _lr_factor, _save_checkpoint


MODEL_NAME = "retinanet-resnet50-fpn-v2"
LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0001
WARMUP_EPOCHS = 3
GRAD_CLIP = 10.0
EMA_DECAY = 0.995
FLIP_PROBABILITY = 0.5
CONTRAST_JITTER = 0.25
BRIGHTNESS_JITTER = 0.10


def _training_sample(image, target):
    image = grayscale_to_rgb_tensor(image)
    boxes = target["boxes"].clone()
    if torch.rand(()).item() < FLIP_PROBABILITY:
        image = image.flip(-1)
        boxes[:, [0, 2]] = image.shape[-1] - boxes[:, [2, 0]]
    if torch.rand(()).item() < FLIP_PROBABILITY:
        image = image.flip(-2)
        boxes[:, [1, 3]] = image.shape[-2] - boxes[:, [3, 1]]
    contrast = 1 + (torch.rand(()).item() * 2 - 1) * CONTRAST_JITTER
    brightness = (torch.rand(()).item() * 2 - 1) * BRIGHTNESS_JITTER
    mean = image.mean()
    image = ((image - mean) * contrast + mean + brightness).clamp_(0, 1)
    return image, {"boxes": boxes, "labels": target["labels"] - 1}


def train_retinanet(
    training, validation, checkpoint, *, device, epochs=50, seed=42, learning_rate=LEARNING_RATE,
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
    if checkpoint.is_symlink():
        raise FileExistsError(f"Refusing to use symlink checkpoint path: {checkpoint}")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    resume_state_path = checkpoint.with_name(f"{checkpoint.stem}_resume{checkpoint.suffix}")

    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    amp = use_amp and device.type == "cuda"
    run = {
        "model": MODEL_NAME,
        "pretrained_weights": RETINANET_WEIGHTS_NAME if pretrained else None,
        "split_hash": training.split_hash,
        "seed": seed,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "input_size": [INPUT_SIZE, INPUT_SIZE],
        "physical_batch_size": batch_size,
        "effective_batch_size": effective_batch_size,
        "augmentation": {
            "horizontal_flip": FLIP_PROBABILITY, "vertical_flip": FLIP_PROBABILITY,
            "contrast_jitter": CONTRAST_JITTER, "brightness_jitter": BRIGHTNESS_JITTER,
            "multi_scale_training": list(TRAIN_SIZES),
        },
        "optimization": {
            "optimizer": "SGD", "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY,
            "warmup_epochs": min(WARMUP_EPOCHS, epochs), "schedule": "linear warmup then cosine decay",
            "grad_clip": GRAD_CLIP, "ema_decay": EMA_DECAY,
        },
        "amp": amp,
        "hardware": hardware_info(device, torch.get_num_threads()),
    }
    loader = DataLoader(
        training, batch_size=batch_size, shuffle=True, num_workers=workers,
        collate_fn=_collate, generator=torch.Generator().manual_seed(seed),
        persistent_workers=workers > 0,
    )

    steps_per_epoch = math.ceil(len(training) / effective_batch_size)
    warmup_steps = steps_per_epoch * min(WARMUP_EPOCHS, epochs)
    accumulation_steps = effective_batch_size // batch_size

    # Load existing checkpoint if available
    resumed_data = None
    source_path = resume_state_path if resume_state_path.exists() else (checkpoint if checkpoint.exists() else None)
    if source_path is not None:
        resumed_data = torch.load(source_path, map_location="cpu", weights_only=True)
        saved_run = resumed_data["run"]
        if saved_run["model"] != MODEL_NAME or saved_run["split_hash"] != training.split_hash:
            raise ValueError(f"Existing checkpoint {source_path} must be {MODEL_NAME} with the same manifest")

    model = build_retinanet(pretrained=pretrained and resumed_data is None).to(device)
    if resumed_data is not None:
        model.load_state_dict(resumed_data.get("raw_model_state_dict", resumed_data["model_state_dict"]))

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=learning_rate, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start_epoch = 1
    step = 0
    best_ap, best_epoch, history = -math.inf, None, []

    if resumed_data is not None:
        start_epoch = int(resumed_data["epoch"]) + 1
        best_ap = float(resumed_data.get("best_validation_map_50_95", resumed_data["validation_map_50_95"]))
        best_epoch = resumed_data.get("best_epoch", resumed_data["epoch"])
        history = list(resumed_data.get("history", []))
        step = int(resumed_data.get("step", (start_epoch - 1) * steps_per_epoch))
        if "optimizer_state_dict" in resumed_data:
            optimizer.load_state_dict(resumed_data["optimizer_state_dict"])
        if "ema_state_dict" in resumed_data:
            ema.load_state_dict(resumed_data["ema_state_dict"])
        if "scaler_state_dict" in resumed_data and amp:
            scaler.load_state_dict(resumed_data["scaler_state_dict"])
        print(
            f"Resuming from {source_path} at epoch {start_epoch}/{epochs} "
            f"(best validation mAP@0.5:0.95 {best_ap:.2f} at epoch {best_epoch})",
            flush=True,
        )

    started = perf_counter()

    for epoch in range(start_epoch, epochs + 1):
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
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                ema.update_parameters(model)
                step += 1

        optimizer.zero_grad(set_to_none=True)
        adapter = RetinaNetAdapter(ema.module, device=device, score_threshold=AP_SCORE_FLOOR)
        detections = collect_detections(adapter, validation, batch_size=batch_size)
        ap = average_precision(validation.coco, detections)["map_50_95"]
        if ap is None:
            raise ValueError("Validation requires at least one evaluable ground-truth box")
        loss_value = total_loss / len(training)
        history.append({"epoch": epoch, "training_loss": loss_value, "validation_map_50_95": ap})
        print(f"Epoch {epoch}/{epochs}  loss {loss_value:.4f}  validation mAP@0.5:0.95 {ap:.2f}", flush=True)
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            _save_checkpoint(checkpoint, ema.module, run, epoch, ap)

        # Save latest state after every epoch so interrupted runs resume at epoch + 1
        torch.save(
            {
                "run": run,
                "epoch": epoch,
                "step": step,
                "validation_map_50_95": ap,
                "best_validation_map_50_95": best_ap,
                "best_epoch": best_epoch,
                "model_state_dict": ema.module.state_dict(),
                "raw_model_state_dict": model.state_dict(),
                "ema_state_dict": ema.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "history": history,
            },
            resume_state_path,
        )

    return {
        **run, "checkpoint": str(checkpoint), "best_epoch": best_epoch, "best_validation_map_50_95": best_ap,
        "training_seconds": perf_counter() - started, "history": history,
    }