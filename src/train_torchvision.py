"""Train and resume COCO-initialized Torchvision detectors on NEU-DET."""

from __future__ import annotations

import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from evaluation.metrics import AP_SCORE_FLOOR, average_precision
from evaluation.runner import collect_detections
from evaluation.runtime import hardware_info
from models.ssd_vgg16 import SSD_WEIGHTS_NAME, SSDAdapter, build_ssd_vgg16, grayscale_to_rgb_tensor
from src.artifacts import read_json, write_json
from src.config import DATA, MODELS, outputs, parser, run_name
from src.detectors import Detector, auto_device, build_tv, setup
from src.samples import Samples, split_hash
from src.training import (
    FLIP_PROBABILITY,
    collate_detections,
    flipped_sample,
    warmup_cosine_factor,
    write_checkpoint,
)
from src.training_curves import training_curves

LEGACY_SSD_MODEL_NAME = "ssd-vgg16"
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 3


def augment(image, target, variant: str):
    if variant == "minimal":
        return grayscale_to_rgb_tensor(image), target
    # The baseline uses both flips. Domain augmentation also varies grayscale intensity.
    image, target = flipped_sample(image, target)
    if variant == "domain":
        contrast, brightness = torch.rand(2) * 0.2 + 0.9
        image = ((image - image.mean()) * contrast + image.mean()) * brightness
    return image.clamp_(0, 1), target


def train(name: str, variant: str, smoke: bool, device: str) -> None:
    setup()
    cfg = MODELS[name]
    out = outputs(smoke)
    tag = run_name(name, variant)
    folder = out / "checkpoints"
    folder.mkdir(exist_ok=True, parents=True)
    latest, best = folder / f"{tag}_latest.pt", folder / f"{tag}.pt"
    epochs = 1 if smoke else cfg["epochs"]
    train_data, val = Samples("train", smoke), Samples("val", smoke)
    batch = 2 if smoke else cfg["batch"]
    recipe = dict(
        model=name,
        variant=variant,
        cfg=cfg,
        split=split_hash(smoke),
        seed=DATA["training_seed"],
        smoke=smoke,
        epochs=epochs,
        batch=batch,
    )
    limit = epochs
    if variant != "baseline":
        limit = len(read_json(out / "metrics" / f"{name}_training.json")["history"])
    state = torch.load(latest, weights_only=True, map_location="cpu") if latest.exists() else {}
    if state and state["recipe"] != recipe:
        raise ValueError(f"Resume settings differ from {latest}")
    # Smoke runs exercise the actual architectures without requiring remote weights.
    model = build_tv(name, pretrained=not smoke and not state, smoke=smoke).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg["lr"], momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )
    amp = torch.device(device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    adapter = Detector(name, model, device, smoke)
    history = state.get("history", [])
    elapsed = state.get("seconds", 0.0)
    peak = state.get("peak_train_mb", 0.0)
    best_epoch, best_ap = state.get("best_epoch", 0), state.get("best_ap", -1.0)
    if state:
        model.load_state_dict(state["model_state_dict"])
        for param_name, param in model.named_parameters():
            if param_name in state.get("frozen_parameters", ()):
                param.requires_grad_(False)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
    del state
    frozen_parameters = [key for key, param in model.named_parameters() if not param.requires_grad]
    started = perf_counter()
    for index in range(len(history), limit):
        if variant == "baseline" and index - best_epoch >= cfg["patience"]:
            break
        torch.manual_seed(DATA["training_seed"] + index)
        loader = DataLoader(
            train_data, batch_size=batch, shuffle=True, collate_fn=collate_detections, num_workers=0
        )
        model.train()
        loss_sum = 0.0
        if amp:
            torch.cuda.reset_peak_memory_stats()
        for step, records in enumerate(loader):
            factor = warmup_cosine_factor(
                index * len(loader) + step,
                min(WARMUP_EPOCHS, epochs) * len(loader),
                epochs * len(loader),
            )
            for group in optimizer.param_groups:
                group["lr"] = cfg["lr"] * factor
            images, targets = [], []
            for pixels, target in zip(*records):
                im, t = augment(pixels, target, variant)
                images.append(im.to(device))
                targets.append({k: t[k].to(device) for k in ("labels", "boxes")})
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=torch.device(device).type, enabled=amp):
                loss = sum(model(images, targets).values())
            if not math.isfinite(loss.item()):
                raise ValueError(f"Nonfinite training loss at epoch {index + 1}, batch {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item()
        if amp:
            peak = max(peak, torch.cuda.max_memory_allocated() / 1e6)
        ap = average_precision(val.coco, collect_detections(adapter, val, batch_size=1))["map_50_95"]
        history.append(
            dict(
                epoch=index + 1,
                loss=loss_sum / len(loader),
                val_map_50_95=ap,
                lr=optimizer.param_groups[0]["lr"],
            )
        )
        if ap > best_ap:
            best_ap, best_epoch = ap, index + 1
            write_checkpoint(
                best, dict(model_state_dict=model.state_dict(), recipe=recipe, epoch=best_epoch)
            )
        write_checkpoint(
            latest,
            dict(
                recipe=recipe,
                history=history,
                model_state_dict=model.state_dict(),
                optimizer=optimizer.state_dict(),
                frozen_parameters=frozen_parameters,
                scaler=scaler.state_dict(),
                best_ap=best_ap,
                best_epoch=best_epoch,
                peak_train_mb=peak,
                seconds=elapsed + perf_counter() - started,
            ),
        )
        print(f"{tag} epoch {index + 1}: validation mAP {ap:.2f}", flush=True)
    training_curves(out, tag, history)
    write_json(
        out / "metrics" / f"{tag}_training.json",
        dict(
            recipe=recipe,
            history=history,
            best_epoch=best_epoch,
            peak_train_mb=peak if amp else None,
            seconds=elapsed + perf_counter() - started,
        ),
    )
    if amp:
        del model, adapter, optimizer
        torch.cuda.empty_cache()


def _save_legacy_checkpoint(path, model, run, epoch, validation_map):
    write_checkpoint(
        path,
        {
            "model_state_dict": model.state_dict(),
            "run": run,
            "epoch": epoch,
            "validation_map_50_95": validation_map,
        },
    )


def train_ssd(
    training,
    validation,
    checkpoint,
    *,
    device,
    epochs=100,
    seed=42,
    learning_rate=0.003,
    batch_size=4,
    effective_batch_size=16,
    workers=0,
    pretrained=True,
    use_amp=True,
):
    """Run the historical SSD recipe with gradient accumulation and its original checkpoint format."""
    if min(epochs, batch_size, effective_batch_size) < 1 or workers < 0:
        raise ValueError("Epochs and batch sizes must be positive and workers must be nonnegative")
    if effective_batch_size % batch_size:
        raise ValueError("The physical batch size must divide the effective batch size")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("The learning rate must be finite and positive")
    if not len(training) or not len(validation) or training.split_hash != validation.split_hash:
        raise ValueError("Training and validation must be nonempty and share a frozen manifest")
    if {image["id"] for image in training.coco["images"]} & {
        image["id"] for image in validation.coco["images"]
    }:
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
        "model": LEGACY_SSD_MODEL_NAME,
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
            "optimizer": "SGD",
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
            "warmup_epochs": min(WARMUP_EPOCHS, epochs),
            "schedule": "linear warmup then cosine decay",
        },
        "amp": amp,
        "hardware": hardware_info(device, torch.get_num_threads()),
    }
    loader = DataLoader(
        training,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate_detections,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=workers > 0,
    )
    model = build_ssd_vgg16(pretrained=pretrained).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )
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
                optimizer.param_groups[0]["lr"] = learning_rate * warmup_cosine_factor(
                    step, warmup_steps, epochs * steps_per_epoch
                )
                optimizer.zero_grad(set_to_none=True)

            samples = [
                flipped_sample(image, target) for image, target in zip(images, targets, strict=True)
            ]
            inputs = [image.to(device) for image, _ in samples]
            annotations = [
                {key: value.to(device) for key, value in target.items()} for _, target in samples
            ]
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
        print(
            f"Epoch {epoch}/{epochs}  loss {loss_value:.4f}  validation mAP@0.5:0.95 {ap:.2f}",
            flush=True,
        )
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            _save_legacy_checkpoint(checkpoint, model, run, epoch, ap)

    return {
        **run,
        "checkpoint": str(checkpoint),
        "best_epoch": best_epoch,
        "best_validation_map_50_95": best_ap,
        "training_seconds": perf_counter() - started,
        "history": history,
    }


if __name__ == "__main__":
    p = parser(__doc__, ("ssd300", "retinanet", "fasterrcnn"))
    p.add_argument("--device", default=auto_device())
    args = p.parse_args()
    train(args.model, args.variant, args.smoke_test, args.device)
