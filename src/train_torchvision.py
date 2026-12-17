"""Train and resume COCO-initialized Torchvision detectors on NEU-DET."""

from __future__ import annotations

import math
from time import perf_counter

import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from evaluation.metrics import average_precision
from evaluation.runner import collect_detections
from src.artifacts import read_json, write_json
from src.config import DATA, MODELS, outputs, parser, run_name
from src.detectors import Detector, auto_device, build_tv, setup
from src.samples import Samples, grayscale_to_rgb_tensor, split_hash
from src.training import (
    collate_detections,
    flipped_sample,
    warmup_cosine_factor,
    write_checkpoint,
)
from src.training_curves import training_curves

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
    recipe = {
        "model": name,
        "variant": variant,
        "cfg": cfg,
        "split": split_hash(smoke),
        "seed": DATA["training_seed"],
        "smoke": smoke,
        "epochs": epochs,
        "batch": batch,
    }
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
            {
                "epoch": index + 1,
                "loss": loss_sum / len(loader),
                "val_map_50_95": ap,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if ap > best_ap:
            best_ap, best_epoch = ap, index + 1
            write_checkpoint(
                best, {"model_state_dict": model.state_dict(), "recipe": recipe, "epoch": best_epoch}
            )
        write_checkpoint(
            latest,
            {
                "recipe": recipe,
                "history": history,
                "model_state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "frozen_parameters": frozen_parameters,
                "scaler": scaler.state_dict(),
                "best_ap": best_ap,
                "best_epoch": best_epoch,
                "peak_train_mb": peak,
                "seconds": elapsed + perf_counter() - started,
            },
        )
        print(f"{tag} epoch {index + 1}: validation mAP {ap:.2f}", flush=True)
    training_curves(out, tag, history)
    write_json(
        out / "metrics" / f"{tag}_training.json",
        {
            "recipe": recipe,
            "history": history,
            "best_epoch": best_epoch,
            "peak_train_mb": peak if amp else None,
            "seconds": elapsed + perf_counter() - started,
        },
    )
    if amp:
        del model, adapter, optimizer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = parser(__doc__, ("ssd300", "retinanet", "fasterrcnn"))
    p.add_argument("--device", default=auto_device())
    args = p.parse_args()
    train(args.model, args.variant, args.smoke_test, args.device)
