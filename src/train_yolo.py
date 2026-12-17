"""Train YOLOv8s or YOLOv8m with native optimizers, validation and resumable weights."""

from __future__ import annotations

import csv
import os
from io import StringIO
from time import perf_counter

import torch

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from src.artifacts import read_json, write_bytes, write_json
from src.config import DATA, MODELS, outputs, parser, processed, run_name
from src.detectors import auto_device, setup
from src.samples import split_hash
from src.training_curves import training_curves


def _rotate_batch_90(batch: dict) -> dict:
    """Apply random exact 90/180/270-degree rotation to a YOLO batch and its normalized xywh boxes."""
    im = batch["img"]
    batch_idx = batch["batch_idx"]
    bboxes = batch["bboxes"]
    for i in range(len(im)):
        k = int(torch.randint(0, 4, (1,)).item())
        if k == 0:
            continue
        im[i] = torch.rot90(im[i], k, dims=(1, 2))
        mask = batch_idx == i
        if not mask.any():
            continue
        x, y, w, h = bboxes[mask].unbind(dim=-1)
        if k == 1:  # 90° CCW
            bboxes[mask] = torch.stack((y, 1.0 - x, h, w), dim=-1)
        elif k == 2:  # 180°
            bboxes[mask] = torch.stack((1.0 - x, 1.0 - y, w, h), dim=-1)
        elif k == 3:  # 270° CCW (90° CW)
            bboxes[mask] = torch.stack((1.0 - y, x, h, w), dim=-1)
    return batch


def train(name: str, variant: str, smoke: bool, device: str) -> None:
    setup()
    if smoke:
        os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics.data.augment import Albumentations
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import strip_optimizer

    from ultralytics import YOLO

    class SteelTrainer(DetectionTrainer):
        def final_eval(self):
            # Preserve the resumable native checkpoint. The common export/evaluator scores best.pt.
            pass

        def save_model(self):
            # Publish complete epoch files even when the notebook disconnects mid-write.
            last, best = self.last, self.best
            try:
                self.last, self.best = last.with_suffix(".partial"), best.with_suffix(".partial")
                self.best.unlink(missing_ok=True)
                super().save_model()
                if self.best.exists():
                    self.best.replace(best)
                self.last.replace(last)
            finally:
                self.last, self.best = last, best

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            if variant != "baseline" and mode == "train":
                ds.transforms.transforms = [
                    t for t in ds.transforms.transforms if not isinstance(t, Albumentations)
                ]
            return ds

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            if variant == "domain":
                batch = _rotate_batch_90(batch)
                im = batch["img"]
                factors = torch.rand(2, len(im), 1, 1, 1, device=im.device) * 0.2 + 0.9
                mean = im.mean((2, 3), keepdim=True)
                batch["img"] = (((im - mean) * factors[0] + mean) * factors[1]).clamp_(0, 1)
            return batch

    cfg, out = MODELS[name], outputs(smoke)
    tag = run_name(name, variant)
    folder = out / "native" / tag
    report_path = out / "metrics" / f"{tag}_training.json"
    published = out / "checkpoints" / f"{tag}.pt"
    recipe = dict(
        model=name,
        variant=variant,
        seed=DATA["training_seed"],
        split=split_hash(smoke),
        cfg=cfg,
        smoke=smoke,
    )
    recipe_path = folder / "recipe.json"
    if recipe_path.exists() and read_json(recipe_path) != recipe:
        raise ValueError(f"Resume settings differ in {folder}")
    write_json(recipe_path, recipe)
    if report_path.exists() and published.exists():
        training_curves(out, tag, read_json(report_path)["history"])
        return
    epochs = 1 if smoke else cfg["epochs"]
    limit = (
        epochs
        if variant == "baseline"
        else len(read_json(out / "metrics" / f"{name}_training.json")["history"])
    )
    last = folder / "weights" / "last.pt"
    best = folder / "weights" / "best.pt"
    progress = folder / "progress.json"
    prior = read_json(progress) if progress.exists() else {}
    elapsed, peak = prior.get("seconds", 0.0), prior.get("peak_train_mb", 0.0)
    gpu = device != "cpu"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    saved_epoch = 0
    done = False
    if last.exists():
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        saved_epoch = checkpoint["epoch"] + 1
        done = (
            saved_epoch == 0
            or saved_epoch >= limit
            or (prior.get("epoch") == saved_epoch and prior.get("finished"))
        )
        # The session may have stopped after appending CSV metrics but before saving the epoch.
        columns = checkpoint["train_results"]
        buffer = StringIO()
        writer = csv.writer(buffer)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
        write_bytes(folder / "results.csv", buffer.getvalue().encode())
        del checkpoint
    if not done:
        model = YOLO(str(last) if last.exists() else name + (".yaml" if smoke else ".pt"))

        def record(trainer):
            nonlocal peak
            if gpu:
                peak = max(peak, torch.cuda.max_memory_allocated() / 1e6)
            if trainer.epoch + 1 >= limit:
                trainer.stop = True
            write_json(
                progress,
                dict(
                    seconds=elapsed + perf_counter() - started,
                    peak_train_mb=peak,
                    epoch=trainer.epoch + 1,
                    finished=bool(trainer.stop),
                    best_epoch=trainer.stopper.best_epoch,
                    best_fitness=float(trainer.stopper.best_fitness),
                ),
            )

        def restore_patience(trainer):
            if saved_epoch and prior.get("epoch") == saved_epoch:
                trainer.stopper.best_epoch = prior["best_epoch"]
                trainer.stopper.best_fitness = prior["best_fitness"]

        model.add_callback("on_train_start", restore_patience)
        model.add_callback("on_model_save", record)
        kwargs = {
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.2 if variant == "baseline" else 0.0,
            "cos_lr": True,
        }
        if variant != "baseline":
            kwargs.update(
                mosaic=0.0,
                mixup=0.0,
                cutmix=0.0,
                copy_paste=0.0,
                degrees=0.0,
                translate=0.0,
                scale=0.0,
                shear=0.0,
                perspective=0.0,
                fliplr=0.5,
                flipud=0.5,
            )
        model.train(
            trainer=SteelTrainer,
            data=str(processed(smoke) / "yolo" / "data.yaml"),
            device=device,
            epochs=epochs,
            batch=2 if smoke else cfg["batch"],
            imgsz=320 if smoke else cfg["imgsz"],
            patience=cfg["patience"] if variant == "baseline" else 0,
            seed=DATA["training_seed"],
            deterministic=True,
            cache="ram",
            workers=0,
            amp=gpu,
            close_mosaic=0 if smoke or variant != "baseline" else 15,
            project=str(folder.parent),
            name=tag,
            exist_ok=True,
            plots=False,
            resume=last.exists(),
            **kwargs,
        )
        del model
    if not best.is_file():
        raise FileNotFoundError(best)
    published.parent.mkdir(exist_ok=True, parents=True)
    temp = published.with_suffix(".partial")
    if not strip_optimizer(best, str(temp)):
        raise ValueError(f"Could not finalize {best}")
    temp.replace(published)
    with (folder / "results.csv").open() as f:
        history = list(csv.DictReader(f))
    training_curves(out, tag, history)
    write_json(
        report_path,
        dict(
            recipe=recipe,
            history=history,
            peak_train_mb=peak if gpu else None,
            seconds=elapsed + perf_counter() - started,
        ),
    )
    if gpu:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = parser(__doc__, ("yolov8s", "yolov8m"))
    p.add_argument("--device", default=auto_device())
    args = p.parse_args()
    train(args.model, args.variant, args.smoke_test, args.device)
