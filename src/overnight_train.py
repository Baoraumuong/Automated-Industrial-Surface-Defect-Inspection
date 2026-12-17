"""Single-GPU native training with verified, recoverable checkpoints."""

import csv
from io import StringIO
from pathlib import Path
from time import perf_counter

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.torch_utils import strip_optimizer

from src.artifacts import read_json, sha256_path, write_bytes, write_csv, write_json
from src.overnight_loss import EfficientBboxLoss, EfficientDetectionModel


def check_branch(model, regression):
    expected = {"ciou": DetectionModel, "eiou": EfficientDetectionModel}[regression]
    if type(model) is not expected:
        raise ValueError(f"Expected {regression} checkpoint, got {type(model).__name__}")


def checkpoint_state(folder, spec):
    manifest = folder / "spec.json"
    progress = folder / "progress.json"
    if not manifest.exists():
        if progress.exists():
            raise ValueError(f"Missing run configuration in {folder}")
        return {}
    if read_json(manifest) != spec:
        raise ValueError(
            f"Incompatible resume settings in {folder}. Restore the bundle or use a fresh run ID."
        )
    if not progress.exists():
        return {}
    state = read_json(progress)
    for role in ("last", "best"):
        path = folder / state[role]
        if not path.is_file() or sha256_path(path) != state[f"{role}_sha256"]:
            raise ValueError(f"Damaged {role} checkpoint in {folder}. Check Drive synchronization.")
    return state


class OvernightTrainer(DetectionTrainer):
    def __init__(self, *, folder, spec, state, overrides, pause=False):
        self.folder = folder
        self.spec = spec
        self.state = state
        self.pause = pause
        self.regression = spec["regression"]
        self.step_times = []
        self.step_started = None
        self.verified = False
        super().__init__(overrides=overrides)
        self.add_callback("on_train_start", self.verify_setup)
        self.add_callback("on_train_batch_start", self.start_batch)
        self.add_callback("on_train_batch_end", self.verify_batch)

    def check_resume(self, overrides):
        super().check_resume(overrides)
        if self.resume:
            # A replacement runtime can have a different local extraction directory.
            for name in ("data", "project", "name"):
                setattr(self.args, name, overrides[name])
            self.args.save_dir = str(Path(overrides["project"]) / overrides["name"])

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.resume:
            check_branch(weights, self.regression)
        if self.regression == "ciou":
            return super().get_model(cfg, weights, verbose)
        model = EfficientDetectionModel(
            cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose
        )
        if weights is not None:
            model.load(weights)
        return model

    def verify_setup(self, trainer):
        if self.start_epoch != self.state.get("epoch", 0):
            raise RuntimeError("Unexpected resume epoch")
        if self.state:
            self.stopper.best_epoch = self.state["stopper_epoch"]
            self.stopper.best_fitness = self.state["best_fitness"]
            write_csv(self.csv, self.state["history"])
        check_branch(self.model, self.regression)
        groups = self.optimizer.param_groups
        observed = [
            (len(group["params"]), group["initial_lr"], group["betas"], group["weight_decay"])
            for group in groups
        ]
        expected = [(n, 0.001, (0.9, 0.999), decay) for n, decay in ((63, 0), (64, 0.0005), (57, 0))]
        if type(self.optimizer) is not torch.optim.AdamW or observed != expected:
            raise RuntimeError(f"Optimizer mismatch {observed}")
        effective = {**self.spec["args"], "warmup_bias_lr": 0.0}
        differences = {
            key: [value, getattr(self.args, key)]
            for key, value in effective.items()
            if getattr(self.args, key) != value
        }
        if (
            differences
            or self.amp != effective["amp"]
            or self.accumulate != round(64 / self.batch_size)
        ):
            raise RuntimeError(
                f"Training settings differ from plan {differences}, AMP={self.amp}, accumulation={self.accumulate}"
            )
        if self.spec["smoke"] and len(self.train_loader) * self.epochs > 5:
            raise RuntimeError("Smoke budget exceeds five minibatches")
        if not self.spec["smoke"] and (
            len(self.train_loader.dataset),
            len(self.test_loader.dataset),
        ) != (
            1259,
            270,
        ):
            raise RuntimeError("Unexpected train or validation loader size")
        resolved = {
            "args": vars(self.args),
            "optimizer": "AdamW",
            "groups": observed,
            "amp": self.amp,
            "accumulate": self.accumulate,
            "start_epoch": self.start_epoch,
            "regression": self.regression,
            "transforms": str(self.train_loader.dataset.transforms),
        }
        write_json(self.folder / f"resolved-{self.start_epoch}.json", resolved)

    def start_batch(self, trainer):
        if self.spec["smoke"]:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.step_started = perf_counter()

    def verify_batch(self, trainer):
        if self.spec["smoke"]:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.step_times.append(perf_counter() - self.step_started)
        if self.verified:
            return
        criterion = self.model.criterion
        branch = type(criterion.bbox_loss)
        expected = EfficientBboxLoss if self.regression == "eiou" else BboxLoss
        record = {
            "epoch": self.epoch + 1,
            "requested": self.regression,
            "criterion": type(criterion).__name__,
            "box": branch.__name__,
            "assignment": type(criterion.assigner).__name__,
            "dfl": type(criterion.bbox_loss.dfl_loss).__name__,
            "components": self.loss_items.detach().tolist(),
        }
        print("First training batch", record, flush=True)
        if (
            branch is not expected
            or not torch.isfinite(self.loss_items).all()
            or self.loss_items[0] <= 0
        ):
            raise RuntimeError(f"Inactive or invalid foreground branch {record}")
        write_json(self.folder / f"first-step-{self.start_epoch}.json", record)
        self.verified = True

    def save_model(self):
        if not self.verified:
            raise RuntimeError("Training did not verify its first step")
        super().save_model()
        # Publish to inactive slots. Only the final atomic pointer commits an epoch.
        state = dict(self.state)
        state["last"] = f"last-{self.epoch % 2}.pt"
        blob = self.last.read_bytes()
        write_bytes(self.folder / state["last"], blob)
        state["last_sha256"] = sha256_path(self.last)
        if self.fitness == self.best_fitness:
            stripped = self.wdir / "published.pt"
            if not strip_optimizer(self.best, str(stripped)):
                raise RuntimeError("Unable to publish best checkpoint")
            state["best"] = "best-1.pt" if state.get("best") == "best-0.pt" else "best-0.pt"
            write_bytes(self.folder / state["best"], stripped.read_bytes())
            state["best_sha256"] = sha256_path(stripped)
            state["best_epoch"] = self.epoch + 1
        state.update(
            epoch=self.epoch + 1,
            finished=bool(self.stop),
            best_fitness=float(self.best_fitness),
            stopper_epoch=int(self.stopper.best_epoch),
            updates=int(self.ema.updates),
            history=list(csv.DictReader(StringIO(self.csv.read_text(encoding="utf-8")))),
        )
        if self.spec["smoke"]:
            state["batch_seconds"] = self.state.get("batch_seconds", []) + self.step_times
        write_json(self.folder / "progress.json", state)
        self.state = state
        if self.pause:
            self.stop = True

    def final_eval(self):
        # The benchmark selects native best fitness, then scores a separate common export.
        pass


def train_condition(
    folder, spec, data, initial, local, device, pause=False, *, trainer_class=OvernightTrainer
):
    state = checkpoint_state(folder, spec)
    if state.get("finished"):
        return state
    if sha256_path(initial) != spec["initial_sha256"]:
        raise ValueError("COCO initialization has changed")
    write_json(folder / "spec.json", spec)
    resume = str(folder / state["last"]) if state else False
    overrides = dict(
        spec["args"],
        data=str(data),
        model=str(initial),
        device=device,
        project=str(local.resolve()),
        name=folder.name,
        resume=resume,
    )
    trainer = trainer_class(folder=folder, spec=spec, state=state, overrides=overrides, pause=pause)
    trainer.train()
    return checkpoint_state(folder, spec)
