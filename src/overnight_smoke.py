"""Bounded two-epoch, four-minibatch verification. Run twice to exercise recovery."""

import argparse
from pathlib import Path

from src.artifacts import write_json
from src.overnight import configure
from src.overnight_protocol import (
    BRANCHES,
    export_validation,
    prepare_view,
    specification,
)


def exercise(folder, initial, device):
    configure(folder)
    from ultralytics.nn.tasks import load_checkpoint

    from src.overnight_train import check_branch, train_condition

    for label in BRANCHES:
        spec = specification(label, smoke=True, gpu=device != "cpu")
        view = prepare_view(folder, spec)
        condition = folder / label
        state = train_condition(condition, spec, view, initial, folder / "native", device, pause=True)
        if state["epoch"] > 2 or state["updates"] < 1 or len(state["batch_seconds"]) > 5:
            raise RuntimeError(f"Invalid smoke state for {label}")
        if state["finished"]:
            model, _ = load_checkpoint(condition / state["best"])
            check_branch(model, spec["regression"])
            if state["epoch"] != 2 or len(state["history"]) != 2 or len(state["batch_seconds"]) != 4:
                raise RuntimeError("Incomplete smoke resume")
            records = export_validation(
                condition / state["best"], condition / "val.json", device, smoke=True
            )
            write_json(
                condition / "smoke.json",
                {
                    "epoch": state["epoch"],
                    "updates": state["updates"],
                    "batches": len(state["batch_seconds"]),
                    "validation_images": 4,
                    "detections": len(records),
                    "timings": state["batch_seconds"],
                    "reloaded_model": type(model).__name__,
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    exercise(args.folder.resolve(), args.initial.resolve(), args.device)
