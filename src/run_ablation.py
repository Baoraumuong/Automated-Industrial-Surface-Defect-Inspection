"""Reuse the baseline and train exactly two augmentation variants."""

import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from src.artifacts import write_csv, write_json
from src.config import CLASSES, MODELS, VARIANTS, outputs, parser
from src.detectors import auto_device
from src.evaluate import evaluate
from src.export_predictions import export
from src.selection import select_model


def run(top: str | None, smoke: bool, device: str) -> None:
    name = top or select_model(smoke)
    out = outputs(smoke)
    if not (out / "checkpoints" / f"{name}.pt").is_file():
        raise FileNotFoundError(f"Train the {name} baseline before ablation.")
    results = []
    for variant in VARIANTS:
        if variant != "baseline":
            trainer = "train_yolo.py" if name.startswith("yolo") else "train_torchvision.py"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name(trainer)),
                    "--model",
                    name,
                    "--variant",
                    variant,
                    "--device",
                    device,
                    *(["--smoke-test"] if smoke else []),
                ],
                check=True,
            )
        export(name, variant, smoke, device)
        result = evaluate(name, variant, smoke)["test"]
        row = dict(
            model=name,
            condition=variant,
            **{
                k: result[k]
                for k in (
                    "map_50",
                    "map_50_95",
                    "macro_precision",
                    "macro_recall",
                    "micro_precision",
                    "micro_recall",
                )
            },
        )
        for cls in CLASSES:
            for key in ("ap_50", "ap_50_95"):
                column = f"{cls}_{key}"
                value = result["ap_by_class"][cls][key]
                row[column] = value
                row[column + "_delta"] = value - (results[0][column] if results else value)
        results.append(row)
    write_json(out / "metrics" / "ablation.json", results)
    write_csv(out / "metrics" / "ablation.csv", results)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--top-model", choices=MODELS)
    p.add_argument("--device", default=auto_device())
    args = p.parse_args()
    run(args.top_model, args.smoke_test, args.device)
