"""Generate training plots from Torchvision and YOLO histories."""

from pathlib import Path


def training_curves(out: Path, tag: str, history: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(row["epoch"]) for row in history]
    if "loss" in history[0]:
        losses = [row["loss"] for row in history]
        scores = [row["val_map_50_95"] for row in history]
    else:
        losses = [sum(float(v) for k, v in row.items() if k.startswith("train/")) for row in history]
        scores = [100 * float(row["metrics/mAP50-95(B)"]) for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, values, label in zip(
        axes, (losses, scores), ("Training loss", "Validation mAP@0.50–0.95 (%)")
    ):
        ax.plot(epochs, values, marker="." if len(epochs) == 1 else None)
        ax.set(xlabel="Epoch", ylabel=label)
    fig.tight_layout()
    folder = out / "figures"
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(folder / f"{tag}_training.png", dpi=150)
    plt.close(fig)
