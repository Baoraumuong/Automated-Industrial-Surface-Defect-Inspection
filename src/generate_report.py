"""Render the completed comparison, augmentation results and annotated error cases."""

import os
from collections import defaultdict

import numpy as np

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from evaluation.metrics import operating_point_metrics
from src.artifacts import read_json, write_bytes, write_csv
from src.config import CLASSES, MODELS, outputs, parser
from src.samples import Samples
from src.selection import frontier


def qualitative(plt, folder, metrics, model, smoke):
    from matplotlib.patches import Rectangle

    ds = Samples("test", smoke)
    report = read_json(metrics / f"{model}_evaluation.json")
    weakest = min(CLASSES, key=lambda c: report["test"]["ap_by_class"][c]["ap_50_95"])
    preds = defaultdict(list)
    for p in read_json(metrics.parent / "predictions" / f"{model}_test_preds.json"):
        if p["score"] >= report["threshold"]:
            preds[p["image_id"]].append(p)
    cases = []
    for idx, im in enumerate(ds.images):
        gt = ds.boxes[im["id"]]
        predicted = preds[im["id"]]
        score = operating_point_metrics(
            {"images": [im], "annotations": gt, "categories": ds.coco["categories"]},
            predicted,
            score_threshold=report["threshold"],
        )
        weak = any(CLASSES[a["category_id"] - 1] == weakest for a in gt)
        cases.append(
            (
                idx,
                score["f1"],
                weak,
                score["true_positives"],
                score["false_positives"],
                score["false_negatives"],
            )
        )
    ordered = sorted(cases, key=lambda c: (c[1], c[2]), reverse=True)[:2]
    ordered += [c for c in sorted(cases, key=lambda c: (not c[2], c[1])) if c not in ordered][:2]
    fig, axes = plt.subplots(len(ordered), 2, figsize=(9, 3.4 * len(ordered)), squeeze=False)
    for axes_row, (idx, _, _, tp, fp, fn) in zip(axes, ordered):
        im = ds.images[idx]
        image_id = im["id"]
        for ax, boxes, title in zip(
            axes_row,
            (ds.boxes[image_id], preds[image_id]),
            (f"Image {image_id} · ground truth", f"{model} · TP {tp}   FP {fp}   FN {fn}"),
        ):
            ax.imshow(ds.pixels(idx), cmap="gray", vmin=0, vmax=255)
            for box in boxes:
                x, y, w, h = box["bbox"]
                c = box["category_id"] - 1
                color = plt.get_cmap("tab10")(c)
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, lw=1.3))
                label = CLASSES[c] + (f" {box['score']:.2f}" if "score" in box else "")
                ax.text(
                    x,
                    y,
                    label,
                    fontsize=7,
                    color="white",
                    bbox={"facecolor": color, "pad": 1, "alpha": 0.85},
                )
            ax.set_title(title)
            ax.axis("off")
    save(fig, folder / "failure_cases.png", plt)


def save(fig, path, plt):
    if path.parent.parent == outputs(True):
        fig.suptitle("Smoke verification · one training epoch", fontsize=10, color="0.4")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate(smoke: bool) -> None:
    out = outputs(smoke)
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tabulate import tabulate

    folder, metrics = out / "figures", out / "metrics"
    folder.mkdir(exist_ok=True, parents=True)
    rows, breakdown = [], []
    for model in MODELS:
        report = read_json(metrics / f"{model}_evaluation.json")
        score = report["test"]
        efficiency = read_json(metrics / f"{model}_efficiency.json")
        rows.append(
            dict(
                model=model,
                **{
                    k: score[k]
                    for k in ("map_50_95", "map_50", "macro_precision", "macro_recall", "macro_f1")
                },
                threshold=report["threshold"],
                **{
                    k: efficiency[k]
                    for k in (
                        "cpu_fps",
                        "cpu_p50_ms",
                        "cpu_p95_ms",
                        "cuda_fps",
                        "cuda_p50_ms",
                        "cuda_p95_ms",
                        "params_m",
                        "checkpoint_mb",
                        "peak_vram_mb",
                    )
                },
            )
        )
        breakdown.append(score["ap_by_class"])
    write_csv(metrics / "summary_table.csv", rows)
    heading = "Smoke verification (one epoch, six test images)" if smoke else "NEU-DET test results"
    write_bytes(
        metrics / "summary_table.md",
        (
            f"# {heading}\n\n"
            + tabulate(rows, headers="keys", tablefmt="github", floatfmt=".2f", missingval="—")
            + "\n"
        ).encode(),
    )
    for device, label in (("cuda", "GPU"), ("cpu", "CPU")):
        key = device + "_fps"
        points = [r for r in rows if r[key] is not None]
        fig, ax = plt.subplots(figsize=(8, 5))
        if points:
            line = frontier(points, key, "map_50_95")
            ax.plot(
                [r[key] for r in line],
                [r["map_50_95"] for r in line],
                color="0.6",
                ls="--",
                label="Pareto frontier",
            )
            for r in points:
                ax.scatter(r[key], r["map_50_95"], s=2 * r["checkpoint_mb"], alpha=0.75)
                ax.annotate(
                    r["model"], (r[key], r["map_50_95"]), xytext=(5, 5), textcoords="offset points"
                )
            ax.legend()
        else:
            ax.text(0.5, 0.5, "GPU measurements unavailable", ha="center", transform=ax.transAxes)
        ax.set(xlabel=f"{label} throughput (images/s)", ylabel="Test mAP@0.50–0.95 (%)")
        ax.margins(0.18)
        save(fig, folder / f"pareto_{label.lower()}.png", plt)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5))
    for ax, key, title in zip(axes, ("ap_50", "ap_50_95"), ("AP@0.50", "AP@0.50–0.95")):
        matrix = np.array([[d[c][key] for c in CLASSES] for d in breakdown])
        ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > 60 else "black")
        ax.set(
            yticks=range(len(MODELS)),
            yticklabels=list(MODELS),
            xticks=range(6),
            xticklabels=CLASSES,
            title=f"{title} (%)",
        )
    save(fig, folder / "per_class_ap.png", plt)
    ablation = read_json(metrics / "ablation.json")
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(7)
    for i, r in enumerate(ablation):
        ax.bar(
            x + (i - 1) * 0.26,
            [r["map_50_95"]] + [r[c + "_ap_50_95"] for c in CLASSES],
            width=0.26,
            label=r["condition"],
        )
    ax.set(
        xticks=x,
        xticklabels=["Overall", *CLASSES],
        ylabel="Test AP@0.50–0.95 (%)",
        title=ablation[0]["model"],
    )
    ax.legend()
    save(fig, folder / "ablation_comparison.png", plt)
    qualitative(plt, folder, metrics, ablation[0]["model"], smoke)


if __name__ == "__main__":
    generate(parser(__doc__).parse_args().smoke_test)
