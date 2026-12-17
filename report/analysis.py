"""Recompute the NEU-DET report plots and paired test intervals from frozen outputs.

Run python -m report.analysis from the repository root. No model weights needed.
"""

import os
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from evaluation.metrics import (
    CONFIDENCE_GRID,
    _match_detections,
    _operating_point,
    _prepare_inputs,
)
from src.artifacts import read_json as read

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
RUN = Path(os.getenv("NEU_OUTPUTS", ROOT / "runs/outputs"))
OUT = Path(__file__).resolve().parent
MODELS = ["fasterrcnn", "retinanet", "ssd300", "yolov8s", "yolov8m"]
LABELS = ["Faster R-CNN", "RetinaNet", "SSD300", "YOLOv8s", "YOLOv8m"]
COLORS = ["#346792", "#a5521b", "#79558f", "#007766", "#b13450"]
CLASSES = ["Crazing", "Inclusion", "Patches", "Pitted\nsurface", "Rolled-in\nscale", "Scratches"]


def metric(name, suffix):
    return read(RUN / "metrics" / f"{name}_{suffix}.json")


def records(name, split):
    return _prepare_inputs(
        read(DATA / "coco" / f"{split}.json"), read(RUN / "predictions" / f"{name}_{split}_preds.json")
    )


def coco(name):
    return evaluate_coco(*records(name, "test"))


def evaluate_coco(gt, pred):
    with redirect_stdout(StringIO()):
        actual = COCO()
        actual.dataset = gt
        actual.createIndex()
        ev = COCOeval(actual, actual.loadRes(pred), "bbox")
        ev.params.areaRng = ev.params.areaRng[:1]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
        ev.accumulate()
    return ev


def bootstrap_scores(evaluators, split, names):
    # Reuse within-image COCO matches. Each draw gives both models identical
    # group multiplicities. Stable score ordering preserves the original tie order.
    images = [r for r in read(DATA / "splits.json")["images"] if r["split"] == split]
    groups = sorted({r["group_id"] for r in images})
    index = {r["id"]: groups.index(r["group_id"]) for r in images}
    n = len(groups)
    rng = np.random.default_rng(2026)
    weights = np.vstack([np.ones(n, dtype=int), rng.multinomial(n, np.full(n, 1 / n), size=1000)])
    scores = {}
    for name in names:
        ev = evaluators[name]
        totals = np.zeros(len(weights))
        for cat in ev.params.catIds:
            rows = [r for r in ev.evalImgs if r and r["category_id"] == cat]
            assert all(not r["gtIgnore"].any() and not r["dtIgnore"].any() for r in rows)
            ids = np.array([index[r["image_id"]] for r in rows])
            refs = np.array([len(r["gtIds"]) for r in rows])
            denominators = weights[:, ids] @ refs
            assert denominators.min() > 0
            group = np.repeat(ids, [len(r["dtScores"]) for r in rows])
            order = np.argsort(-np.concatenate([r["dtScores"] for r in rows]), kind="stable")
            hits = np.hstack([r["dtMatches"] > 0 for r in rows])[:, order]
            group = group[order]
            # Only a true positive can raise interpolated precision. Keep the
            # ranks of all false positives in the cumulative detection count.
            for k, w in enumerate(weights):
                counts = w[group]
                rank = counts.cumsum()
                for matches in hits:
                    keep = matches & (counts > 0)
                    tp = counts[keep].cumsum()
                    precision = tp / rank[keep]
                    envelope = np.maximum.accumulate(precision[::-1])[::-1]
                    points = np.searchsorted(tp / denominators[k], ev.params.recThrs)
                    totals[k] += np.append(envelope, 0)[points].mean()
        scores[name] = totals * 100 / (len(ev.params.catIds) * len(ev.params.iouThrs))
        expected = (
            metric(name, "evaluation")["test"]["map_50_95"]
            if split == "test"
            else ev.eval["precision"][:, :, :, 0, -1].mean() * 100
        )
        np.testing.assert_allclose(scores[name][0], expected)
    return scores


def paired_bootstrap(evaluators, split="test", pair=("yolov8s", "yolov8m")):
    scores = bootstrap_scores(evaluators, split, pair)
    scores["difference"] = scores[pair[0]] - scores[pair[1]]
    for name, values in scores.items():
        print(name, "observed", values[0], "95% interval", np.percentile(values[1:], [2.5, 97.5]))


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def audit():
    """Show inconsistent VOC annotations and an example of a grouped pair."""
    raw = ROOT / "dataset/raw/NEU-DET"
    if not raw.exists():
        print("Skipping annotation audit figure (requires original dataset/raw/NEU-DET).")
        return
    manifest = read(DATA / "splits.json")
    pair = manifest["audit"]["near_duplicate_screen"]["pairs_grouped"][0]
    paths = [raw / "train/images/patches" / f"patches_{n}.jpg" for n in (101, 105)]
    assert paths[0].read_bytes() == paths[1].read_bytes()
    paths.extend(raw / name for name in pair["images"])
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2), layout="constrained")
    for i, (ax, path) in enumerate(zip(axes, paths)):
        ax.imshow(plt.imread(path), cmap="gray", vmin=0, vmax=255)
        if i < 2:
            xml = ElementTree.parse(raw / "train/annotations" / (path.stem + ".xml"))
            for box in xml.findall(".//bndbox"):
                x, y, x2, y2 = [int(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                ax.add_patch(
                    Rectangle(
                        (x - 1.5, y - 1.5),
                        x2 - x + 1,
                        y2 - y + 1,
                        fill=False,
                        edgecolor="#00efff",
                        linewidth=1.4,
                    )
                )
        ax.set_title(path.stem, fontsize=11)
        ax.axis("off")
    save(fig, "audit")


def history(name):
    rows = metric(name, "training")["history"]
    x = [int(r["epoch"]) for r in rows]
    if "loss" in rows[0]:
        return x, [r["loss"] for r in rows], [r["val_map_50_95"] for r in rows]
    loss = [sum(float(v) for k, v in r.items() if k.startswith("train/")) for r in rows]
    return x, loss, [100 * float(r["metrics/mAP50-95(B)"]) for r in rows]


def training():
    fig, axes = plt.subplots(5, 2, figsize=(7.6, 6.1), layout="constrained")
    axes[0, 0].set_title("Training loss")
    axes[0, 1].set_title("Native validation mAP (%)")
    for i, name in enumerate(MODELS):
        x, loss, score = history(name)
        best = int(np.argmax(score))
        print(name, "best", x[best], score[best], "last", score[-1])
        for ax, y in zip(axes[i], [loss, score]):
            ax.plot(x, y, color=COLORS[i])
            ax.set_xlim(1, x[-1])
            ax.set_xticks(np.linspace(1, x[-1], 5, dtype=int))
        axes[i, 0].set_ylabel(LABELS[i], rotation=0, ha="right", va="center", labelpad=8)
        axes[i, 1].scatter(x[best], score[best], color="black", s=17, clip_on=False, zorder=4)
        axes[i, 1].set_ylim(0, 50)
    fig.supxlabel("Epoch", fontsize=10)
    save(fig, "training")
    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    for name, label, c in zip(
        ["yolov8s", "yolov8s_minimal", "yolov8s_domain"],
        ["Baseline", "Flips", "Flips + intensity"],
        COLORS,
    ):
        x, _, y = history(name)
        ax.plot(x, y, color=c, label=label)
        ax.scatter(x[np.argmax(y)], max(y), color=c)
    ax.set(xlabel="Epoch", ylabel="Native validation mAP (%)")
    ax.legend(loc="lower right")
    save(fig, "augmentation")


def sensitivity():
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.1), layout="constrained")
    x = np.asarray(CONFIDENCE_GRID)
    for name, label, c in zip(MODELS, LABELS, COLORS):
        gt, pred = records(name, "val")
        args = gt["categories"], *_match_detections(gt, pred)

        def point(t, args=args):
            rows = _operating_point(*args, t)["by_class"].values()
            return np.mean([[r["precision"], r["recall"], r["f1"]] for r in rows], axis=0)

        p, r, f = np.array([point(t) for t in x]).T
        t = metric(name, "evaluation")["threshold"]
        assert x[np.argmax(f)] == t
        axes[0].plot(x, f, color=c, label=label)
        axes[0].scatter(t, max(f), s=20, color=c)
        if name == "yolov8s":
            for v, key, color in zip([p, r, f], ["Precision", "Recall", "F1"], COLORS):
                axes[1].plot(x, v, color=color, label=key)
            axes[1].axvline(t, color=".3", linestyle="--")
            axes[1].text(t + 0.025, 9, "0.31")
        gt, pred = records(name, "test")
        args = gt["categories"], *_match_detections(gt, pred)
        row = _operating_point(*args, 0.25)
        print(name, "at .25", point(0.25).round(2), row["false_positives"], row["false_negatives"])
        row = _operating_point(*args, t)
        print("recalls", [round(v["recall"], 2) for v in row["by_class"].values()])
    axes[0].set_title("Validation macro F1 (%)")
    axes[1].set_title("YOLOv8s validation scores (%)")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 100), xlabel="Confidence threshold")
        ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "thresholds")


def compare(evaluators):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    pr, panels = plt.subplots(1, 2, figsize=(8, 2.7), layout="constrained")
    matrix = []
    for name, label, color in zip(MODELS, LABELS, COLORS):
        ev = evaluators[name]
        values = 100 * ev.eval["precision"][:, :, :, 0, -1]
        matrix.append(values.mean(axis=(0, 1)))
        np.testing.assert_allclose(values.mean(), metric(name, "evaluation")["test"]["map_50_95"])
        ax.plot(ev.params.iouThrs, values.mean(axis=(1, 2)), ".-", color=color, label=label)
        for k, panel in zip([0, 4], panels):
            panel.plot(ev.params.recThrs, values[0, :, k], color=color, label=label)
            panel.set(xlabel="Recall", xlim=(0, 1), ylim=(0, 102), title=CLASSES[k].replace("\n", " "))
    ax.set(xlabel="Matching IoU", ylabel="Test AP (%)", xticks=ev.params.iouThrs)
    ax.legend(fontsize=8)
    save(fig, "overlap")
    panels[0].set_ylabel("Precision (%)")
    panels[1].legend(fontsize=7, loc="lower left")
    save(pr, "precision-recall")
    fig, ax = plt.subplots(figsize=(7, 1.85))
    ax.axis("off")
    tab = ax.table(
        cellText=[[f"{v:.2f}" for v in row] for row in matrix],
        rowLabels=LABELS,
        colLabels=CLASSES,
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    for (i, j), cell in tab.get_celld().items():
        cell.set_linewidth(0)
        if i == 0:
            cell.set_facecolor("#edf1f4")
            cell.set_height(cell.get_height() * 1.6)
        elif j >= 0 and i == np.argmax(matrix, axis=0)[j] + 1:
            cell.get_text().set_weight("bold")
    save(fig, "class-ap")
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.5), sharey=True, layout="constrained")
    for ax, device in zip(axes, ["cpu", "cuda"]):
        for name, label, c in zip(MODELS, LABELS, COLORS):
            x = metric(name, "efficiency")[device + "_fps"]
            y = metric(name, "evaluation")["test"]["map_50_95"]
            ax.scatter(x, y, color=c)
            right = name == "yolov8s"
            ax.annotate(
                label,
                (x, y),
                xytext=(-5 if right else 5, -3),
                textcoords="offset points",
                ha="right" if right else "left",
                fontsize=8,
            )
        ax.set(xlabel=("GPU" if device == "cuda" else "CPU") + " frames/s", ylim=(30, 44))
    axes[0].set_ylabel("Test mAP (%)")
    save(fig, "speed")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "pdf.fonttype": 42,
        }
    )
    audit()
    training()
    sensitivity()
    results = {m: coco(m) for m in MODELS}
    compare(results)
    paired_bootstrap(results)
