"""Reproduce the four YOLOv8s validation comparisons from frozen exports."""

import csv

from matplotlib.patches import FancyBboxPatch, Rectangle

from evaluation.metrics import (
    _iou,
    _match_detections,
    _operating_point,
    _prepare_inputs,
    select_score_threshold,
)
from evaluation.validation_diagnostics import traced_matches
from report.analysis import (
    DATA,
    OUT,
    ROOT,
    bootstrap_scores,
    evaluate_coco,
    np,
    plt,
    read,
    save,
)
from src.artifacts import sha256_path
from src.overnight_compare import associations, closest_threshold

LOSS = ROOT / "runs/seed42-ciou-eiou-01"
P2 = ROOT / "runs/seed42-p2-01/p2"
HYBRID = ROOT / "runs/hybrid"
PATHS = {"Baseline": LOSS / "B0", "EIoU": LOSS / "E1", "P2": P2, "Hybrid": HYBRID}
COLORS = ["#475569", "#007469", "#aa5114", "#5440ac"]


def verify(path, expected):
    if sha256_path(path) != expected:
        raise ValueError(f"Digest mismatch for {path}")


def summary(name, gt, detections, ev, history, best):
    x = ev.eval["precision"][:, :, :, 0, -1]
    assert x.min() >= 0
    aps = 100 * x.mean(axis=(1, 2))
    curve = [100 * float(r["metrics/mAP50-95(B)"]) for r in history]
    assert len(curve) == 80 and curve.index(max(curve)) + 1 == best
    row = {
        "mAP50:95 (%)": aps.mean(),
        "AP50 (%)": aps[0],
        "AP75 (%)": aps[5],
        "Native peak": max(curve),
        "Best epoch": best,
        "History seconds": float(history[-1]["time"]),
    }
    for i, cat in enumerate(gt["categories"]):
        ap = 100 * x[:, :, i].mean(axis=1)
        for metric, value in zip(("50_95", "50", "75"), (ap.mean(), ap[0], ap[5]), strict=True):
            row[f"{cat['name']} ap_{metric} (%)"] = value
    counts, events = _match_detections(gt, detections)
    excluded = sorted((s for s, _, k in events if k != "true_positives"), reverse=True)[211]
    budget = min(s for s, _, _ in events if s > excluded)
    equal_tp = 0.31 if name == "Baseline" else closest_threshold(events, 442)
    for rule, score in (("Fixed", 0.31), ("Recall comparison", equal_tp), ("FP budget", budget)):
        point = _operating_point(gt["categories"], counts, events, score)
        row[f"{rule} confidence"] = score
        for short, field in (
            ("TP", "true_positives"),
            ("FP", "false_positives"),
            ("FN", "false_negatives"),
            ("recall (%)", "recall"),
        ):
            row[f"{rule} {short}"] = point[field]
        for kind, number in point["false_positive_breakdown"].items():
            row[f"{rule} {kind}"] = number
        for label, values in point["by_class"].items():
            row[f"{rule} {label} TP"] = values["true_positives"]
            row[f"{rule} {label} recall (%)"] = values["recall"]
    selected = select_score_threshold(gt, detections)
    row["Best macro F1 threshold"] = selected["score_threshold"]
    row["Best macro F1 (%)"] = np.mean([v["f1"] for v in selected["by_class"].values()])
    fixed = set(traced_matches(gt, detections, 0.31)[1])
    assert len(fixed) == row["Fixed TP"]
    return row, aps, fixed, associations(gt, detections, equal_tp)


def figure(aps, deltas):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.7, 3.1), layout="constrained")
    left.axhline(0, color=COLORS[0], lw=0.8)
    for name, color, marker in zip(("EIoU", "P2", "Hybrid"), COLORS[1:], "os^", strict=True):
        left.plot(
            range(10), aps[name] - aps["Baseline"], marker=marker, ms=4, lw=1.5, color=color, label=name
        )
    left.set_xticks(range(10), [f".{v}" for v in range(50, 100, 5)])
    left.set(xlabel="Matching IoU", ylabel="AP change from baseline (points)", ylim=(-2, 5.4))
    left.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", columnspacing=1)
    left.grid(axis="y", alpha=0.2)
    right.axvline(0, color=COLORS[0], lw=0.8)
    for i, (a, b, est, lo, hi) in enumerate(deltas):
        color = COLORS[list(PATHS).index(a)]
        right.plot([lo, hi], [i, i], color=color, linewidth=2)
        right.scatter(est, i, s=28, color=color)
        right.text(3.15, i, f"{est:+.2f}", va="center", fontsize=9, color=color)
    right.set_yticks(range(len(deltas)), [f"{a} − {b}" for a, b, *_ in deltas])
    right.set(xlim=(-2.2, 4.5), ylim=(len(deltas) - 0.45, -0.55), xlabel="mAP difference (points)")
    right.set_xticks(range(-2, 4))
    right.grid(axis="x", alpha=0.15)
    for ax in (left, right):
        ax.set_axisbelow(True)
    save(fig, "variant-ap")


def architecture():
    fig, ax = plt.subplots(figsize=(8.6, 2.65))
    ax.set(xlim=(0, 11.3), ylim=(0, 4.3))
    ax.axis("off")

    def box(x, y, width, text, new=False):
        color = "#00665c" if new else "#264766"
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 0.35),
                width,
                0.70,
                boxstyle="round,pad=0.02,rounding_size=.1",
                facecolor="#daf4eb" if new else "#edf2f8",
                edgecolor=color,
                lw=1,
            )
        )
        ax.text(x + width / 2, y, text, ha="center", va="center", color=color, fontsize=9)

    def arrow(x, y, end, height, new=False):
        ax.annotate(
            "",
            xy=(end, height),
            xytext=(x, y),
            arrowprops={"arrowstyle": "-|>", "lw": 1.15, "color": "#007469" if new else "#475569"},
        )

    box(0.1, 3.72, 2.9, "Backbone P2   160 × 160")
    box(5.25, 3.72, 2.65, "Concat + C2f", True)
    box(3.4, 2.98, 1.55, "2× up", True)
    arrow(3, 3.72, 5.25, 3.72, True)
    arrow(4.17, 2.24, 4.17, 2.62, True)
    arrow(4.95, 2.98, 5.55, 3.35, True)
    arrow(7.9, 3.72, 8.7, 3.72, True)
    box(8.7, 3.72, 2.45, "Detect P2   / 4", True)
    for level, y, size in ((3, 2.24, 80), (4, 1.34, 40), (5, 0.44, 20)):
        box(0.1, y, 2.9, f"Neck P{level}   {size} × {size}")
        arrow(3, y, 8.7, y)
        box(8.7, y, 2.45, f"Detect P{level}   / {2**level}")
    ax.scatter(4.17, 2.24, s=16, c="#007469", zorder=5)
    save(fig, "p2-branch")


def examples(gt, predictions):
    fig, axes = plt.subplots(2, 4, figsize=(8.5, 4.5), layout="constrained")
    for r, image_id in enumerate((32, 1006)):
        image = next(im for im in gt["images"] if im["id"] == image_id)
        pixels = plt.imread(DATA / image["file_name"])
        refs = [a for a in gt["annotations"] if a["image_id"] == image_id]
        for col, (name, records) in enumerate(predictions.items()):
            ax = axes[r, col]
            ax.imshow(pixels, cmap="gray", extent=(0, 200, 200, 0))
            for a in refs:
                x, y, w, h = a["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#5bffb7", lw=1.5))
            for p in records:
                if p["image_id"] != image_id or p["score"] < 0.31:
                    continue
                x, y, w, h = p["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#ffc149", ls="--", lw=1.3))
                if image_id == 1006 and p["score"] > 0.6:
                    print(
                        name,
                        image_id,
                        p["score"],
                        "IoU with large box",
                        _iou(p["bbox"], refs[0]["bbox"], 0),
                    )
            if not r:
                ax.set_title(name, weight="bold", color=COLORS[col])
            if col == 0:
                ax.set_ylabel(f"Image {image_id}", weight="bold")
            ax.set(xticks=[], yticks=[], xlim=(0, 200), ylim=(200, 0))
    save(fig, "variant-examples")


def main():
    gt = read(DATA / "coco/val.json")
    loss_stages = read(LOSS / "completed.json")["stages"]
    rows, aps, hits, pairs, evaluators, predictions = {}, {}, {}, {}, {}, {}
    for name, path in PATHS.items():
        if path.parent == LOSS:
            meta = loss_stages[path.name]
            digest = meta["validation_sha256"]
        else:
            meta = read(path / "completed.json")
            digest = meta["predictions_sha256"]
            verify(
                path / ("yolov8s-p2-best.pt" if name == "P2" else "yolov8s-p2-eiou-best.pt"),
                meta["best_sha256"],
            )
            assert meta["grids"] == [160, 80, 40, 20] and meta["parameters"] == 11672776
        if name == "Baseline":
            history = read(path / "history.json")
            verify(ROOT / "runs/outputs/predictions/yolov8s_val_preds.json", digest)
        else:
            spec = read(path / "spec.json")
            verify(DATA / "splits.json", spec["manifest_sha256"])
            assert spec["args"] == read(HYBRID / "spec.json")["args"] and not spec["smoke"]
            expected = "BboxLoss" if name == "P2" else "EfficientBboxLoss"
            assert read(path / "first-step-0.json")["box"] == expected
            progress = read(path / "progress.json")
            assert progress["finished"] and progress["best_epoch"] == meta["best_epoch"]
            history = progress["history"]
        verify(path / "val.json", digest)
        truth, records = _prepare_inputs(gt, read(path / "val.json"))
        predictions[name] = records
        ev = evaluators[name] = evaluate_coco(truth, records)
        rows[name], aps[name], hits[name], pairs[name] = summary(
            name, truth, records, ev, history, meta["best_epoch"]
        )

    # Compare annotation IDs at equal FP counts separately from the equal-recall geometry pairs.
    budget_hits = {
        name: set(traced_matches(gt, predictions[name], row["FP budget confidence"])[1])
        for name, row in rows.items()
    }
    baseline = budget_hits["Baseline"]
    missed = {a["id"] for a in gt["annotations"]} - set.union(*budget_hits.values())
    print("At 211 FP, detected by all:", len(set.intersection(*budget_hits.values())))
    print("Missed by all:", len(missed))
    for category in gt["categories"]:
        ids = {a["id"] for a in gt["annotations"] if a["category_id"] == category["id"]}
        print(category["name"], "missed by all:", len(ids & missed))

    shared = set.intersection(*(set(m) for m in pairs.values()))
    for name, row in rows.items():
        detected = budget_hits[name]
        assert len(detected) == row["FP budget TP"] and row["FP budget FP"] == 211
        row["FP budget shared with baseline"] = len(detected & baseline)
        row["FP budget gained vs baseline"] = len(detected - baseline)
        row["FP budget lost vs baseline"] = len(baseline - detected)
        row["Paired references"] = len(pairs[name])
        row["Shared references"] = len(shared)
        for field in ("abs_log_width", "abs_log_height", "iou"):
            row["Shared median " + field] = np.median([pairs[name][i][field] for i in shared])
        for lo, hi in ((0, 20), (20, 40), (40, 201)):
            ids = {a["id"] for a in gt["annotations"] if lo <= min(a["bbox"][2:]) < hi}
            key = f"Fixed short side {lo}-{hi - 1} px"
            row[f"{key} references"] = len(ids)
            row[f"{key} recall (%)"] = 100 * len(ids & hits[name]) / len(ids)
            row[f"{key} gained"] = len(ids & (hits[name] - hits["Baseline"]))
            row[f"{key} lost"] = len(ids & (hits["Baseline"] - hits[name]))
        print(name, row["mAP50:95 (%)"], row["FP budget TP"], row["Shared median abs_log_height"])

    for folder, columns in [
        (LOSS, {"B0": "Baseline", "E1": "EIoU"}),
        (P2, {"YOLOv8s": "Baseline", "YOLOv8s-P2": "P2"}),
        (HYBRID, {"Baseline": "Baseline", "EIoU": "EIoU", "Hybrid": "Hybrid"}),
    ]:
        with (folder / "comparison.csv").open(encoding="utf-8-sig") as stream:
            for item in csv.DictReader(stream):
                for col, name in columns.items():
                    if item["metric"] in rows[name]:
                        np.testing.assert_allclose(rows[name][item["metric"]], float(item[col]))
    with (OUT / "variants.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Metric", *rows])
        for key in rows["Baseline"]:
            writer.writerow([key, *(r[key] for r in rows.values())])
    scores = bootstrap_scores(evaluators, "validation", PATHS)
    deltas = []
    for a, b in (
        ("EIoU", "Baseline"),
        ("P2", "Baseline"),
        ("Hybrid", "Baseline"),
        ("Hybrid", "EIoU"),
        ("Hybrid", "P2"),
    ):
        diff = scores[a] - scores[b]
        deltas.append((a, b, diff[0], *np.percentile(diff[1:], [2.5, 97.5])))
    print(deltas)
    interaction = scores["Hybrid"] - scores["P2"] - scores["EIoU"] + scores["Baseline"]
    print("Interaction", interaction[0], np.percentile(interaction[1:], [2.5, 97.5]))
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
    )
    architecture()
    figure(aps, deltas)
    examples(gt, predictions)


if __name__ == "__main__":
    main()
