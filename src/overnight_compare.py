"""Common validation comparison at fixed confidence and comparable recall."""

from collections import defaultdict
from datetime import UTC, datetime
from statistics import median

import numpy as np

from evaluation.metrics import (
    _match_detections,
    _operating_point,
    _prepare_inputs,
    precision_recall,
)
from evaluation.validation_diagnostics import associate_boxes
from src.artifacts import write_bytes, write_csv, write_json
from src.validation_capture import validation_samples

CONFIDENCE = 0.31


def closest_threshold(events, target_tp):
    """Nearest achievable recall, then fewest FPs, then largest threshold."""
    grouped = defaultdict(list)
    for score, _, outcome in events:
        grouped[score].append(outcome)
    tp = fp = 0
    options = []
    for score in sorted({1.0, *grouped}, reverse=True):
        for outcome in grouped[score]:
            if outcome == "true_positives":
                tp += 1
            else:
                fp += 1
        options.append((abs(tp - target_tp), fp, -score))
    return -min(options)[2]


def associations(gt, detections, confidence):
    references, active = defaultdict(list), defaultdict(list)
    for row in gt["annotations"]:
        references[row["image_id"]].append(row)
    for index, row in enumerate(detections):
        if row["score"] >= confidence:
            active[row["image_id"]].append((index, row))
    matches = {}
    for image_id, rows in references.items():
        matches.update(associate_boxes(rows, active[image_id]))
    return matches


def midpoint(matches, key):
    return median(row[key] for row in matches.values()) if matches else None


def measure(gt, records, target_tp=None):
    gt, detections = _prepare_inputs(gt, records)
    ap, curves = precision_recall(gt, detections)
    counts, events = _match_detections(gt, detections)
    metrics = {"mAP50:95 (%)": ap["map_50_95"], "AP50 (%)": ap["map_50"], "AP75 (%)": ap["map_75"]}
    for name, row in ap["ap_by_class"].items():
        for key in ("ap_50_95", "ap_50", "ap_75"):
            metrics[f"{name} {key} (%)"] = row.get(key)
    fixed = _operating_point(gt["categories"], counts, events, CONFIDENCE)
    points = {"Fixed": CONFIDENCE}
    if target_tp is None:
        target_tp = fixed["true_positives"]
    points["Recall comparison"] = (
        closest_threshold(events, target_tp) if target_tp != fixed["true_positives"] else CONFIDENCE
    )
    matched = {}
    for label, threshold in points.items():
        point = _operating_point(gt["categories"], counts, events, threshold)
        errors = point["false_positive_breakdown"]
        if (
            point["true_positives"] + point["false_negatives"] != sum(counts.values())
            or sum(errors.values()) != point["false_positives"]
        ):
            raise RuntimeError("Validation counts failed to reconcile")
        pairs = associations(gt, detections, threshold)
        matched[label] = pairs
        summary = {
            "confidence": threshold,
            "recall (%)": point["recall"],
            "TP": point["true_positives"],
            "FN": point["false_negatives"],
            "FP": point["false_positives"],
            **errors,
            "associations": len(pairs),
            "coverage (%)": 100 * len(pairs) / sum(counts.values()),
            "unpaired references": sum(counts.values()) - len(pairs),
            "unpaired predictions": point["true_positives"] + point["false_positives"] - len(pairs),
            "pairs below 0.50": sum(pair["iou"] < 0.50 for pair in pairs.values()),
            "median |log width ratio|": midpoint(pairs, "abs_log_width"),
            "median |log height ratio|": midpoint(pairs, "abs_log_height"),
        }
        for name in ("crazing", "rolled-in_scale"):
            summary[f"{name} recall (%)"] = point["by_class"][name]["recall"]
        metrics.update({f"{label} {key}": value for key, value in summary.items()})
    return metrics, matched, curves


def plots(folder, samples, curves, histories, predictions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for label, history in histories.items():
        axes[0].plot(
            [int(row["epoch"]) for row in history],
            [100 * float(row["metrics/mAP50-95(B)"]) for row in history],
            label=label,
        )
        for axis, threshold in zip(axes[1:], [0.5, 0.75], strict=True):
            values = [row["precision"] for row in curves[label] if row["iou"] == threshold]
            axis.plot(range(101), np.mean(np.reshape(values, (-1, 101)), axis=0), label=label)
            axis.set(
                title=f"Common validation · IoU {threshold:.2f}",
                xlabel="Recall (%)",
                ylabel="Mean precision (%)",
                ylim=(0, 101),
            )
    axes[0].set(title="Native validation", xlabel="Epoch", ylabel="mAP50:95 (%)")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(folder / "validation_curves.png", dpi=150)
    plt.close(fig)
    # Freeze the cases from the prior validation audit, before observing E1.
    ids = (1470, 32, 1103, 1006)
    indexes = {image["id"]: index for index, image in enumerate(samples.images)}
    fig, axes = plt.subplots(2, len(ids), figsize=(14, 7.4), layout="constrained")
    for row, (label, records) in enumerate(predictions.items()):
        for col, image_id in enumerate(ids):
            ax = axes[row, col]
            pixels = samples.pixels(indexes[image_id])
            ax.imshow(pixels, cmap="gray", extent=(0, pixels.shape[1], pixels.shape[0], 0))
            for box in samples.boxes[image_id]:
                x, y, w, h = box["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, color="#24ff9a", lw=1.4))
            for box in records:
                if box["image_id"] == image_id and box["score"] >= CONFIDENCE:
                    x, y, w, h = box["bbox"]
                    ax.add_patch(Rectangle((x, y), w, h, fill=False, color="#ffb32a", lw=1.6, ls="--"))
                    ax.text(
                        x,
                        max(10, y),
                        f"{box['category_id']} · {box['score']:.2f}",
                        color="white",
                        backgroundcolor="#422400",
                        fontsize=7,
                        clip_on=True,
                    )
            ax.set_title(f"{label} · image {image_id}")
            ax.set_axis_off()
    fig.suptitle(
        "Crazing (left) and rolled-in scale (right) · green references · amber class ID and score ≥ 0.31"
    )
    fig.savefig(folder / "paired_examples.png", dpi=150)
    plt.close(fig)


def format_value(value):
    if value is None:
        return "—"
    return str(value) if isinstance(value, int) else f"{value:.5f}"


def compare(folder, predictions, histories, control):
    samples = validation_samples()
    base, a, curve_a = measure(samples.coco, predictions["B0"])
    trial, b, curve_b = measure(samples.coco, predictions["E1"], base["Fixed TP"])
    for point in a:
        shared = a[point].keys() & b[point].keys()
        for results, associations_by_point in ((base, a), (trial, b)):
            shared_rows = {key: associations_by_point[point][key] for key in shared}
            results[f"{point} shared n"] = len(shared)
            results[f"{point} shared median score"] = midpoint(shared_rows, "score")
            for dim in ("width", "height"):
                results[f"{point} shared {dim} error"] = midpoint(shared_rows, f"abs_log_{dim}")
    table = []
    for key, value in base.items():
        other = trial[key]
        delta = other - value if other is not None and value is not None else None
        table.append({"metric": key, "B0": value, "E1": other, "delta": delta})
    write_csv(folder / "comparison.csv", table)
    write_json(folder / "associations.json", {"B0": a, "E1": b})
    plots(folder, samples, {"B0": curve_a, "E1": curve_b}, histories, predictions)
    delta = {row["metric"]: row["delta"] for row in table}
    title = f"YOLOv8s validation · {folder.name}"
    lines = [
        f"# {title}",
        "",
        f"Control source — {control}. E1 uses EIoU. Deltas are E1 minus B0, in percentage points for percentages.",
        "",
        "| Metric | B0 | E1 | Δ |",
        "|---|---:|---:|---:|",
    ]
    for row in table:
        name = row["metric"]
        if name.startswith("Recall comparison") and name not in {
            "Recall comparison confidence",
            "Recall comparison recall (%)",
            "Recall comparison localization",
            "Recall comparison shared n",
            "Recall comparison shared median score",
            "Recall comparison shared width error",
            "Recall comparison shared height error",
        }:
            continue
        if name.endswith(("ap_50 (%)", "ap_75 (%)")) or name.startswith("Fixed shared"):
            continue
        name = name.replace("|", "∣").replace("ap_50_95", "AP50:95").replace("_", " ")
        lines.append(
            f"| {name} | " + " | ".join(format_value(row[key]) for key in ("B0", "E1", "delta")) + " |"
        )
    gap = abs(delta["Recall comparison recall (%)"])
    size_deltas = [delta[f"Recall comparison shared {dim} error"] for dim in ("width", "height")]
    if len(histories["B0"]) != len(histories["E1"]):
        verdict = "The realized training durations differ. Treat the comparison as exploratory and withhold causal attribution."
    elif gap > 0.5 or not trial["Recall comparison shared n"]:
        verdict = "Comparable recall or shared coverage is insufficient for a geometry conclusion."
    elif delta["AP75 (%)"] > 0 and all(value < 0 for value in size_deltas):
        verdict = "Higher AP75 and smaller shared-reference size errors at similar recall support the predicted direction on this seed."
    else:
        verdict = "The joint prediction of higher AP75 and smaller shared-reference width and height errors was unmet."
    epochs = ", ".join(f"{label} {len(rows)} epochs" for label, rows in histories.items())
    lines.extend(
        [
            "",
            f"{epochs}. {verdict}",
            "",
            (
                "Common COCO AP uses the 0.001 export floor, class-aware NMS at 0.70 and 100 detections per image. "
                "Fixed counts use confidence 0.31 and matching IoU 0.50. The recall comparison targets B0's fixed TP count. "
                "If needed, E1 uses the closest attainable TP count, then fewer FP, then higher confidence. "
                "A gap over 0.5 points counts as insufficient overlap in recall."
            ),
            "",
            (
                "Diagnostic pairs are greedy within image and class by descending IoU, score, then ascending reference ID and prediction index. "
                "Require IoU ≥0.10. Below 0.50, each center offset must be ≤0.75 of the corresponding reference dimension. "
                "Errors are median absolute natural logs of predicted/reference size. Shared rows restrict each model to the same associated reference IDs. "
                "Changing scores can change which boxes qualify. Inspect coverage and recall alongside errors."
            ),
            "",
            (
                "Seed 42 only. Historical test errors motivated the hypothesis. Convergence remains unresolved. "
                "The original COCO source is documented, but its original byte digest and optional augmentation library versions are unavailable. "
                "Hardware, library versions and resumed training can affect the outcome."
            ),
            "",
            "[All metrics](comparison.csv) · [Curves](validation_curves.png) · [Paired examples](paired_examples.png)",
        ]
    )
    report = "\n".join(lines) + "\n"
    write_bytes(folder / "comparison.md", report.encode())
    return report


def update_log(folder, report, control):
    record = folder / "bottleneck_analysis.md"
    marker = f"<!-- overnight:{folder.name} -->"
    previous = record.read_text(encoding="utf-8") if record.exists() else "# Validation runs\n"
    if marker in previous:
        return
    today = datetime.now(UTC).date()
    entry = f"""
{marker}
## {today} — Overnight validation {folder.name}

{control}. Seed 42, YOLOv8s COCO initialization, 640 px, batch 8, nominal batch 64, CUDA AMP, AdamW 0.001, linear schedule, maximum 80 epochs, patience 20, Mosaic disabled for the last 10 planned epochs. Native validation mAP50:95 selects best weights. [Run settings](plan.json) · [Completed stages](completed.json) · [Comparison](comparison.md)

{report.partition(chr(10))[2]}
"""
    write_bytes(record, (previous.rstrip() + "\n" + entry).encode())
