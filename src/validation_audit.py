"""Reproduce and diagnose YOLOv8s results on the canonical validation split."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluation.metrics import (
    AP_SCORE_FLOOR,
    _match_detections,
    _operating_point,
    _prepare_inputs,
    average_precision,
    precision_recall,
    select_score_threshold,
)
from evaluation.validation_diagnostics import (
    Candidates,
    associate_boxes,
    quantiles,
    strata,
    traced_matches,
)
from src.artifacts import read_json, sha256_path, write_csv, write_json
from src.samples import split_hash
from src.validation_capture import validation_samples
from src.validation_dataset_audit import audit_dataset


def compare_exports(ground_truth, predictions, archived):
    def coordinates(records):
        return np.array([[*row["bbox"], row["score"]] for row in records])

    def keys(records):
        return [(row["image_id"], row["category_id"]) for row in records]

    archive_ap = average_precision(ground_truth, archived)
    current_ap = average_precision(ground_truth, predictions)
    same_keys = keys(predictions) == keys(archived)
    comparison = {
        "counts": {"archived": len(archived), "rerun": len(predictions)},
        "same_image_class_order": same_keys,
        "exact_records": predictions == archived,
        "archived_map_50_95": archive_ap["map_50_95"],
        "rerun_map_50_95": current_ap["map_50_95"],
        "map_50_delta_points": current_ap["map_50"] - archive_ap["map_50"],
        "map_50_95_delta_points": current_ap["map_50_95"] - archive_ap["map_50_95"],
    }
    if same_keys and predictions:
        differences = abs(coordinates(predictions) - coordinates(archived))
        comparison.update(
            max_abs_xywh_px=float(differences[:, :4].max()),
            max_abs_score=float(differences[:, 4].max()),
        )
    return comparison


def summarize_history(path):
    report = read_json(path)
    rows = report["history"]
    key = "metrics/mAP50-95(B)"
    best = max(rows, key=lambda row: float(row[key]))
    return {
        "recipe": report["recipe"],
        "epochs_completed": len(rows),
        "best_native_epoch": int(best["epoch"]),
        "best_native_map_50_95": 100 * float(best[key]),
        "late_epochs": [
            {
                name: int(value) if name == "epoch" else float(value)
                for name, value in row.items()
                if name in ("epoch", "lr/pg0") or name.startswith(("train/", "val/", "metrics/mAP"))
            }
            for row in rows[-20:]
        ],
    }


def analyze(predictions, output, *, capture=None, archived=None, history=None):
    samples = validation_samples()
    dataset = audit_dataset(samples.root)
    raw_predictions = read_json(predictions)
    ground_truth, detections = _prepare_inputs(samples.coco, raw_predictions)
    capture_info = read_json(capture / "capture.json") if capture else None
    if capture_info and (
        capture_info["split"] != "val"
        or capture_info["split_sha256"] != split_hash(False)
        or capture_info["image_ids"] != [image["id"] for image in samples.images]
        or predictions.resolve() != (capture / "yolov8s_val_preds.json").resolve()
    ):
        raise ValueError("Use the predictions and manifest associated with the validation capture")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "split_audit.json", dataset)
    ap, curves = precision_recall(ground_truth, detections)
    write_csv(output / "precision_recall.csv", curves)
    selected = select_score_threshold(ground_truth, detections)
    threshold = selected["score_threshold"]
    trace, matched = traced_matches(ground_truth, detections, threshold)
    references, events = _match_detections(ground_truth, detections)
    floor = _operating_point(ground_truth["categories"], references, events, AP_SCORE_FLOOR)
    floor_matched = {
        target: index for index, (outcome, target) in trace.items() if outcome == "true_positives"
    }
    sweep = []
    for confidence in [AP_SCORE_FLOOR, *selected["threshold_grid"]]:
        point = _operating_point(ground_truth["categories"], references, events, confidence)
        for label, row in [("all", point), *point["by_class"].items()]:
            sweep.append(
                {
                    "class": label,
                    "threshold": confidence,
                    **{
                        metric: row[metric]
                        for metric in (
                            "precision",
                            "recall",
                            "f1",
                            "true_positives",
                            "false_positives",
                            "false_negatives",
                        )
                    },
                    **row["false_positive_breakdown"],
                }
            )
    write_csv(output / "confidence_sweep.csv", sweep)
    names = {category["id"]: category["name"] for category in ground_truth["categories"]}
    indexed = defaultdict(list)
    for index, prediction in enumerate(detections):
        indexed[prediction["image_id"]].append((index, prediction))
    by_image = defaultdict(list)
    for annotation in ground_truth["annotations"]:
        by_image[annotation["image_id"]].append(annotation)
    reference_rows = []
    associates = {}
    candidate_totals = Counter()
    for image in samples.images:
        image_id = image["id"]
        pairs = indexed[image_id]
        targets = by_image[image_id]
        active = [(index, pred) for index, pred in pairs if pred["score"] >= threshold]
        associations = associate_boxes(targets, active)
        associates.update(associations)
        raw_ids, owners, floor_owners = {}, {}, {}
        candidates = None
        if capture_info:
            with np.load(capture / "candidates" / f"{image_id}.npz") as arrays:
                candidates = Candidates(arrays, capture_info["nms_iou"])
            if list(candidates.records(image_id)) != [prediction for _, prediction in pairs]:
                raise ValueError(f"Candidate/COCO export mismatch on validation image {image_id}")
            raw_ids = {index: int(raw) for (index, _), raw in zip(pairs, candidates.final, strict=True)}
            owners = {raw_ids[matched[a["id"]]]: a["id"] for a in targets if a["id"] in matched}
            floor_owners = {
                raw_ids[floor_matched[a["id"]]]: a["id"] for a in targets if a["id"] in floor_matched
            }
            candidate_totals.update(
                {
                    "decoded": len(candidates.boxes),
                    "above_export_floor": int(
                        (candidates.winning_scores > np.float32(AP_SCORE_FLOOR)).sum()
                    ),
                    "post_nms_uncapped": len(candidates.kept),
                    "post_nms_capped": len(candidates.final),
                }
            )
        for target in targets:
            if target["iscrowd"]:
                continue
            annotation_id = target["id"]
            owner_index = matched.get(annotation_id)
            is_match = owner_index is not None
            is_floor_match = annotation_id in floor_matched
            _, _, w, h = target["bbox"]
            row = {
                "annotation_id": annotation_id,
                "image_id": image_id,
                "class": names[target["category_id"]],
                "reference_bbox": target["bbox"],
                "relative_area": w * h / (image["width"] * image["height"]),
                "short_side_px": min(w, h),
                "elongation": max(w, h) / min(w, h),
                "matched": is_match,
                "matched_at_ap_floor": is_floor_match,
                "official_prediction_index": owner_index,
                "association": associations.get(annotation_id),
                "stage": "matched" if is_match else "unknown_pre_nms",
                "ap_floor_miss_trace": None,
            }
            if candidates is not None:
                row.update(candidates.trace(target, threshold, raw_ids.get(owner_index), owners))
                if not is_floor_match:
                    row["ap_floor_miss_trace"] = candidates.trace(
                        target, AP_SCORE_FLOOR, None, floor_owners
                    )
            reference_rows.append(row)
    detection_rows = [
        {
            **prediction,
            "prediction_index": index,
            "class": names[prediction["category_id"]],
            "outcome": trace[index][0],
            "matched_annotation_id": trace[index][1],
            "at_operating_point": prediction["score"] >= threshold,
        }
        for index, prediction in enumerate(detections)
    ]
    for name in (None, *names.values()):
        rows = [row for row in reference_rows if name is None or row["class"] == name]
        labels = Counter(
            row["outcome"]
            for row in detection_rows
            if row["at_operating_point"] and (name is None or row["class"] == name)
        )
        common = selected if name is None else selected["by_class"][name]
        true_positives = sum(row["matched"] for row in rows)
        if (
            true_positives != common["true_positives"]
            or len(rows) - true_positives != common["false_negatives"]
            or any(labels[kind] != count for kind, count in common["false_positive_breakdown"].items())
            or sum(common["false_positive_breakdown"].values()) != common["false_positives"]
        ):
            raise RuntimeError(
                f"Reference and prediction counts did not reconcile for {name or 'all classes'}"
            )
    class_summary = {}
    for name in names.values():
        rows = [row for row in reference_rows if row["class"] == name]
        scored = [
            row for row in detection_rows if row["class"] == name and row["outcome"] != "crowd_ignored"
        ]
        class_summary[name] = {
            **ap["ap_by_class"][name],
            "references": len(rows),
            **selected["by_class"][name],
            "recall_at_ap_floor": floor["by_class"][name]["recall"],
            "miss_stages": dict(Counter(row["stage"] for row in rows if not row["matched"])),
            "true_positive_scores_at_ap_floor": quantiles(
                [row["score"] for row in scored if row["outcome"] == "true_positives"]
            ),
            "false_positive_scores_at_ap_floor": quantiles(
                [row["score"] for row in scored if row["outcome"] != "true_positives"]
            ),
            "best_decoded_target_score_at_iou50_for_misses": quantiles(
                [row.get("best_target_score_at_iou50") for row in rows if not row["matched"]]
            ),
        }
    summary = {
        "split": "val",
        "split_sha256": split_hash(False),
        "prediction_file": str(predictions),
        "prediction_sha256": sha256_path(predictions),
        "ap": ap,
        "at_operating_point": selected,
        "at_ap_floor": floor,
        "classes": class_summary,
        "candidate_counts": dict(candidate_totals) if capture_info else None,
        "miss_stages": dict(Counter(row["stage"] for row in reference_rows if not row["matched"])),
        "miss_stages_at_ap_floor": dict(
            Counter(
                (row["ap_floor_miss_trace"] or {"stage": "unknown_pre_nms"})["stage"]
                for row in reference_rows
                if not row["matched_at_ap_floor"]
            )
        ),
        "associations": {
            "associated": len(associates),
            "coverage": 100 * len(associates) / len(reference_rows),
            "unassociated_references": len(reference_rows) - len(associates),
            "unassociated_operating_detections": sum(
                row["at_operating_point"] for row in detection_rows
            )
            - len(associates),
            "below_iou50": sum(row["iou"] < 0.50 for row in associates.values()),
        },
        "reference_export_comparison": compare_exports(
            ground_truth, raw_predictions, read_json(archived)
        )
        if archived
        else None,
        "native_training_history": summarize_history(history) if history else None,
    }
    write_json(output / "reference_traces.json", reference_rows)
    write_json(output / "prediction_events.json", detection_rows)
    write_json(output / "strata.json", strata(reference_rows))
    write_json(output / "validation_summary.json", summary)
    from src.validation_panels import render

    render(samples, output, curves, reference_rows, detections, names, capture, threshold)
    print(
        f"Validation mAP50:95 {ap['map_50_95']:.4f}%, AP50 {ap['map_50']:.4f}%, AP75 {ap['map_75']:.4f}%"
    )
    print(f"Confidence {threshold:.2f}, validation miss stages {summary['miss_stages']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--archived-export", type=Path)
    parser.add_argument("--training-history", type=Path)
    args = parser.parse_args()
    analyze(
        args.predictions,
        args.output,
        capture=args.capture,
        archived=args.archived_export,
        history=args.training_history,
    )
