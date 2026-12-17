"""Per-reference diagnostics alongside the common one-to-one metrics."""

from collections import Counter, defaultdict

import numpy as np

from .metrics import AP_SCORE_FLOOR, MATCH_IOU_THRESHOLD, _iou, _match_detections


def box_iou(boxes, target):
    """IoU of an XYXY array and an XYWH reference, in pixel-edge coordinates."""
    left, top, width, height = target
    start = np.maximum(boxes[:, :2], [left, top])
    end = np.minimum(boxes[:, 2:], [left + width, top + height])
    overlap = np.maximum(end - start, 0).prod(axis=1)
    union = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) + width * height - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


class Candidates:
    def __init__(self, arrays, nms_iou):
        self.boxes = arrays["original_xyxy"].astype(float)
        self.scores = arrays["class_scores"].astype(float)
        self.labels = self.scores.argmax(axis=1) + 1
        self.winning_scores = self.scores.max(axis=1)
        self.kept = arrays["nms_indices"]
        self.final = arrays["final_indices"]
        self.nms_mask = np.isin(np.arange(len(self.boxes)), self.kept)
        self.final_mask = np.isin(np.arange(len(self.boxes)), self.final)
        xywh = arrays["input_xywh"]
        self.input_boxes = np.column_stack(
            (xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2)
        )
        self.input_boxes += (self.labels[:, None] - 1) * 7680
        self.nms_iou = nms_iou

    def records(self, image_id):
        for raw_id in self.final:
            x1, y1, x2, y2 = self.boxes[raw_id].tolist()
            yield {
                "image_id": image_id,
                "category_id": int(self.labels[raw_id]),
                "score": float(self.winning_scores[raw_id]),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
            }

    def possible_suppressors(self, raw_id):
        # IoU is measured in the unclipped, class-offset NMS coordinate system.
        possible = self.kept[
            (self.labels[self.kept] == self.labels[raw_id])
            & (self.winning_scores[self.kept] >= self.winning_scores[raw_id])
        ]
        x1, y1, x2, y2 = self.input_boxes[raw_id]
        ious = box_iou(self.input_boxes[possible], [x1, y1, x2 - x1, y2 - y1])
        return [int(index) for index in possible[ious > self.nms_iou]]

    def trace(self, reference, threshold, matched_raw, owners):
        label = reference["category_id"]
        ious = box_iou(self.boxes, reference["bbox"])
        geometry = ious >= MATCH_IOU_THRESHOLD
        correct_scores = self.scores[:, label - 1]
        target_score = geometry & (correct_scores >= threshold)
        winner = self.labels == label
        eligible = target_score & winner
        suppressed = eligible & ~self.nms_mask
        capped = eligible & self.nms_mask & ~self.final_mask
        final = eligible & self.final_mask
        below_floor = geometry & winner & (self.winning_scores <= np.float32(AP_SCORE_FLOOR))
        # The common export admits scores strictly above the floor. Its operating point is inclusive.
        eligible_at_floor = eligible & ~below_floor
        suppressed &= eligible_at_floor
        capped &= eligible_at_floor
        final &= eligible_at_floor
        competing = {int(raw): owners[int(raw)] for raw in np.flatnonzero(final) if int(raw) in owners}
        geometric_best = int(ious.argmax())
        ranked = sorted(
            np.flatnonzero(geometry), key=lambda idx: (-correct_scores[idx], -ious[idx], idx)
        )
        exemplar = (
            matched_raw if matched_raw is not None else (int(ranked[0]) if ranked else geometric_best)
        )
        blockers = {}
        for raw in np.flatnonzero(suppressed):
            possible = self.possible_suppressors(raw)
            blockers[int(raw)] = possible
        if matched_raw is not None:
            stage = "matched"
        elif final.any():
            if set(np.flatnonzero(final)) != set(competing):
                raise RuntimeError("An overlapping final candidate has no one-to-one match owner")
            stage = "competition"
        elif capped.any() and suppressed.any():
            stage = "ambiguous_nms_or_cap"
        elif capped.any():
            stage = "detection_cap"
        elif suppressed.any():
            stage = "nms" if all(blockers.values()) else "unknown_nms_rejection"
        elif eligible.any():
            stage = "export_score_floor"
        elif target_score.any():
            stage = "classification"
        elif geometry.any() and (geometry & ~winner & (self.winning_scores >= threshold)).any():
            stage = "ambiguous_score_and_class"
        elif geometry.any():
            stage = "low_confidence"
        else:
            stage = "no_decoded_overlap"
        if matched_raw is None:
            for mask in (final, capped, suppressed, target_score):
                if mask.any():
                    exemplar = next(int(idx) for idx in ranked if mask[idx])
                    break
        return {
            "stage": stage,
            "raw_candidate_count": len(ious),
            "geometry_count": int(geometry.sum()),
            "above_export_floor_count": int(
                (geometry & (self.winning_scores > np.float32(AP_SCORE_FLOOR))).sum()
            ),
            "target_score_count": int(target_score.sum()),
            "correct_winner_count": int(eligible_at_floor.sum()),
            "wrong_winner_above_threshold_count": int(
                (geometry & ~winner & (self.winning_scores >= threshold)).sum()
            ),
            "suppressed_count": int(suppressed.sum()),
            "capped_count": int(capped.sum()),
            "final_count": int(final.sum()),
            "best_geometry_iou": float(ious[geometric_best]),
            "best_geometry_raw_id": geometric_best,
            "best_target_score_at_iou50": float(correct_scores[ranked[0]]) if ranked else None,
            "example_raw_id": exemplar,
            "example_bbox_xyxy": self.boxes[exemplar].tolist(),
            "example_iou": float(ious[exemplar]),
            "example_target_score": float(correct_scores[exemplar]),
            "example_winning_score": float(self.winning_scores[exemplar]),
            "example_winner": int(self.labels[exemplar]),
            "possible_suppressors_by_raw_id": blockers,
            "competing_candidate_owners": competing,
        }


def traced_matches(ground_truth, detections, threshold):
    trace = {}
    _match_detections(ground_truth, detections, trace=trace)
    matched = {
        annotation_id: index
        for index, (outcome, annotation_id) in trace.items()
        if outcome == "true_positives" and detections[index]["score"] >= threshold
    }
    return trace, matched


def associate_boxes(references, predictions):
    """Greedy geometric association within an image, independent of official matching."""
    pairs = []
    for reference in references:
        if reference["iscrowd"]:
            continue
        gx, gy, gw, gh = reference["bbox"]
        for index, prediction in predictions:
            if prediction["category_id"] != reference["category_id"]:
                continue
            box = prediction["bbox"]
            iou = _iou(box, reference["bbox"], False)
            px, py, pw, ph = box
            dx = (px + pw / 2 - gx - gw / 2) / gw
            dy = (py + ph / 2 - gy - gh / 2) / gh
            if iou < 0.10 or (iou < MATCH_IOU_THRESHOLD and max(abs(dx), abs(dy)) > 0.75):
                continue
            pairs.append((-iou, -prediction["score"], reference["id"], index, dx, dy, pw / gw, ph / gh))
    used_targets, used_predictions = set(), set()
    associations = {}
    for neg_iou, neg_score, target_id, index, dx, dy, width_ratio, height_ratio in sorted(pairs):
        if target_id in used_targets or index in used_predictions:
            continue
        used_targets.add(target_id)
        used_predictions.add(index)
        associations[target_id] = {
            "prediction_index": index,
            "iou": -neg_iou,
            "score": -neg_score,
            "dx": dx,
            "dy": dy,
            "abs_dx": abs(dx),
            "abs_dy": abs(dy),
            "log_width": float(np.log(width_ratio)),
            "log_height": float(np.log(height_ratio)),
            "abs_log_width": abs(float(np.log(width_ratio))),
            "abs_log_height": abs(float(np.log(height_ratio))),
        }
    return associations


def quantiles(values):
    values = [value for value in values if value is not None]
    return {
        "n": len(values),
        **{
            name: float(np.quantile(values, q)) if values else None
            for name, q in (("p10", 0.1), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("p90", 0.9))
        },
    }


def strata(reference_rows):
    groups = defaultdict(list)
    for row in reference_rows:
        cls = row["class"]
        groups[cls, "all", "all"].append(row)
        for name, cutoffs in (
            ("relative_area", (0.05, 0.20)),
            ("short_side_px", (20, 40)),
            ("elongation", (2, 4)),
        ):
            first, second = cutoffs
            value = row[name]
            bucket = (
                f"<{first}"
                if value < first
                else f"[{first}, {second})"
                if value < second
                else f">={second}"
            )
            groups[cls, name, bucket].append(row)
    return [
        {
            "class": cls,
            "dimension": dim,
            "bin": bucket,
            "references": len(rows),
            "matched": sum(row["matched"] for row in rows),
            "recall": 100 * sum(row["matched"] for row in rows) / len(rows),
            "matched_at_ap_floor": sum(row["matched_at_ap_floor"] for row in rows),
            "recall_at_ap_floor": 100 * sum(row["matched_at_ap_floor"] for row in rows) / len(rows),
            "miss_stages": dict(Counter(row["stage"] for row in rows if not row["matched"])),
            "associated": sum(row["association"] is not None for row in rows),
            "coverage": 100 * sum(row["association"] is not None for row in rows) / len(rows),
            "near_misses": sum(
                row["association"] is not None and row["association"]["iou"] < 0.50 for row in rows
            ),
            "unassociated": sum(row["association"] is None for row in rows),
            "errors": {
                metric: quantiles([row["association"][metric] for row in rows if row["association"]])
                for metric in (
                    "iou",
                    "dx",
                    "dy",
                    "abs_dx",
                    "abs_dy",
                    "log_width",
                    "log_height",
                    "abs_log_width",
                    "abs_log_height",
                )
            },
        }
        for (cls, dim, bucket), rows in sorted(groups.items())
    ]
