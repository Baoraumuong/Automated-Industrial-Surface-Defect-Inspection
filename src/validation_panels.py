"""Render validation precision–recall, reference examples, and exploratory features."""

import os

import numpy as np

from src.artifacts import write_json


def render(samples, output, curves, references, detections, names, capture, threshold):
    os.environ["MPLCONFIGDIR"] = str(output / ".matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True, layout="constrained")
    for ax, iou in zip(axes, (0.50, 0.75), strict=True):
        for name in names.values():
            points = [row for row in curves if row["class"] == name and row["iou"] == iou]
            if points:
                ax.plot(
                    [row["recall"] for row in points], [row["precision"] for row in points], label=name
                )
        ax.set(title=f"IoU {iou:.2f}", xlabel="Recall (%)", xlim=(0, 100), ylim=(0, 102))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Interpolated precision (%)")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "precision_recall.png", dpi=150)
    plt.close(fig)

    pairs = []
    for cls in ("crazing", "rolled-in_scale"):
        misses = [row for row in references if row["class"] == cls and not row["matched"]]
        successes = [row for row in references if row["class"] == cls and row["matched"]]
        if misses and successes:
            # Prefer a missed reference with an associated prediction below IoU 0.50.
            miss = min(
                misses,
                key=lambda row: (
                    row["association"] is None or row["association"]["iou"] >= 0.50,
                    abs(row["association"]["iou"] - 0.45) if row["association"] else 1,
                    row["annotation_id"],
                ),
            )
            hit = min(
                successes,
                key=lambda row: (
                    row["image_id"] == miss["image_id"],
                    abs(np.log(row["relative_area"] / miss["relative_area"]))
                    + abs(np.log(row["elongation"] / miss["elongation"])),
                    row["annotation_id"],
                ),
            )
            pairs.extend((hit, miss))
    represented = {row["stage"] for row in pairs}
    extra = [
        next(row for row in references if row["stage"] == stage)
        for stage in sorted({row["stage"] for row in references} - represented - {"matched"})
    ]
    examples = pairs + extra
    if not examples:
        return
    image_indexes = {image["id"]: index for index, image in enumerate(samples.images)}
    pixels = {row["image_id"]: samples.pixels(image_indexes[row["image_id"]]) for row in examples}

    def outline(ax, bbox, color, style="-"):
        x, y, width, height = bbox
        ax.add_patch(
            Rectangle((x, y), width, height, fill=False, edgecolor=color, linewidth=1.3, ls=style)
        )

    def draw(ax, row):
        image_id = row["image_id"]
        im = pixels[image_id]
        ax.imshow(im, cmap="gray", vmin=0, vmax=255, extent=(0, im.shape[1], im.shape[0], 0))
        for target in samples.boxes[image_id]:
            if target["id"] != row["annotation_id"]:
                outline(ax, target["bbox"], "#b7c2cd", ":")
        outline(ax, row["reference_bbox"], "#19fc91")
        prediction_index = row["official_prediction_index"]
        if prediction_index is None and row["association"]:
            prediction_index = row["association"]["prediction_index"]
        if prediction_index is not None:
            outline(ax, detections[prediction_index]["bbox"], "#ffb024")
        if not row["matched"] and "example_bbox_xyxy" in row:
            x1, y1, x2, y2 = row["example_bbox_xyxy"]
            outline(ax, [x1, y1, x2 - x1, y2 - y1], "#fa62ff", "--")
        ax.set_title(
            f"{row['class']} · image {image_id}, ref {row['annotation_id']}\n{row['stage'].replace('_', ' ')}",
            fontsize=8,
        )
        ax.set_axis_off()

    columns = min(4, len(examples))
    fig, axes = plt.subplots(
        (len(examples) + columns - 1) // columns,
        columns,
        figsize=(columns * 3, 3.2 * ((len(examples) + columns - 1) // columns)),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, row in zip(axes.flat, examples):
        draw(ax, row)
    fig.suptitle(f"Validation examples at confidence {threshold:.2f}")
    fig.legend(
        handles=[
            Line2D([], [], color=color, ls=style, label=label)
            for color, style, label in (
                ("#19aa62", "-", "Selected reference"),
                ("#78838a", ":", "Other reference"),
                ("#e69320", "-", "Matched or associated detection"),
                ("#bd30c8", "--", "Decoded candidate trace"),
            )
        ],
        loc="lower center",
        ncol=4,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08, wspace=0.15, hspace=0.32)
    fig.savefig(output / "validation_examples.png", dpi=160)
    plt.close(fig)

    feature_cases = []
    if capture and pairs:
        feature_arrays = []
        for row in pairs:
            with np.load(capture / "candidates" / f"{row['image_id']}.npz") as arrays:
                feature_arrays.append(
                    (
                        arrays["input_shape"],
                        {name: arrays[name] for name in arrays.files if name.startswith("rms_stride_")},
                    )
                )
        levels = sorted(feature_arrays[0][1], key=lambda name: int(name.rsplit("_", 1)[1]))
        fig, axes = plt.subplots(
            len(pairs),
            1 + len(levels),
            figsize=(11, 2.65 * len(pairs)),
            squeeze=False,
            layout="constrained",
        )
        for index, (row, (shape, maps)) in enumerate(zip(pairs, feature_arrays, strict=True)):
            draw(axes[index, 0], row)
            im = pixels[row["image_id"]]
            gain = min(shape[0] / im.shape[0], shape[1] / im.shape[1])
            pad_x = round((shape[1] - im.shape[1] * gain) / 2 - 0.1)
            pad_y = round((shape[0] - im.shape[0] * gain) / 2 - 0.1)
            statistics = {}
            for col, level in enumerate(levels, start=1):
                plane = maps[level]
                stride = int(level.rsplit("_", 1)[1])
                ax = axes[index, col]
                shared_max = max(float(other[level].max()) for _, other in feature_arrays)
                ax.imshow(
                    plane, cmap="magma", vmin=0, vmax=shared_max, extent=(0, shape[1], shape[0], 0)
                )
                x, y, w, h = row["reference_bbox"]
                bounds = [x * gain + pad_x, y * gain + pad_y, w * gain, h * gain]
                outline(ax, bounds, "#19fc91")
                if index == 0:
                    ax.set_title(f"Stride {stride} · channel RMS", fontsize=9)
                ax.set_axis_off()
                cx = (np.arange(plane.shape[1]) + 0.5) * stride
                cy = (np.arange(plane.shape[0]) + 0.5) * stride
                inside = ((cx >= bounds[0]) & (cx < bounds[0] + bounds[2]))[None] & (
                    (cy >= bounds[1]) & (cy < bounds[1] + bounds[3])
                )[:, None]
                image_region = ((cx >= pad_x) & (cx < pad_x + im.shape[1] * gain))[None] & (
                    (cy >= pad_y) & (cy < pad_y + im.shape[0] * gain)
                )[:, None]
                outside = image_region & ~inside
                statistics[stride] = {
                    "inside_cells": int(inside.sum()),
                    "outside_cells": int(outside.sum()),
                    "inside_rms_median": float(np.median(plane[inside])) if inside.any() else None,
                    "outside_rms_median": float(np.median(plane[outside])) if outside.any() else None,
                }
            feature_cases.append(
                {
                    "annotation_id": row["annotation_id"],
                    "image_id": row["image_id"],
                    "by_stride": statistics,
                }
            )
        fig.savefig(output / "feature_examples.png", dpi=160)
        plt.close(fig)
    write_json(
        output / "example_cases.json",
        {"examples": examples, "exploratory_feature_cases": feature_cases},
    )
