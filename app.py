"""Interactive NEU-DET inspection on decoded grayscale images."""

import sys
from collections import Counter
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw

from src.artifacts import read_json
from src.config import CLASSES, MODELS, ROOT, VARIANTS, outputs, processed, run_name
from src.detectors import Detector, setup
from src.samples import Samples
from src.selection import select_model

COLORS = ["#ff8c53", "#40e0b2", "#f3d75c", "#6fc4ff", "#fa8bd1", "#bda3ff"]
st.set_page_config(page_title="Steel defect inspection", layout="wide")


@st.cache_resource
def load(name, path, modified, device, smoke):
    setup()
    return Detector.load(name, Path(path), device, smoke), Lock()


def draw(image, rows, truth):
    canvas = Image.fromarray(image).convert("RGB")
    canvas = canvas.resize((canvas.width * 2, canvas.height * 2)) if canvas.width <= 400 else canvas
    scale = canvas.width / image.shape[1]
    pen = ImageDraw.Draw(canvas)
    for a in truth:
        x, y, w, h = a["bbox"]
        pen.rectangle(tuple(v * scale for v in (x, y, x + w, y + h)), outline="white", width=2)
        pen.text(
            (x * scale, y * scale),
            "GT " + CLASSES[a["category_id"] - 1],
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
    for box in rows:
        label = box["class"]
        color = COLORS[CLASSES.index(label)]
        coords = tuple(box[k] * scale for k in ("x1", "y1", "x2", "y2"))
        pen.rectangle(coords, outline=color, width=2)
        pen.text(
            (coords[0], max(0, coords[1] - 12)),
            f"{label} {box['confidence']:.2f}",
            fill=color,
            stroke_width=1,
            stroke_fill="black",
        )
    return canvas


def inspect(tag, base, image, truth, device, smoke, column):
    out = outputs(smoke)
    name, path = base[tag]
    report = out / "metrics" / f"{tag}_evaluation.json"
    threshold = read_json(report)["threshold"] if report.exists() else 0.25
    nms_default = MODELS[name]["nms"]
    if tag == "SSD300 · historical run":
        threshold = read_json(path.with_name("test.json"))["validation_threshold_selection"][
            "score_threshold"
        ]
        nms_default = 0.60
    with column:
        st.subheader(tag)
        confidence = st.slider("Confidence", 0.001, 1.0, float(threshold), 0.001, key=tag + "conf")
        nms = st.slider("NMS IoU", 0.01, 1.0, float(nms_default), 0.01, key=tag + "nms")
        detector, lock = load(name, str(path), path.stat().st_mtime_ns, device, smoke)
        with lock:
            detector.score, detector.nms = confidence, nms
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            pred = detector.predict([image])[0]
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = perf_counter() - start
        rows = [
            {
                "class": CLASSES[label - 1],
                "confidence": score,
                **dict(zip(("x1", "y1", "x2", "y2"), box)),
            }
            for label, score, box in zip(
                pred["labels"].tolist(), pred["scores"].tolist(), pred["boxes"].tolist()
            )
        ]
        st.image(draw(image, rows, truth))
        left, right = st.columns(2)
        left.metric("Latency", f"{elapsed * 1000:.1f} ms")
        right.metric("Estimated FPS", f"{1 / elapsed:.1f}")
        counts = Counter(r["class"] for r in rows)
        st.caption(
            " · ".join(f"{c} {n}" for c, n in counts.items()) or "No defects detected at this threshold."
        )
        if rows:
            st.dataframe(rows, hide_index=True)


def main():
    archived = ROOT / "runs" / "ssd-42-lr001-e100" / "best.pt"
    have_archive = archived.is_file() and archived.with_name("test.json").is_file()
    smoke = "--smoke-test" in sys.argv or (
        not have_archive
        and not any((outputs(False) / "checkpoints").glob("*.pt"))
        and any((outputs(True) / "checkpoints").glob("*.pt"))
    )
    out = outputs(smoke)
    st.title("Steel defect inspection")
    if smoke:
        st.caption("Smoke-test checkpoints · one training epoch")
    base = {}
    for model in MODELS:
        for variant in VARIANTS:
            tag = run_name(model, variant)
            path = out / "checkpoints" / f"{tag}.pt"
            if path.exists():
                base[tag] = (model, path)
    if not base and not smoke and have_archive:
        base["SSD300 · historical run"] = ("ssd300", archived)
    if not base:
        st.info(
            "Train a detector to populate outputs/checkpoints, or launch with -- --smoke-test to inspect a smoke run."
        )
        return
    complete = [
        m
        for m in MODELS
        if m in base
        and all((out / "metrics" / f"{m}_{part}.json").exists() for part in ("evaluation", "efficiency"))
    ]
    best = select_model(smoke, complete) if complete else next(iter(base))
    chosen = st.sidebar.selectbox("Model", list(base), index=list(base).index(best))
    compare = len(base) > 1 and st.sidebar.checkbox("Compare two models")
    tags = [chosen]
    if compare:
        tags.append(st.sidebar.selectbox("Comparison model", [tag for tag in base if tag != chosen]))
    device = st.sidebar.selectbox("Device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    gallery = (processed(smoke) / "coco" / "test.json").exists()
    source = st.radio(
        "Image source", (["Test gallery"] if gallery else []) + ["Upload"], horizontal=True
    )
    truth = []
    if source == "Upload":
        upload = st.file_uploader("Upload an inspection image", type=["jpg", "jpeg", "png", "bmp"])
        if not upload:
            return
        with Image.open(BytesIO(upload.getvalue())) as im:
            image = np.array(im.convert("L"))
    else:
        ds = Samples("test", smoke)
        # One example per class gives the gallery coverage across the six defects.
        examples = {}
        for idx, im in enumerate(ds.images):
            for a in ds.boxes[im["id"]]:
                examples.setdefault(CLASSES[a["category_id"] - 1], idx)
        selected = st.selectbox("Test example", list(examples))
        idx = examples[selected]
        image = ds.pixels(idx)
        if st.checkbox("Show ground truth"):
            truth = ds.boxes[ds.images[idx]["id"]]
    for tag, column in zip(tags, st.columns(len(tags))):
        inspect(tag, base, image, truth, device, smoke, column)


if __name__ == "__main__":
    main()
