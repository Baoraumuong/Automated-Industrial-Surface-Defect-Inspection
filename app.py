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
from src.config import CLASSES, MODELS, ROOT, outputs, processed
from src.detectors import Detector, setup
from src.samples import Samples

COLORS = ["#ff8c53", "#40e0b2", "#f3d75c", "#6fc4ff", "#fa8bd1", "#bda3ff"]
st.set_page_config(page_title="Steel defect inspection", layout="wide")


def infer_model_name(stem: str) -> str | None:
    lower = stem.lower()
    if "retinet" in lower or "retinanet" in lower:
        return "retinanet"
    if "faster" in lower:
        return "fasterrcnn"
    if "ssd" in lower:
        return "ssd300"
    for name in MODELS:
        if name.lower() in lower:
            return name
    return None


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


def discover_all_checkpoints(out: Path, smoke: bool, have_archive: bool, archived: Path) -> dict[str, Path]:
    """Discover every .pt and .pth file by actual filename without overwriting duplicates."""
    files: dict[str, Path] = {}
    scan_dirs = [out / "checkpoints", ROOT]
    for folder in scan_dirs:
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in (".pt", ".pth") or path.stem.endswith("_latest"):
                continue
            if any(existing.resolve() == path.resolve() for existing in files.values()):
                continue
            label = path.name if path.parent == out / "checkpoints" else f"{path.name} (root)"
            files[label] = path
    if not files and not smoke and have_archive:
        files["SSD300 · historical run (best.pt)"] = archived
    return files


def resolve_architecture(label: str, path: Path, key_prefix: str) -> str:
    """Auto-detect model architecture from filename or checkpoint metadata, with manual override."""
    if label.startswith("SSD300 · historical run"):
        return "ssd300"
    guessed = infer_model_name(path.stem)
    if guessed is None:
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(ckpt, dict) and "recipe" in ckpt and ckpt["recipe"].get("model") in MODELS:
                guessed = ckpt["recipe"]["model"]
        except Exception:
            pass
    default_idx = list(MODELS).index(guessed) if guessed in MODELS else 0
    return st.sidebar.selectbox(
        f"Architecture for {path.name}",
        list(MODELS),
        index=default_idx,
        key=f"{key_prefix}_arch_{label}",
    )


def inspect(label, arch, path, image, truth, device, smoke, column):
    out = outputs(smoke)
    report = out / "metrics" / f"{path.stem}_evaluation.json"
    threshold = read_json(report)["threshold"] if report.exists() else 0.25
    nms_default = MODELS[arch]["nms"]
    if label.startswith("SSD300 · historical run"):
        threshold = read_json(path.with_name("test.json"))["validation_threshold_selection"][
            "score_threshold"
        ]
        nms_default = 0.60
    with column:
        st.subheader(f"{label} · [{arch}]")
        confidence = st.slider("Confidence", 0.001, 1.0, float(threshold), 0.001, key=label + "conf")
        nms = st.slider("NMS IoU", 0.01, 1.0, float(nms_default), 0.01, key=label + "nms")
        try:
            detector, lock = load(arch, str(path), path.stat().st_mtime_ns, device, smoke)
        except Exception as exc:
            st.error(f"Failed to load `{path.name}` as `{arch}`: {exc}")
            return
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
                "class": CLASSES[label_id - 1],
                "confidence": score,
                **dict(zip(("x1", "y1", "x2", "y2"), box)),
            }
            for label_id, score, box in zip(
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
    has_full = any((outputs(False) / "checkpoints").glob("*.pt*")) or any(ROOT.glob("*.pt*"))
    has_smoke = any((outputs(True) / "checkpoints").glob("*.pt*"))
    smoke = "--smoke-test" in sys.argv or (not have_archive and not has_full and has_smoke)
    out = outputs(smoke)

    st.title("Steel defect inspection")
    if smoke:
        st.caption("Smoke-test checkpoints · one training epoch")

    files = discover_all_checkpoints(out, smoke, have_archive, archived)

    # Sidebar: Optional file uploader for any external .pt or .pth file
    st.sidebar.subheader("Checkpoint weights")
    uploaded_ckpt = st.sidebar.file_uploader("Upload .pt or .pth file", type=["pt", "pth"])
    if uploaded_ckpt is not None:
        cache_dir = out / ".uploaded_checkpoints"
        cache_dir.mkdir(parents=True, exist_ok=True)
        temp_path = cache_dir / uploaded_ckpt.name
        if not temp_path.exists() or temp_path.stat().st_size != uploaded_ckpt.size:
            temp_path.write_bytes(uploaded_ckpt.getvalue())
        upload_label = f"Uploaded · {uploaded_ckpt.name}"
        files[upload_label] = temp_path

    if not files:
        st.info(
            "No `.pt` or `.pth` files found in `outputs/checkpoints/` or root. "
            "Train a model or upload a checkpoint file in the sidebar."
        )
        return

    default_idx = list(files).index(f"Uploaded · {uploaded_ckpt.name}") if uploaded_ckpt else 0
    chosen_label = st.sidebar.selectbox("Checkpoint file", list(files), index=default_idx)
    chosen_arch = resolve_architecture(chosen_label, files[chosen_label], "primary")
    selections = [(chosen_label, chosen_arch, files[chosen_label])]

    if len(files) > 1 and st.sidebar.checkbox("Compare two checkpoints"):
        other_labels = [lbl for lbl in files if lbl != chosen_label]
        comp_label = st.sidebar.selectbox("Second checkpoint file", other_labels)
        comp_arch = resolve_architecture(comp_label, files[comp_label], "secondary")
        selections.append((comp_label, comp_arch, files[comp_label]))

    # Sidebar: Device selection with clear CUDA diagnostic
    has_cuda = torch.cuda.is_available()
    device = st.sidebar.selectbox("Device", ["cuda", "cpu"] if has_cuda else ["cpu"], index=0)
    if has_cuda:
        st.sidebar.caption(f"GPU active: {torch.cuda.get_device_name(0)}")
    else:
        st.sidebar.warning(
            f"PyTorch (`{torch.__version__}`) cannot see CUDA (`cuda_available=False`)."
        )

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
        examples = {}
        for idx, im in enumerate(ds.images):
            for a in ds.boxes[im["id"]]:
                examples.setdefault(CLASSES[a["category_id"] - 1], idx)
        selected = st.selectbox("Test example", list(examples))
        idx = examples[selected]
        image = ds.pixels(idx)
        if st.checkbox("Show ground truth"):
            truth = ds.boxes[ds.images[idx]["id"]]

    for (label, arch, path), column in zip(selections, st.columns(len(selections))):
        inspect(label, arch, path, image, truth, device, smoke, column)


if __name__ == "__main__":
    main()
