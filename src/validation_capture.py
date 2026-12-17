"""Capture YOLOv8s candidate survival on the canonical validation split."""

import argparse
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from evaluation.metrics import AP_SCORE_FLOOR, MAX_DETECTIONS
from src.artifacts import atomic_writer, read_json, sha256_path, write_json
from src.config import CLASSES, DATA, MODELS
from src.samples import Samples, split_hash

ULTRALYTICS_VERSION = "8.3.221"


def validation_samples():
    samples = Samples("val", False)
    manifest = read_json(samples.root / "splits.json")
    expected = {item["id"]: item for item in manifest["images"] if item["split"] == "validation"}
    if set(expected) != {item["id"] for item in samples.images} or len(expected) != len(samples):
        raise ValueError("Validation export IDs differ from the prepared manifest")
    for item in samples.images:
        image_id = item["id"]
        if item["file_name"] != f"yolo/images/val/{image_id}.jpg" or any(
            item[key] != expected[image_id][key] for key in ("width", "height")
        ):
            raise ValueError(f"Invalid validation export path or size for image {image_id}")
    if [(cat["id"], cat["name"]) for cat in samples.coco["categories"]] != list(enumerate(CLASSES, 1)):
        raise ValueError("Validation categories differ from the benchmark category map")
    return samples


def original_xyxy(boxes_xywh, input_shape, original_shape):
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy

    return scale_boxes(input_shape, xywh2xyxy(boxes_xywh), original_shape)


def capture(checkpoint, destination, device):
    import torch

    from evaluation.runner import collect_detections
    from src.benchmark_efficiency import cpu_name
    from src.detectors import Detector, setup

    if version("ultralytics") != ULTRALYTICS_VERSION:
        raise RuntimeError(f"Candidate capture requires ultralytics=={ULTRALYTICS_VERSION}")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    samples = validation_samples()
    checkpoint_hash = sha256_path(checkpoint)
    destination.mkdir(parents=True, exist_ok=False)
    os.environ["YOLO_CONFIG_DIR"] = str(destination / ".ultralytics")
    os.environ["MPLCONFIGDIR"] = str(destination / ".matplotlib")
    os.environ["YOLO_OFFLINE"] = "true"
    setup()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from ultralytics.models.yolo.detect import DetectionPredictor
    from ultralytics.utils import nms

    detector = Detector.load("yolov8s", checkpoint, device)
    if list(detector.model.names.values()) != CLASSES or list(detector.model.names) != list(
        range(len(CLASSES))
    ):
        raise ValueError("Checkpoint class IDs or order differ from the benchmark")
    candidate_dir = destination / "candidates"
    iterator = iter(samples.images)
    feature_maps = {}

    def head_inputs(module, args):
        feature_maps.clear()
        for stride, features in zip(module.stride, args[0], strict=True):
            feature_maps[f"rms_stride_{int(stride)}"] = (
                features[0].float().square().mean(0).sqrt().cpu().numpy()
            )

    class CapturePredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            image = next(iterator)
            raw = preds[0] if isinstance(preds, (tuple, list)) else preds
            if (
                raw.ndim != 3
                or len(raw) != 1
                or raw.shape[1] != len(CLASSES) + 4
                or raw.shape[2] >= 30000
                or self.model.end2end
            ):
                raise ValueError(f"Expected a YOLOv8 dense head at batch one, got {raw.shape}")
            decoded = raw[0].T.detach().clone()
            uncapped, indices = nms.non_max_suppression(
                raw.clone(), self.args.conf, self.args.iou, max_det=raw.shape[2], return_idxs=True
            )
            standard = super().postprocess(preds, img, orig_imgs, **kwargs)
            shape = (image["height"], image["width"])
            if orig_imgs[0].shape[:2] != shape:
                raise ValueError(f"Original image dimensions differ for ID {image['id']}")
            boxes = original_xyxy(decoded[:, :4], img.shape[2:], shape)
            kept = indices[0].reshape(-1).long()
            final = kept[:MAX_DETECTIONS]
            expected = torch.cat((boxes[final], uncapped[0][:MAX_DETECTIONS, 4:]), dim=1)
            torch.testing.assert_close(standard[0].boxes.data, expected, rtol=0, atol=0)
            if sum(level.size for level in feature_maps.values()) != len(decoded):
                raise ValueError("Detection-head feature maps do not match the decoded candidate count")
            with atomic_writer(candidate_dir / f"{image['id']}.npz") as stream:
                np.savez_compressed(
                    stream,
                    input_shape=img.shape[2:],
                    input_xywh=decoded[:, :4].cpu().numpy(),
                    original_xyxy=boxes.cpu().numpy(),
                    class_scores=decoded[:, 4:].cpu().numpy(),
                    nms_indices=kept.cpu().numpy(),
                    final_indices=final.cpu().numpy(),
                    **feature_maps,
                )
            return standard

    # Build the predictor with the normal adapter arguments, then use the benchmark's export path.
    model = detector.model
    model.predictor = CapturePredictor(
        overrides={
            **model.overrides,
            "task": "detect",
            "mode": "predict",
            "device": torch.device(device),
            "imgsz": MODELS["yolov8s"]["imgsz"],
            "conf": AP_SCORE_FLOOR,
            "iou": detector.nms,
            "max_det": MAX_DETECTIONS,
            "half": False,
            "save": False,
            "verbose": False,
        },
        _callbacks=model.callbacks,
    )
    hook = model.model.model[-1].register_forward_pre_hook(head_inputs)
    try:
        model.predictor.setup_model(model=model.model, verbose=False)
        records = collect_detections(detector, samples, batch_size=1)
    finally:
        hook.remove()
    write_json(destination / "yolov8s_val_preds.json", records)
    write_json(
        destination / "capture.json",
        {
            "split": "val",
            "split_sha256": split_hash(False),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_hash,
            "image_ids": [image["id"] for image in samples.images],
            "categories": CLASSES,
            "image_size": MODELS["yolov8s"]["imgsz"],
            "batch_size": 1,
            "ap_score_floor": AP_SCORE_FLOOR,
            "nms_iou": detector.nms,
            "max_detections": MAX_DETECTIONS,
            "precision": "float32",
            "device": device,
            "cpu": cpu_name(),
            "threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(torch.device(device))
            if torch.device(device).type == "cuda"
            else None,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "seed": DATA["training_seed"],
            "versions": {
                name: version(name)
                for name in ("torch", "torchvision", "ultralytics", "numpy", "pycocotools")
            },
            "exact_native_postprocess_parity_images": len(samples),
        },
    )
    print(
        f"Captured {len(samples)} validation images and exported {len(records)} detections to {destination}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    capture(args.checkpoint, args.output, args.device)
