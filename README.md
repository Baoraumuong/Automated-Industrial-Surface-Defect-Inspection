# Automated Industrial Surface Defect Inspection

This repository implements the proposal’s Torchvision SSD300 VGG16 baseline and a shared NEU-DET evaluation protocol. The evaluator also accepts saved COCO predictions from other detectors.

## Setup

Use Python 3.11. Install the CPU wheels first for a CPU-only environment. For CUDA, install the same PyTorch and Torchvision versions from the wheel index for your host before installing the remaining dependencies. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v271)

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Freeze the dataset

```sh
python dataset/data.py
python -m dataset.neu_det
```

The first command downloads the Kaggle archive if needed and applies the existing cleanup. The second treats the archive’s train and validation folders as source partitions. It audits file pairing, image dimensions, labels, and boxes, then exports the frozen `manifest.json` and three `*.coco.json` files under `dataset/benchmark/`. Keep the manifest used by your runs. The commands verify existing exports before reusing them.

The current cleaned archive produces 1,799 grayscale images at 200 × 200 and 4,183 boxes. The project split uses seed 2026, approximately 70/15/15 proportions, and group-aware stratification by image-level class incidence from the annotations. It deduplicates decoded images by pixel hash and conservatively groups 26 candidate pairs with thumbnail correlation of at least 0.98. Review the candidate pairs in the manifest. Supply a reviewed grouping or available acquisition metadata with `--groups groups.json`, a map from cleaned-root-relative image paths to group names. Acquisition metadata is absent from the current archive, so the split’s ability to represent independent production sources is unverified.

| Split | Images | Boxes |
| --- | ---: | ---: |
| Train | 1,259 | 2,947 |
| Validation | 270 | 604 |
| Test | 270 | 632 |

Canonical class IDs 1–6 are `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`. ID 0 is reserved for SSD background. One-based inclusive VOC indices are converted to original-image pixel edges by subtracting one from each minimum. All annotated instances, including VOC `difficult` boxes, are evaluated. Image and annotation hashes, split membership, and per-class counts are stored in the manifest.

## Train SSD-VGG16

```sh
python main.py train --seed 42 --lr 0.001 --checkpoint runs/ssd-42-lr001.pt --output runs/ssd-42-lr001.train.json
```

Training starts with `SSD300_VGG16_Weights.COCO_V1` and a fresh seven-class classification head. SSD performs its native normalization and 300 × 300 resize. Defaults are 100 epochs, SGD with momentum 0.9 and weight decay 0.0005, three epochs of linear warmup from one tenth of the chosen LR, cosine decay, and independent horizontal and vertical flips at probability 0.5. CUDA training uses AMP by default. The physical batch defaults to 4 and accumulates gradients to target 16 images per update. Native SSD normalizes each minibatch loss by its matched anchors, so physical batch size can affect results. The runner saves the checkpoint with the highest validation mAP@0.5:0.95, keeping the earlier epoch on ties.

Repeat the seed 42 run with `--lr 0.003` and `--lr 0.01` using new checkpoint paths. Select the LR with the highest validation mAP@0.5:0.95, breaking ties with the smaller LR. Use that LR for seeds 43 and 44. Keep all settings fixed before evaluating the retained checkpoints on the test split. Use `--no-pretrained` for an offline smoke run.

## Evaluate accuracy and speed

```sh
python main.py evaluate --checkpoint runs/ssd-42-lr001.pt --output runs/ssd-42.test.json
python main.py benchmark --checkpoint runs/ssd-42-lr001.pt --devices cpu cuda --output runs/ssd-42.timing.json
python main.py summarize runs/ssd-42.test.json runs/ssd-43.test.json runs/ssd-44.test.json --output runs/ssd.summary.json
```

The accuracy report gives overall and per-class COCO box AP at IoU 0.50 and 0.50–0.95, as percentages. It uses `pycocotools==2.0.11`, a score floor of 0.001, and at most 100 detections across classes per image. SSD uses native class-aware NMS at IoU 0.60 and retains up to 400 candidates per foreground class before NMS.

For each checkpoint, the runner selects one confidence threshold across classes by maximizing micro F1 on validation over 0.001 and 0.05–0.95 in 0.05 steps. Ties favor the lower threshold. It computes test precision, recall, and F1 with class-aware, one-to-one matching at IoU 0.50. The report includes error counts and operating-point accuracy at the benchmark’s 0.25 threshold. The seed summary reports means and sample standard deviations.

The current dataset contains annotated defect images. Estimating production false-alarm rates requires a separate set of verified defect-free samples.

Timing defaults to batch-one FP32 native inference with four CPU threads, 50 warmup images, and five repetitions of 500 images on each available device. GPU timing synchronizes CUDA around each inference. Pipeline timing starts from a decoded grayscale array and ends with host detections. Prepared-tensor timing starts from the normalized, resized tensor on the target device and includes native postprocessing and box rescaling. The report records pipeline FPS, median and p95 latency, repeat variability, parameter count, checkpoint bytes, peak allocated GPU memory, hardware, software, and candidate limits. Omit `--devices` to run only the available device types, or use `--split validation` for preliminary timing.

## Add another detector

Export two prediction JSON arrays, one for validation and one for test, with `image_id`, `category_id`, `bbox` in original-image `[x, y, width, height]` coordinates, and `score`. Use the detector’s native inference. Apply class-aware NMS at IoU 0.60 for detectors that use NMS, and preserve the native NMS-free inference path for YOLOv10. Evaluate those arrays with the same COCO AP and validation threshold selection.

```sh
python main.py evaluate-coco --validation-annotations dataset/benchmark/validation.coco.json --validation-predictions runs/model.val-predictions.json --test-annotations dataset/benchmark/test.coco.json --test-predictions runs/model.test-predictions.json --output runs/model.test.json
```

For in-process evaluation, implement `DetectionAdapter.predict()` in `evaluation/runner.py`. To use the timing harness, also implement `RuntimeAdapter` in `evaluation/runtime.py` with the detector’s own prepared-tensor path.
