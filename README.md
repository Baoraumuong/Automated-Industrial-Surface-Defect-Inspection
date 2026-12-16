# NEU-DET steel defect detection benchmark

Which ready-to-deploy detector gives the best speed–accuracy tradeoff on steel surface defects? This benchmark compares Faster R-CNN ResNet-50 FPN v2, RetinaNet ResNet-50 FPN v2, SSD300 VGG16, YOLOv8s, and YOLOv8m. All five use the same image IDs, annotations, COCO evaluator, and end-to-end timing boundary. Full runs start from COCO weights. The historical SSD experiment and its results are archived below.

The benchmark entry points are [train_torchvision.py](src/train_torchvision.py) for Faster R-CNN, RetinaNet, and SSD300, and [train_yolo.py](src/train_yolo.py) for YOLOv8s and YOLOv8m. The original SSD commands still enter through [main.py](main.py). Both Torchvision trainers use the same [training helpers](src/training.py) for batching, flips, learning-rate scheduling, and checkpoint writes.

## Run on Kaggle or Colab

Use a single T4 or P100 with Internet access for the initial model weights, and open a notebook with the repository in a writable working directory. Run the following Python cell from the repository root. These commands target Python 3.11. If the notebook already imported Torch before installation, restart the kernel before training. [PyTorch wheel installation commands](https://pytorch.org/get-started/previous-versions/#v271)

```python
%pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
%pip install -r requirements.txt
```

Set the output location before running any stages. On **Colab**, mount Drive so the latest epoch survives a runtime reset.

```python
from google.colab import drive
drive.mount("/content/drive")
%env NEU_OUTPUTS=/content/drive/MyDrive/neu-det-capstone/outputs
```

On **Kaggle**, write to the notebook output directory. Save a notebook version with outputs after each model, or enable persistent files for the working directory. To resume from a saved notebook version, attach its output to the new session and restore the directory. The restore cell below locates an attached previous run by its training artifacts.

```python
import os, shutil
from pathlib import Path
out = Path("/kaggle/working/neu-outputs")
os.environ["NEU_OUTPUTS"] = str(out)
prior = next((p for p in Path("/kaggle/input").rglob("neu-outputs") if (p / "checkpoints").is_dir() or (p / "native").is_dir()), None)
if prior and not out.exists():
    shutil.copytree(prior, out)
```

Prepare the data and define the notebook commands. A local checkout containing `data/raw/NEU-DET/` or the original `dataset/raw/NEU-DET/` can run `python src/prepare_data.py` directly. The hosted example finds an attached NEU-DET dataset or downloads it to the KaggleHub cache. Run the preparation cell again after moving the repository so the YOLO YAML points at the current workspace.

```python
import os, subprocess, sys
from pathlib import Path

def run(script, *args):
    subprocess.run([sys.executable, "src/" + script + ".py", *map(str, args)], check=True)

root = next((p for p in [Path("data/raw/NEU-DET"), Path("dataset/raw/NEU-DET"), Path("dataset/cleaned"),
             *Path("/kaggle/input").glob("**/NEU-DET")] if (p / "train/images").is_dir()), None)
if root is None:
    import kagglehub
    root = Path(kagglehub.dataset_download("kaustubhdikshit/neu-surface-defect-database")) / "NEU-DET"

run("prepare_data", "--raw", root)
run("prepare_data", "--raw", root, "--smoke-test")

models = ["fasterrcnn", "retinanet", "ssd300", "yolov8s", "yolov8m"]
def benchmark_model(name, *flags):
    trainer = "train_yolo" if name.startswith("yolo") else "train_torchvision"
    run(trainer, "--model", name, *flags)
    for stage in ("export_predictions", "evaluate", "benchmark_efficiency"):
        run(stage, "--model", name, *flags)
```

First verify the pipeline on 12 training, six validation, and six test images. Smoke mode uses one epoch, batch two, random initialization, and 320-pixel inputs except for SSD300. It uses one warmup and two measured inferences per device and writes under `outputs/smoke/` (or `$NEU_OUTPUTS/smoke/`). Its scores and timings are for verification only.

```python
for name in models:
    benchmark_model(name, "--smoke-test")
run("run_ablation", "--smoke-test")
run("generate_report", "--smoke-test")
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], check=True)
```

For the full experiment, each call can run in a separate notebook session. Repeating the same training command resumes from the latest saved epoch. Keep both `checkpoints/` and `native/` on persistent storage, together with `metrics/`. The ablation reuses the trained baseline and its realized epoch count. To choose a specific model, add, for example, `"--top-model", "ssd300"` to the ablation call.

```python
for name in models:
    benchmark_model(name)
run("benchmark_efficiency")  # Measure all five on the same CPU and GPU in one session.
run("run_ablation")
run("generate_report")
```

## Training and evaluation protocol

| Model | Native input | Batch | Maximum epochs | Optimizer and validation patience |
| --- | --- | ---: | ---: | --- |
| Faster R-CNN v2 | Short edge 800, long edge capped at 1333 | 2 | 26 | SGD, LR 0.005, patience 8 |
| RetinaNet v2 | Short edge 800, long edge capped at 1333 | 2 | 32 | SGD, LR 0.0025, patience 10 |
| SSD300 | 300 × 300 | 4 | 70 | SGD, LR 0.001, patience 15 |
| YOLOv8s | 640 × 640 | 8 | 80 | Native auto optimizer, patience 20 |
| YOLOv8m | 640 × 640 | 4 | 80 | Native auto optimizer, patience 20 |

The grouped 70/15/15 split uses seed 2026 and reproduces the existing split. The cleaned export contains 1,799 unique images and 4,183 boxes. Preparation verifies decoded-pixel uniqueness, duplicate-group isolation, and per-split COCO/YOLO box counts. Acquisition IDs are unavailable, so the audit establishes separation at the image and identified duplicate-group level. COCO uses defect IDs 1–6 and original-image pixel-edge XYWH boxes. YOLO uses IDs 0–5 and normalized center coordinates. [Dataset settings](configs/dataset.yaml)

Training uses seed 42. Torchvision receives three replicated grayscale channels in [0, 1], applies native resizing and normalization, and uses independent 50% horizontal and vertical flips. SGD uses momentum 0.9, weight decay 0.0005, a three-epoch linear warmup from 0.1× LR, cosine decay, AMP on CUDA, and gradient norm clipping at 10. The highest validation COCO mAP@0.50–0.95 selects the checkpoint. YOLO uses Ultralytics 8.3.221, RAM caching, native augmentation and scheduling, CUDA AMP, and disables mosaic for the final ten epochs. Native training arguments and curves are saved under `native/<model>/`. YOLO selects its native best checkpoint during training. The reported comparison evaluates every retained checkpoint with pycocotools. [Model settings](configs/models.yaml)

* **Accuracy.** Export runs native inference on val and test at confidence 0.001, with at most 100 detections per image. Final class-aware NMS IoU is 0.50 for Faster R-CNN and RetinaNet, 0.45 for SSD, and 0.70 for YOLO. The common evaluator reports overall and per-class AP at IoU 0.50 and across 0.50–0.95. It selects the smallest validation threshold maximizing six-class macro-F1 over 0.05–0.95 in steps of 0.01. Test precision, recall, and F1 use that frozen threshold and class-aware one-to-one matching at IoU 0.50. Scores are percentages.
* **Speed.** Batch-one FP32 timing starts with a decoded grayscale array and ends with host-side boxes, labels, and scores. All models use confidence 0.25. CUDA uses 20 warmups and 200 synchronized samples. CPU uses 10 warmups and up to 100 samples, stopping early near the two-minute budget. The CSV records the actual sample count and CPU threads. FPS is the reciprocal of mean latency. File sizes and allocated memory use decimal MB.
* **Ablation.** Selection uses the highest validation mAP on the validation-AP/throughput Pareto frontier. GPU throughput is preferred when available for every candidate, with CPU throughput as the fallback and tie-breaker within the chosen device. Test AP stays held out for reporting. The minimal condition uses no augmentation for Torchvision and flips only for YOLO. The domain condition uses both flips and mild grayscale contrast and brightness factors in [0.9, 1.1]. All three conditions share the split, seed, resolution, optimizer schedule, and number of training epochs.
* **Artifacts.** Best weights are in `checkpoints/<model>.pt`. Val/test COCO records are in `predictions/`. The threshold and per-class results are in `metrics/<model>_evaluation.json`. Use `metrics/summary_table.md`, `metrics/summary_table.csv`, and `metrics/ablation.csv` for the comparison and per-class deltas. The CPU/GPU Pareto plots, two AP heatmaps, training curves, ablation chart, and truth/prediction grid are in `figures/`.

## Local CPU demo

Run these commands from the repository root in a Python 3.11 environment. Copy the trained `checkpoints/` and `metrics/` directories under `outputs/`, or set `NEU_OUTPUTS` to their common parent. Preparing the test set enables the built-in gallery. Uploaded images also work without a local dataset.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose a checkpoint and upload an image or select a gallery example. The confidence slider starts at its validation-selected threshold. The NMS slider controls the final suppression stage. Compare mode runs both detectors on the same image. This checkout can also demonstrate the saved historical SSD run while full benchmark weights are pending. The demo uses that run's original confidence and NMS settings. To open verification checkpoints, run `python -m streamlit run app.py -- --smoke-test`.

<details>
<summary>Historical SSD benchmark, protocol, and saved results</summary>


Compare object detectors on the same frozen NEU-DET split using a shared training budget, inference protocol, and evaluator. This repository provides SSD300 VGG16 training and accepts COCO predictions from the other detectors. See the [saved SSD run](#ssd300-vgg16-results) for the baseline results.

## 1. Set up the environment and data

Run the commands from the repository root. Use Python 3.11 and the versions in [requirements.txt](requirements.txt). The example installs CPU wheels. For CUDA, replace the wheel index with one that supports your host and keep Torch 2.7.1 and Torchvision 0.22.1. [PyTorch 2.7.1 installation instructions](https://pytorch.org/get-started/previous-versions/#v271)

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python dataset/data.py
python -m dataset.neu_det
```

The data script downloads and cleans the Kaggle NEU-DET archive `kaustubhdikshit/neu-surface-defect-database`. The split script writes `manifest.json` and `{train,validation,test}.coco.json` to `dataset/benchmark/` and checks existing exports before reuse. Use these exact files for every detector and confirm that the printed manifest SHA-256 matches this value.

```text
defc17fe217da18190f504d780acb7ac5d1fe16c01a706d518f43c12e12a385d
```

| Project split | Images | Boxes |
| --- | ---: | ---: |
| Train | 1,259 | 2,947 |
| Validation | 270 | 604 |
| Test | 270 | 632 |
| Total | 1,799 | 4,183 |

The 200 × 200 grayscale images are grouped and stratified by image-level class incidence into approximately 70/15/15 splits using split seed 2026. The archive's train and validation folders are source partitions. The split script audits decoded pixel hashes and groups 26 candidate near-duplicate pairs using 32 × 32 thumbnail correlation of at least 0.98. Source independence remains unverified because acquisition IDs are unavailable. If your manifest hash differs, use the team's frozen exports and matching cleaned dataset.

Use the manifest image IDs and canonical categories throughout.

| COCO ID | Defect class |
| ---: | --- |
| 1 | `crazing` |
| 2 | `inclusion` |
| 3 | `patches` |
| 4 | `pitted_surface` |
| 5 | `rolled-in_scale` |
| 6 | `scratches` |

Use IDs 1–6 for defects in Torchvision targets. SSD and Faster R-CNN reserve ID 0 for background. Map zero-based YOLO class indices back to COCO IDs 1–6 when exporting predictions. The exported annotations convert one-based inclusive Pascal VOC boxes to original-image COCO pixel coordinates and include VOC `difficult` instances.

## 2. Train every core detector with the same protocol

| Setting | Team configuration |
| --- | --- |
| Training data | Frozen train split for fitting, frozen validation split for model selection |
| Initialization | COCO detection weights with the heads adapted for six defect classes. Record the exact weight ID and framework version. |
| Model input | SSD300 VGG16 at 300 × 300. RetinaNet, FCOS, and Faster R-CNN with ResNet-50 FPN, plus YOLOv8n, YOLOv8s, and YOLOv10n, at 320 × 320. |
| Preprocessing | Replicate grayscale into three channels and apply the detector's native normalization once. Verify the actual tensor shape entering the backbone during training and inference. |
| Epochs | 100 per run. Retain the highest validation COCO mAP@0.50:0.95, with the earlier epoch winning ties. |
| Batch | Target 16 images per update using gradient accumulation as needed. Record the physical batch size and batch normalization policy. |
| Optimizer | SGD with momentum 0.9 and weight decay 0.0005. Use three epochs of linear warmup followed by cosine decay. |
| Augmentation | Training only. Apply horizontal and vertical flips independently with probability 0.5 each and transform boxes accordingly. Disable other augmentations, including mosaic, mixup, random crops, and random multiscale. |
| Precision | Use CUDA AMP for training where stable and record any exception. Use FP32 for accuracy and timing. |

For each detector, run seed 42 at learning rates **0.001, 0.003, and 0.01** with the same settings. Choose the rate with the best validation mAP@0.50:0.95, breaking ties with the smaller rate. Reuse the winning seed-42 checkpoint and train seeds 43 and 44 at that rate. Lock the configuration and retained checkpoints before running test evaluation.

Set the resize to 320 for the three ResNet-50 FPN detectors and verify the transformed shape. For YOLO, pin the Ultralytics version used for the runs and set SGD, the schedule, and the augmentation options explicitly. For checkpoint selection in another detector's training loop, pass the loaded validation COCO annotations and prediction records to `average_precision()` and use its `map_50_95` value. See [evaluation/metrics.py](evaluation/metrics.py).

### SSD300 VGG16 training

The SSD implementation transfers the VGG16 backbone and box regression head from `SSD300_VGG16_Weights.COCO_V1`, initializes a fresh seven-class classification head, and uses the native SSD transform. It warms up from one tenth of the selected learning rate. Keep the physical batch at 4 to reproduce the reference configuration. SSD normalizes its loss by matched anchors within each minibatch, so changing the physical batch can change results even with the same effective batch.

```sh
python main.py train --device cuda --epochs 100 --seed 42 --lr 0.001 --batch-size 4 --effective-batch-size 16 --workers 0 --checkpoint runs/ssd-repro-42-lr001/best.pt --output runs/ssd-repro-42-lr001/train.json
```

Use a fresh checkpoint path for each trial. The CLI uses `dataset/cleaned/` and `dataset/benchmark/manifest.json` by default.

## 3. Run inference and evaluate accuracy

- Use native inference in FP32, with TF32 disabled, at the input size specified above. Use evaluation mode and inference mode. Disable test-time augmentation and ensembles.
- Apply class-aware NMS at IoU **0.60** for detectors with final NMS. Use YOLOv10's native one-to-one, NMS-free inference path. Record candidate limits before final postprocessing, including proposal caps and proposal-stage NMS for Faster R-CNN. SSD keeps up to 400 candidates per foreground class before NMS.
- Rescale boxes to original-image coordinates. Use a confidence floor of **0.001** for validation and test accuracy predictions and keep at most **100 detections per image across all classes**.

The evaluator uses `pycocotools==2.0.11` and reports box AP at IoU 0.50 and 0.50–0.95 overall and by class, as percentages. It selects one confidence threshold per checkpoint by maximizing validation micro F1 over 0.001 and 0.05–0.95 in steps of 0.05. The lower threshold wins ties. On test, it applies that threshold unchanged and computes micro precision, recall, and F1 with class-aware, one-to-one matching at IoU 0.50. The report includes error counts and a second operating point at the fixed timing threshold of 0.25.

Evaluate the saved SSD checkpoint after obtaining the run artifacts listed below.

```sh
python main.py evaluate --device cuda --batch-size 4 --checkpoint runs/ssd-42-lr001-e100/best.pt --output runs/ssd-42-lr001-e100/test-reproduced.json
```

Use `--device cpu` for accuracy evaluation on a CPU-only host and record the device in the run report.

For another detector, export one JSON array for validation and one for test. Each detection contains `image_id`, `category_id`, `bbox` in original-image `[x, y, width, height]` pixels, and a `score` in [0, 1]. Use the corresponding frozen annotation file for each split.

```sh
python main.py evaluate-coco --validation-annotations dataset/benchmark/validation.coco.json --validation-predictions runs/model.val-predictions.json --test-annotations dataset/benchmark/test.coco.json --test-predictions runs/model.test-predictions.json --output runs/model.test.json
```

Report mean and sample standard deviation across the three retained seeds for overall and per-class AP, plus precision, recall, and F1 at both operating points. For SSD, pass the three report paths to `summarize`.

```sh
python main.py summarize runs/ssd-42.test.json runs/ssd-43.test.json runs/ssd-44.test.json --output runs/ssd.summary.json
```

For `evaluate-coco` reports, keep the seed and run configuration alongside the JSON and compute the same statistics from the per-seed results.

NEU-DET contains annotated defect images. Production false-alarm rates require a separate set of verified defect-free samples.

## 4. Benchmark inference speed

Use the same CPU host and GPU for every detector. Use native FP32 inference with TF32 disabled, batch size 1, four CPU threads, a score threshold of 0.25, and at most 100 detections per image across classes. For each timing path and device, warm up with 50 images per repetition, then time 500 inferences by cycling through the test set. Repeat five times and synchronize CUDA around timed inferences.

- **Pipeline timing** starts with decoded grayscale in host memory and includes channel replication, resize and normalization, device transfer, model inference, native postprocessing, and host output. Start the timer after disk decoding and model loading.
- **Prepared-tensor timing** starts with the resized, normalized tensor on the target device and includes inference, native postprocessing, and box rescaling.

```sh
python main.py benchmark --checkpoint runs/ssd-42-lr001-e100/best.pt --devices cpu cuda --split test --warmup 50 --runs 500 --repeats 5 --cpu-threads 4 --output runs/ssd-42-lr001-e100/timing.json
```

Use `--devices cpu` on a CPU-only host. For other detectors, implement `DetectionAdapter.predict()` and `RuntimeAdapter` to use the shared timing harness. See [evaluation/runner.py](evaluation/runner.py) and [evaluation/runtime.py](evaluation/runtime.py).

Share the checkpoint and seed, training settings, manifest hash, training and test JSON, and timing report. Include the software versions, hardware, candidate limits, parameter count, checkpoint size, peak allocated GPU memory, FPS, median and p95 latency, and repeat variability.

## SSD300 VGG16 results

The saved run `ssd-42-lr001-e100` used seed **42**, learning rate **0.001**, and the 100-epoch SSD configuration above. Training took **58 min 58 s** with AMP on a Tesla T4. The retained checkpoint was **epoch 41**, with **36.64% validation mAP@0.50:0.95**. It has **24,414,218 parameters** and the checkpoint file is **97,684,494 bytes**.

The recorded environment was Linux, Python 3.13.16, Torch 2.14.1+cu130, Torchvision 0.29.1+cu130, CUDA 13.0, NumPy 2.4.6, Pillow 11.3.0, and pycocotools 2.0.11. The saved accuracy report used CUDA.

| Test AP on 270 images | AP@0.50 (%) | AP@0.50:0.95 (%) |
| --- | ---: | ---: |
| **Overall mAP** | **75.06** | **37.41** |
| `crazing` | 45.83 | 16.22 |
| `inclusion` | 76.00 | 37.27 |
| `patches` | 91.25 | 52.63 |
| `pitted_surface` | 90.00 | 52.93 |
| `rolled-in_scale` | 61.37 | 25.00 |
| `scratches` | 85.93 | 40.38 |

| Test operating point at IoU 0.50 | Confidence | Precision (%) | Recall (%) | Micro F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| Selected on validation | 0.30 | 72.86 | 68.83 | 70.79 |
| Fixed timing threshold | 0.25 | 69.97 | 71.52 | 70.74 |

The selected threshold reached **70.99%** micro F1 on validation. It yielded 435 true positives, 162 false positives, and 197 missed boxes on test. Localization accounted for 106 of the 162 false positives, and `crazing` had the lowest AP at both IoU ranges.

The run artifacts are `best.pt`, `train.json`, `test.json`, and `manifest.json` under `runs/ssd-42-lr001-e100/`. The run directory is Git-ignored, so share these files alongside the repository. The saved results cover one seed and learning rate. The remaining SSD learning-rate trials, seeds 43 and 44, and full CPU/GPU timing are pending.

</details>
