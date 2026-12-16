# Automated Industrial Surface Defect Inspection

## 1. Introduction

Visual inspection of hot-rolled steel requires locating and identifying individual defects. An image can contain several instances and several defect classes, so an inspection system needs to report where each defect appears and how confident it is in the classification. This project builds a reproducible object-detection benchmark for that task using NEU-DET.

The benchmark is designed to compare detection accuracy, localization quality, and CPU and GPU inference latency under a common protocol. The SSD300 VGG16 baseline measures per-class detection accuracy, localization errors, and inference speed on a Tesla T4. [Benchmark protocol](README.md) · [Saved test report](runs/ssd-42-lr001-e100/test.json) · [Saved timing report](runs/ssd-42-lr001-e100/timing.json)

## 2. Literature Review

Song and Yan (2013) studied noise-robust recognition of hot-rolled steel surface defects using handcrafted local binary patterns. Their work established the NEU surface-defect dataset as a benchmark for six common defect categories. He et al. (2020) developed the bounding-box detection benchmark NEU-DET and proposed fusing hierarchical convolutional features to identify and localize defects. Together, these studies motivate an evaluation that measures both class recognition and spatial accuracy. [Song and Yan, *Applied Surface Science*](https://doi.org/10.1016/j.apsusc.2013.09.002) · [He et al., *IEEE Transactions on Instrumentation and Measurement*](https://doi.org/10.1109/TIM.2019.2915404) · [Northeastern University dataset documentation](https://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263269/list/index.htm)

Liu et al. (2016) introduced SSD, a one-stage detector that predicts class scores and offsets for default boxes on several feature maps in one forward pass. This design supplies the project's baseline for defects that vary in scale and aspect ratio. Faster R-CNN uses a region proposal network followed by classification and box refinement. RetinaNet addresses foreground–background imbalance with focal loss, while FCOS makes anchor-free predictions at feature-map locations. [SSD](https://arxiv.org/abs/1512.02325) · [Faster R-CNN](https://arxiv.org/abs/1506.01497) · [RetinaNet](https://arxiv.org/abs/1708.02002) · [FCOS](https://arxiv.org/abs/1904.01355)

The planned YOLOv8n and YOLOv8s comparison varies capacity within one anchor-free model family. YOLOv10n adds an inference path without non-maximum suppression. Huang et al. (2017) showed that detector speed and accuracy depend on factors such as backbone, image resolution, and execution environment. This motivates evaluating all detectors on the same frozen images with a common metric implementation and consistent timing conditions. [YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8) · [YOLOv10](https://arxiv.org/abs/2405.14458) · [Huang et al., *CVPR*](https://arxiv.org/abs/1611.10012)

## 3. Data Processing and Analysis

### 3.1 Archive audit and cleaning

The Kaggle archive supplied 1,800 JPEG images at 200 × 200 pixels, with 4,189 bounding-box records in Pascal VOC XML. The EDA found that the JPEGs decode as RGB with three identical channels, so the detector treats the source as grayscale. The cleaning script pairs images and annotations by filename stem, recovers the XML for `crazing_240.jpg` from the source validation folder, and standardizes the image filenames declared in XML. It retains `patches_101.jpg` and its annotation from a byte-identical image pair whose XML box coordinates differ, removes `patches_105.jpg` and its three boxes, and removes three repeated XML object records. The cleaned dataset contains **1,799 images and 4,183 boxes**. [Kaggle archive](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) · [EDA notebook](dataset/eda_neu_det.ipynb) · [Cleaning script](dataset/data.py)

### 3.2 Frozen benchmark split

The split builder validates decoded dimensions, class names, and box bounds. It converts one-based inclusive VOC coordinates to zero-based COCO pixel-edge coordinates using `[xmin - 1, ymin - 1, xmax - xmin + 1, ymax - ymin + 1]`. The export retains VOC `difficult` instances as evaluable ground truth. The image hashes and split assignments are recorded in the manifest. [Split builder](dataset/neu_det.py)

After exact decoded-pixel hashing, all 1,799 cleaned images remained. The split builder grouped 26 candidate near-duplicate pairs using Pearson correlation of at least 0.98 on 32 × 32 grayscale thumbnails. It then assigned whole groups to an approximately 70/15/15 split using seed 2026, balancing image totals and the number of images containing each class. Acquisition IDs were unavailable, so independence by steel strip or production batch remains unverified. [Frozen manifest](dataset/benchmark/manifest.json) · [Split builder](dataset/neu_det.py)

| Project split | Images | Groups | Annotated boxes |
| --- | ---: | ---: | ---: |
| Train | 1,259 | 1,245 | 2,947 |
| Validation | 270 | 267 | 604 |
| Test | 270 | 268 | 632 |
| **Total** | **1,799** | **1,780** | **4,183** |

### 3.3 Descriptive statistics

The cleaned dataset averages 2.33 boxes per image, with a median of two and a range of one to nine. There are 123 images with more than one annotated class. Although the raw folders start with 300 images each, the annotation counts vary substantially. Inclusion has 1,010 boxes, more than twice the 432 pitted-surface boxes. Box geometry also varies across classes. The median pitted-surface box occupies 56.24% of an image, compared with 4.31% for inclusion. These figures describe the frozen dataset and motivate reporting performance by class. [Frozen manifest](dataset/benchmark/manifest.json) · [EDA notebook](dataset/eda_neu_det.ipynb)

| COCO ID | Defect class | Images with class | Train boxes | Validation boxes | Test boxes | Median box area (% of image) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `crazing` | 300 | 482 | 100 | 106 | 21.65 |
| 2 | `inclusion` | 382 | 709 | 145 | 156 | 4.31 |
| 3 | `patches` | 341 | 620 | 122 | 135 | 9.59 |
| 4 | `pitted_surface` | 301 | 303 | 66 | 63 | 56.24 |
| 5 | `rolled-in_scale` | 300 | 439 | 96 | 93 | 12.67 |
| 6 | `scratches` | 300 | 394 | 75 | 79 | 8.00 |

## 4. Problem Formulation (Input and Output)

**Input.** Each sample is a 200 × 200 grayscale image. Its training target is a variable-length list of annotated instances, each with a defect class ID from 1 to 6 and an axis-aligned bounding box. The loader supplies boxes in original-image `[x1, y1, x2, y2]` pixel-edge coordinates.

**Output.** For each image, the detector returns a set of predictions `{(box, class_id, score)}`. Each score is in `[0, 1]` and each box locates one predicted defect in the original image. SSD reserves ID 0 for background during training. For shared evaluation, the exporter writes one COCO record per detection with `image_id`, `category_id`, `bbox` in `[x, y, width, height]` pixels, and `score`. [Dataset loader](dataset/neu_det.py) · [SSD adapter](models/ssd_vgg16.py) · [Prediction exporter](evaluation/runner.py)

## 5. Descriptive Method

### 5.1 Preprocessing and model

The pipeline replicates grayscale into three channels and scales the values to float32 in `[0, 1]`. Torchvision's native SSD transform handles normalization and resizes the input to 300 × 300. During training, horizontal and vertical flips are sampled independently with probability 0.5, and box coordinates are flipped with the image.

SSD300 uses a VGG16 backbone and detection heads on multiple feature maps. The implementation transfers the backbone and class-agnostic box regression head from `SSD300_VGG16_Weights.COCO_V1` and initializes a fresh classification head for six defect classes and background. Training minimizes the sum of SSD classification and box-regression losses. Torchvision uses hard-negative mining for classification and Smooth L1 for regression. At inference, SSD regresses boxes from its default anchors, applies class-aware non-maximum suppression at IoU 0.60, and maps the surviving boxes back to the original image. [Model implementation](models/ssd_vgg16.py) · [Training code](src/train_torchvision.py) · [Torchvision SSD implementation notes](https://pytorch.org/blog/torchvision-ssd-implementation/)

### 5.2 Training and checkpoint selection

| Setting | Recorded SSD run |
| --- | --- |
| Training seed | 42 |
| Epochs | 100 |
| Base learning rate | 0.001 |
| Optimizer | SGD with momentum 0.9 and weight decay 0.0005 |
| Schedule | Three epochs of linear warmup from 10% of the base rate, then cosine decay |
| Physical and target effective batch sizes | 4 and 16 images, using gradient accumulation |
| Training precision and hardware | CUDA automatic mixed precision on a Tesla T4 |
| Checkpoint criterion | Highest validation mAP@0.50:0.95, with the earlier epoch winning ties |

Training uses the frozen training split for gradient updates and evaluates the validation split after each epoch. The code rejects checkpoints whose recorded manifest hash differs from the evaluation manifest. [Training log](runs/ssd-42-lr001-e100/train.json) · [Benchmark entry point](main.py)

## 6. Evaluation

### 6.1 Detection accuracy

Intersection over union (IoU) is the area shared by a predicted box and an annotation divided by their union area. The primary metric, COCO bounding-box mAP@0.50:0.95, averages AP over the six classes and ten IoU thresholds from 0.50 to 0.95 in increments of 0.05. mAP@0.50 uses only the 0.50 IoU threshold. AP uses confidence-ranked predictions with a score floor of 0.001 and at most 100 detections per image across all classes. The evaluator uses `pycocotools` 2.0.11. [COCO detection metrics](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/detection-eval.htm) · [Metric implementation](evaluation/metrics.py)

For thresholded precision, recall, and F1, the evaluator processes predictions in descending confidence and matches each eligible prediction to the available same-class annotation with the highest IoU, provided IoU is at least 0.50. The micro metrics pool true positives, false positives, and missed annotations across classes. The evaluator chooses one confidence threshold by maximizing validation micro F1 over 0.001 and 0.05 through 0.95 in increments of 0.05. Ties favor the lower threshold. The chosen threshold is applied unchanged to test, which is also evaluated at the fixed timing threshold of 0.25. [Evaluation runner](evaluation/runner.py) · [Metric implementation](evaluation/metrics.py)

### 6.2 Runtime protocol

The timing harness measures batch-one FP32 inference at confidence 0.25 with TF32 disabled, four CPU threads, and at most 100 detections per image. For each device and timing path, it cycles through the test set for 50 warm-up inferences and 500 timed inferences per repetition, with five repetitions. Pipeline timing begins with a decoded grayscale image in host memory and includes preprocessing, transfer, inference, postprocessing, and return of host outputs. Prepared-tensor timing begins with normalized, resized input on the device and includes inference and postprocessing. The harness synchronizes CUDA around each timed inference and computes FPS as the number of timed images divided by their total elapsed time. [Runtime harness](evaluation/runtime.py) · [Benchmark protocol](README.md)

## 7. Results

### 7.1 Training and validation

The full training run took **58 min 58 s** on a Tesla T4. Validation mAP@0.50:0.95 peaked at **36.64% at epoch 41**. From epoch 41 to epoch 100, training loss fell from 1.4119 to 0.4238 while validation mAP fell to 33.75%, so retaining epoch 41 preserved the better validation result. The checkpoint contains 24,414,218 model parameters and its file is 97,684,494 bytes. The saved run used Linux, Python 3.13.16, Torch 2.14.1+cu130, Torchvision 0.29.1+cu130, and CUDA 13.0. [Training log](runs/ssd-42-lr001-e100/train.json) · [Saved run details](README.md#ssd300-vgg16-results)

| Epoch | Training loss | Validation mAP@0.50:0.95 (%) |
| ---: | ---: | ---: |
| 1 | 9.6218 | 4.55 |
| 10 | 3.1194 | 30.41 |
| 20 | 2.5347 | 34.60 |
| **41** | **1.4119** | **36.64** |
| 60 | 0.7767 | 33.91 |
| 80 | 0.4822 | 34.13 |
| 100 | 0.4238 | 33.75 |

### 7.2 Held-out test performance

| Defect class | AP@0.50 (%) | AP@0.50:0.95 (%) |
| --- | ---: | ---: |
| Crazing | 45.83 | 16.22 |
| Inclusion | 76.00 | 37.27 |
| Patches | 91.25 | 52.63 |
| Pitted surface | 90.00 | 52.93 |
| Rolled-in scale | 61.37 | 25.00 |
| Scratches | 85.93 | 40.38 |
| **Overall mAP** | **75.06** | **37.41** |

Patches led at IoU 0.50, and pitted surface led when averaged across IoU thresholds. Crazing ranked lowest on both metrics, followed by rolled-in scale. Overall AP fell by 37.7 percentage points when averaged over stricter IoU thresholds, indicating sensitivity to the required box overlap. [Saved test report](runs/ssd-42-lr001-e100/test.json)

| Test operating point at IoU 0.50 | Confidence | Precision (%) | Recall (%) | Micro F1 (%) | True positives | False positives | Missed boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected on validation | 0.30 | 72.86 | 68.83 | 70.79 | 435 | 162 | 197 |
| Fixed timing threshold | 0.25 | 69.97 | 71.52 | 70.74 | 452 | 194 | 180 |

Confidence 0.30 achieved 70.99% micro F1 on validation. At that threshold, 106 of the 162 test false positives (65.4%) had same-class overlap of at least 0.10 but insufficient overlap for a match. The remaining false positives comprised 37 background errors, 15 duplicates, and 4 incorrect classes. Crazing contributed 40 of the localization errors and 57 missed boxes out of 106 annotated crazing instances. Lowering the threshold to 0.25 recovered 17 more true positives and added 32 false positives, leaving F1 close to the validation-selected operating point. [Saved test report](runs/ssd-42-lr001-e100/test.json)

### 7.3 GPU inference timing

The epoch-41 checkpoint was benchmarked on a Tesla T4 in Google Colab using the same 270-image test split as the accuracy evaluation. The timing runtime used an Intel Xeon CPU at 2.00 GHz with two logical cores and four configured PyTorch threads. The software environment was Linux, Python 3.13.18, Torch 2.14.1+cu130, Torchvision 0.29.1+cu130, and CUDA 13.0. SSD retained up to 400 candidates per foreground class before NMS at IoU 0.60. Peak allocated GPU memory during pipeline timing was **141.64 MiB** (148,523,008 bytes). [Saved timing report](runs/ssd-42-lr001-e100/timing.json)

| Tesla T4 timing path | FPS | Median latency (ms) | p95 latency (ms) |
| --- | ---: | ---: | ---: |
| Pipeline | 49.51 ± 0.26 | 20.11 ± 0.05 | 21.32 ± 0.39 |
| Prepared tensor | 51.41 ± 0.23 | 19.37 ± 0.03 | 20.60 ± 0.32 |

Values are the mean ± sample standard deviation across the five repetitions. The pipeline exceeds the proposal's illustrative 30 FPS prototype target on this Colab runtime.

### 7.4 Scope and reproducibility

The measured results establish SSD300 VGG16 performance for one seed and one learning rate on the frozen NEU-DET split. CPU inference timing, learning-rate comparisons, additional seeds, other detector results, and ablations remain pending. The test images all contain annotated defects, so estimating production false alarms on clean steel requires verified defect-free samples. [Benchmark protocol](README.md)

The training, test, and timing logs share manifest SHA-256 `defc17fe217da18190f504d780acb7ac5d1fe16c01a706d518f43c12e12a385d`. With the cleaned images and frozen exports in place, the commands below rerun test accuracy and GPU timing from the repository root. Reproduction uses the Git-ignored run files and dataset exports alongside the source. [Setup and evaluation instructions](README.md) · [Run manifest](runs/ssd-42-lr001-e100/manifest.json)

```sh
python main.py evaluate --device cuda --batch-size 4 --checkpoint runs/ssd-42-lr001-e100/best.pt --output runs/ssd-42-lr001-e100/test-reproduced.json
python main.py benchmark --devices cuda --split test --checkpoint runs/ssd-42-lr001-e100/best.pt --warmup 50 --runs 500 --repeats 5 --cpu-threads 4 --output runs/ssd-42-lr001-e100/timing-reproduced.json
```
