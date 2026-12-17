# NEU-DET steel surface defect detection

This project compares Faster R-CNN, RetinaNet, SSD300, YOLOv8s and YOLOv8m on one grouped NEU-DET split. It also tests augmentation, a stride-four P2 detection head and Efficient IoU regression. The Streamlit app displays detections and can compare two models on one image.

The code ZIP includes Python source, configuration, tests and notebooks. The final report is a separate PDF. Datasets, trained weights and archived runs must be supplied separately or produced by training.

## Setup

Use Python 3.11 in a fresh environment and run commands from the project root. For CPU verification, install the pinned packages with the following commands. For the original CUDA 11.8 setup, replace the last path component `cpu` with `cu118`.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic inputs and require no downloaded weights. To prepare the [NEU-DET dataset](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database), place its original `train/` and `validation/` folders in `dataset/raw/NEU-DET/` and run `python src/prepare_data.py`. Alternatively, use `--raw PATH` for a local copy or `--download` to fetch the archive with KaggleHub.

Preparation writes `data/processed/splits.json`, COCO annotations and YOLO images and labels. Run it again after moving the project to refresh the absolute YOLO data path. The grouped split uses seed 2026 and contains 1,259 training images, 270 validation images and 270 test images. The full manifest SHA-256 is `b7551affa06eb9101676af24aedecbd9a1d418f44abbb3ad51f3cc5ddf9ec4da`.

## Quick CPU check

With the raw dataset in place, run a single epoch on 12 training images. Smoke mode uses random initialization and separate directories under `data/processed/smoke/` and `outputs/smoke/`. Its scores only verify the pipeline.

```sh
python src/prepare_data.py --smoke-test
python src/train_torchvision.py --model ssd300 --smoke-test --device cpu
python src/export_predictions.py --model ssd300 --smoke-test --device cpu
python src/evaluate.py --model ssd300 --smoke-test
python src/benchmark_efficiency.py --model ssd300 --smoke-test
python -m streamlit run app.py -- --smoke-test
```

## Demo with trained weights

Place `checkpoints/<model>.pt` and `metrics/<model>_evaluation.json` under `outputs/` or set `NEU_OUTPUTS` to their common parent. For the archived benchmark, use `$env:NEU_OUTPUTS = "$PWD/runs/outputs"` in PowerShell or `export NEU_OUTPUTS="$PWD/runs/outputs"` in Bash.

```sh
python -m streamlit run app.py
```

Upload a grayscale or color image, or prepare the dataset to use the test gallery. The confidence slider starts at the validation-selected threshold when metrics are available. The gallery supports ground-truth overlays. With multiple checkpoints, enable comparison to inspect both outputs side by side.

## Full benchmark

Start from the full prepared split. Use a fresh output directory and keep it across sessions to resume training. The first run downloads COCO weights. The following commands use Bash.

```bash
set -e
export NEU_OUTPUTS="$PWD/outputs"
for model in fasterrcnn retinanet ssd300; do
    python src/train_torchvision.py --model "$model"
done
for model in yolov8s yolov8m; do
    python src/train_yolo.py --model "$model"
done
for model in fasterrcnn retinanet ssd300 yolov8s yolov8m; do
    python src/export_predictions.py --model "$model"
    python src/evaluate.py --model "$model"
done
python src/benchmark_efficiency.py
python src/run_ablation.py
python src/generate_report.py
```

[Model settings](configs/models.yaml) define the input sizes, batches and training limits. The shared evaluator selects the lowest confidence maximizing validation macro F1 on a 0.05 to 0.95 grid with step 0.01. It applies that threshold to test predictions. COCO AP uses a 0.001 score floor and at most 100 detections per image. Timing covers a decoded grayscale image through host-side boxes at batch size one.

The ablation selects a detector using validation mAP and throughput. Use `--top-model yolov8s` to repeat the reported augmentation comparison explicitly. Review `metrics/summary_table.csv`, `metrics/efficiency_benchmark.csv`, `metrics/ablation.csv` and `figures/` under the output directory.

## YOLOv8s validation experiments

Prepare the **full** split and put the original COCO `yolov8s.pt` in `coco/`. The required weight digest is recorded in [the experiment protocol](src/overnight_protocol.py). The following commands train fresh controls and variants without archived predictions. Full training requires a GPU.

```sh
python -m src.overnight --drive outputs/experiments --run-id loss-01 --mode pair --launch
python -m src.run_p2 --drive outputs/experiments --run-id p2-01 --no-controls --launch
python -m src.run_hybrid --drive outputs/experiments --run-id hybrid-01 --no-controls --launch
```

Omit `--launch` for preflight or smoke checks. Run each P2 or hybrid smoke command twice to test checkpoint recovery. Use a new run ID when changing source, inputs or settings. With `--no-controls`, P2 and hybrid save their own validation predictions and skip historical comparisons.

## Colab and report reproduction

Open notebooks from `notebooks/`. The three YOLOv8s notebooks default to checks only. Set `START_FULL_RUN = True` in the notebook to train. Use `python -m src.package KIND` to create the corresponding upload with the inputs listed below. Pass `--initial PATH` for a different location of the original COCO weights.

| Kind | Notebook | Additional inputs |
| --- | --- | --- |
| `benchmark` | `benchmark.ipynb` | Raw dataset and five separate model archives on Drive |
| `overnight` | `YOLOv8s_overnight.ipynb` | Prepared data, COCO weights and archived baseline checkpoint, history and validation export |
| `p2` | `YOLOv8s_P2.ipynb` | Prepared data, COCO weights and archived baseline history and validation export |
| `hybrid` | `YOLOv8s_Hybrid.ipynb` | P2 bundle inputs plus the archived EIoU validation export |

The benchmark notebook expects each `<model>-results.zip` to contain `checkpoints/<model>.pt` and `metrics/<model>_training.json`. The three follow-up bundles use the original `runs/outputs/` baseline archive and verify input hashes. Hybrid also reads `runs/seed42-ciou-eiou-01/E1/val.json`. The notebooks specify the Drive layout.

With the original run folders restored, `python -m report.analysis` regenerates benchmark figures from saved predictions and metrics. It reads `NEU_OUTPUTS` or defaults to `runs/outputs/`. The command `python -m report.variants` verifies the archived runs under `runs/seed42-ciou-eiou-01/`, `runs/seed42-p2-01/p2/` and `runs/hybrid/` and recreates the four-model comparison. These checks reproduce the specific experiments in the report.

## Build the code ZIP

Run `python -m src.package code` to create `neu-det-code.zip`. Use `--output PATH` to select a fresh filename. The code package excludes data, model weights, local environments, training outputs, report assets and nested archives.
