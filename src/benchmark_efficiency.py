"""Benchmark decoded-image to host boxes, batch one, on the same real test stream."""

import platform
from time import perf_counter

import numpy as np
import torch

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from evaluation.metrics import TIMING_SCORE_THRESHOLD
from src.artifacts import read_json, write_csv, write_json
from src.config import MODELS, outputs, parser
from src.detectors import Detector, setup
from src.samples import Samples


def cpu_name() -> str:
    from pathlib import Path

    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def benchmark(name: str, smoke: bool) -> dict:
    setup()
    out = outputs(smoke)
    path = out / "checkpoints" / f"{name}.pt"
    samples = Samples("test", smoke)
    images = [samples.pixels(i) for i in range(len(samples))]
    row = {
        "model": name,
        "checkpoint_mb": path.stat().st_size / 1e6,
        "params_m": None,
        "cpu": cpu_name(),
        "cpu_threads": torch.get_num_threads(),
        "gpu": None,
        "peak_vram_mb": None,
    }
    for device in ("cpu", "cuda"):
        for field in ("fps", "p50_ms", "p95_ms", "iterations"):
            row[f"{device}_{field}"] = None
        gpu = device == "cuda"
        if gpu and not torch.cuda.is_available():
            continue
        detector = Detector.load(name, path, device, smoke)
        model = detector.model.model if name.startswith("yolo") else detector.model
        row["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
        detector.score = TIMING_SCORE_THRESHOLD
        warm, repeats = (1, 2) if smoke else ((20, 200) if gpu else (10, 100))
        timings = []
        start = perf_counter()
        for i in range(warm + repeats):
            if not gpu and i == warm:
                # Native YOLO initialization can change the process-wide thread count.
                torch.set_num_threads(row["cpu_threads"])
            if gpu:
                torch.cuda.synchronize()
                if i == warm:
                    torch.cuda.reset_peak_memory_stats()
            before = perf_counter()
            detector.predict([images[i % len(images)]])
            if gpu:
                torch.cuda.synchronize()
            if i >= warm:
                timings.append(perf_counter() - before)
                if not gpu and perf_counter() - start + max(timings) >= 115:
                    break
        row.update(
            {
                f"{device}_fps": len(timings) / sum(timings),
                f"{device}_p50_ms": float(np.percentile(timings, 50) * 1000),
                f"{device}_p95_ms": float(np.percentile(timings, 95) * 1000),
                f"{device}_iterations": len(timings),
            }
        )
        if gpu:
            row.update(
                gpu=torch.cuda.get_device_name(), peak_vram_mb=torch.cuda.max_memory_allocated() / 1e6
            )
        del detector, model
    folder = out / "metrics"
    write_json(folder / f"{name}_efficiency.json", row)
    rows = [
        read_json(folder / f"{m}_efficiency.json")
        for m in MODELS
        if (folder / f"{m}_efficiency.json").exists()
    ]
    write_json(folder / "efficiency_benchmark.json", rows)
    write_csv(folder / "efficiency_benchmark.csv", rows)
    return row


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--model", choices=MODELS)
    args = p.parse_args()
    for name in [args.model] if args.model else MODELS:
        benchmark(name, args.smoke_test)
