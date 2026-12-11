"""Batch-one FP32 benchmarking for native detector adapters."""

from importlib.metadata import version
import os
import platform
from statistics import mean, median, stdev
from time import perf_counter
from typing import Protocol

import numpy as np
import psutil
import torch

from .runner import DetectionAdapter


class RuntimeAdapter(DetectionAdapter, Protocol):
    device: torch.device
    model: torch.nn.Module
    candidate_limits: dict

    def prepare(self, image: np.ndarray): ...

    def predict_prepared(self, prepared): ...


def _cpu_name():
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as cpu_info:
                for line in cpu_info:
                    key, _, value = line.partition(":")
                    if key.strip() == "model name":
                        return value.strip()
        if platform.system() == "Windows":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware_info(device, cpu_threads):
    return {
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_threads": cpu_threads,
        "ram_bytes": psutil.virtual_memory().total,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": version("torchvision"),
        "numpy": np.__version__,
        "pillow": version("Pillow"),
        "pycocotools": version("pycocotools"),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


def _timing_pass(images, runs, predict, synchronize, prepare):
    durations = []
    for index in range(runs):
        image = images[index % len(images)]
        prepared = image if prepare is None else prepare(image)
        synchronize()
        started = perf_counter()
        predict(prepared)
        synchronize()
        durations.append(perf_counter() - started)

    elapsed = sum(durations)
    return {
        "elapsed_seconds": elapsed,
        "fps": runs / elapsed,
        "median_latency_ms": 1_000 * median(durations),
        "p95_latency_ms": 1_000 * float(np.percentile(durations, 95)),
    }


def _timing_summary(repeats):
    summary = {"repeats": repeats}
    for metric in ("fps", "median_latency_ms", "p95_latency_ms"):
        values = [repeat[metric] for repeat in repeats]
        summary[metric] = {"mean": mean(values), "std": stdev(values) if len(values) > 1 else None}
    return summary


@torch.inference_mode()
def benchmark_runtime(
    adapter: RuntimeAdapter, images, *, warmup: int = 50, runs: int = 500, repeats: int = 5, cpu_threads: int = 4
):
    """Time from decoded grayscale and, separately, from on-device input tensors."""
    if not len(images) or warmup < 0 or min(runs, repeats, cpu_threads) < 1:
        raise ValueError("Benchmark needs images and positive runs, repetitions, and CPU threads")

    device = torch.device(adapter.device)
    adapter.model.eval().float()

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def predict_image(image):
        return adapter.predict([image])

    old_threads = torch.get_num_threads()
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    old_matmul_precision = torch.get_float32_matmul_precision()
    torch.set_num_threads(cpu_threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        pipeline, prepared_tensor = [], []
        for _ in range(repeats):
            for index in range(warmup):
                predict_image(images[index % len(images)])
            synchronize()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            result = _timing_pass(images, runs, predict_image, synchronize, prepare=None)
            if device.type == "cuda":
                result["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated(device)
            pipeline.append(result)

            for index in range(warmup):
                adapter.predict_prepared(adapter.prepare(images[index % len(images)]))
            prepared_tensor.append(_timing_pass(images, runs, adapter.predict_prepared, synchronize, adapter.prepare))

        return {
            "device": str(device),
            "hardware": hardware_info(device, cpu_threads),
            "candidate_limits": adapter.candidate_limits,
            "peak_gpu_memory_bytes": max((repeat.get("peak_gpu_memory_bytes", 0) for repeat in pipeline)) or None,
            "pipeline": _timing_summary(pipeline),
            "prepared_tensor": _timing_summary(prepared_tensor),
        }
    finally:
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        torch.set_float32_matmul_precision(old_matmul_precision)
        torch.set_num_threads(old_threads)
