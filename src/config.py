"""Benchmark configuration, paths, and shared command-line options."""

import argparse
import os
from collections.abc import Iterable
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def config(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


DATA = config("dataset")
MODELS = config("models")
CLASSES = DATA["classes"]
VARIANTS = ("baseline", "minimal", "domain")


def processed(smoke: bool) -> Path:
    path = ROOT / DATA["processed"]
    return path / "smoke" if smoke else path


def outputs(smoke: bool) -> Path:
    path = Path(os.environ.get("NEU_OUTPUTS", ROOT / "outputs")).resolve()
    return path / "smoke" if smoke else path


def run_name(model: str, variant: str) -> str:
    return model if variant == "baseline" else f"{model}_{variant}"


def parser(description: str, models: Iterable[str] | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--smoke-test", action="store_true")
    if models:
        p.add_argument("--model", choices=models, required=True)
        p.add_argument("--variant", choices=VARIANTS, default="baseline")
    return p
