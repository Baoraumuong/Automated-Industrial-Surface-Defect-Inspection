"""Pareto selection with validation AP for decisions and held-out AP for reporting."""

from src.artifacts import read_json
from src.config import MODELS, outputs


def frontier(rows: list[dict], speed: str, ap: str) -> list[dict]:
    candidates = [r for r in rows if r.get(speed) is not None]
    return sorted(
        [
            r
            for r in candidates
            if not any(
                s[speed] >= r[speed] and s[ap] >= r[ap] and (s[speed] > r[speed] or s[ap] > r[ap])
                for s in candidates
            )
        ],
        key=lambda r: r[speed],
    )


def select_model(smoke: bool, models=None) -> str:
    metrics = outputs(smoke) / "metrics"
    rows = []
    for name in models or MODELS:
        score = read_json(metrics / f"{name}_evaluation.json")["validation"]["map_50_95"]
        rows.append({**read_json(metrics / f"{name}_efficiency.json"), "val_ap": score})
    speed = "cuda_fps" if all(r["cuda_fps"] is not None for r in rows) else "cpu_fps"
    return max(frontier(rows, speed, "val_ap"), key=lambda r: (r["val_ap"], r[speed]))["model"]
