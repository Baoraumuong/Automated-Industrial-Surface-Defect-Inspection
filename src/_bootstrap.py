"""Put the project on the import path for direct script entry points."""

import sys
from pathlib import Path


def add_project_root() -> None:
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
