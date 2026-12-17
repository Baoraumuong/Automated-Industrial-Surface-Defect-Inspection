"""Read and publish benchmark artifacts."""

import csv
import json
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO


def sha256_path(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path: str | Path):
    return json.loads(Path(path).read_bytes())


@contextmanager
def atomic_writer(path: Path) -> Iterator[BinaryIO]:
    """Publish a completed file and clean up after failed writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            yield file
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_bytes(path: Path, content: bytes) -> None:
    with atomic_writer(path) as file:
        file.write(content)


def write_json(path: Path, value) -> None:
    write_bytes(path, (json.dumps(value, allow_nan=False) + "\n").encode())


def write_csv(path: Path, rows: list[dict]) -> None:
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_bytes(path, buf.getvalue().encode())
