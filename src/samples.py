"""Read prepared NEU-DET images and detection targets."""

from collections import defaultdict
from hashlib import sha256

import numpy as np
from PIL import Image

from src.artifacts import read_json
from src.config import processed


def split_hash(smoke: bool) -> str:
    return sha256((processed(smoke) / "splits.json").read_bytes()).hexdigest()


class Samples:
    def __init__(self, split: str, smoke: bool):
        self.root = processed(smoke)
        self.coco = read_json(self.root / "coco" / f"{split}.json")
        self.images = self.coco["images"]
        self.boxes = defaultdict(list)
        for box in self.coco["annotations"]:
            self.boxes[box["image_id"]].append(box)

    def __len__(self) -> int:
        return len(self.images)

    def pixels(self, index: int) -> np.ndarray:
        with Image.open(self.root / self.images[index]["file_name"]) as im:
            return np.array(im.convert("L"))

    def __getitem__(self, index: int):
        import torch

        image_id = self.images[index]["id"]
        boxes, labels = [], []
        for annotation in self.boxes[image_id]:
            x, y, w, h = annotation["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(annotation["category_id"])
        return self.pixels(index), {
            "image_id": image_id,
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
