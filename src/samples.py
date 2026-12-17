"""Read prepared NEU-DET images and detection targets."""

from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from src.artifacts import read_json, sha256_path
from src.config import processed


def split_hash(smoke: bool) -> str:
    return sha256_path(processed(smoke) / "splits.json")


def grayscale_to_rgb_tensor(image: np.ndarray) -> torch.Tensor:
    """Replicate a decoded uint8 grayscale image into a float32 CHW tensor."""
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected a nonempty 2D uint8 grayscale image.")
    rgb = np.repeat(image[None, :, :], 3, axis=0)
    return torch.from_numpy(rgb).to(dtype=torch.float32).div_(255)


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
