"""Dataset and transforms shared by training, evaluation and the demo."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from model.birdcrop import crop

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transform(size: int) -> T.Compose:
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=(0.4, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform(size: int) -> T.Compose:
    return T.Compose(
        [
            T.Resize(int(size * 1.14)),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class BirdPhotos(Dataset):
    def __init__(self, frame: pd.DataFrame, images_dir: Path, class_index: dict[int, int], transform, boxes=None):
        """boxes: optional {photo_id: (x0, y0, x1, y1, score)}; photos with a box are cropped to the bird."""
        self.paths = [images_dir / p for p in frame["path"]]
        self.labels = [class_index[t] for t in frame["taxon_id"]]
        self.boxes = [boxes.get(i) for i in frame["photo_id"]] if boxes else [None] * len(frame)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[i]) as im:
            image = crop(im.convert("RGB"), self.boxes[i])
        return self.transform(image), self.labels[i]


def load_boxes(csv: Path) -> dict[int, tuple]:
    df = pd.read_csv(csv).dropna(subset=["score"])
    return {int(r.photo_id): (r.x0, r.y0, r.x1, r.y1, r.score) for r in df.itertuples()}
