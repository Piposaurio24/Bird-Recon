"""Run the bird detector over every photo and save the best box per photo.

Writes data/processed/boxes.csv: photo_id, x0, y0, x1, y1, score (empty when no bird
was found). Resumable: photos already in the file are skipped.

Usage:
    python src/data/detect_birds.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.birdcrop import find_birds, load_detector  # noqa: E402
from paths import IMAGES_DIR, PROCESSED, SPLITS_CSV  # noqa: E402

BOXES_CSV = PROCESSED / "boxes.csv"
COLUMNS = ["photo_id", "x0", "y0", "x1", "y1", "score"]


class Photos(Dataset):
    def __init__(self, frame):
        self.ids, self.paths = frame["photo_id"].tolist(), frame["path"].tolist()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(IMAGES_DIR / self.paths[i]) as im:
            return self.ids[i], im.convert("RGB")


def as_lists(batch):
    """Keep images as a list: they differ in size. (A named function: Windows workers can't pickle a lambda.)"""
    ids, images = zip(*batch)
    return list(ids), list(images)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    photos = pd.read_csv(SPLITS_CSV)
    done = pd.read_csv(BOXES_CSV) if BOXES_CSV.exists() else pd.DataFrame(columns=COLUMNS)
    todo = photos[~photos["photo_id"].isin(done["photo_id"])]
    print(f"{len(todo)} photos to scan ({len(done)} already done) on {device}", flush=True)

    detector = load_detector(device)
    loader = DataLoader(Photos(todo), batch_size=8, num_workers=2, collate_fn=as_lists)
    rows, n = [], 0
    for ids, images in loader:
        for pid, box in zip(ids, find_birds(detector, images, device)):
            rows.append([pid, *(box if box else [None] * 5)])
        n += len(ids)
        if n % 2000 < 8 or n == len(todo):
            out = pd.concat([done, pd.DataFrame(rows, columns=COLUMNS)])
            out.to_csv(BOXES_CSV, index=False)
            print(f"  {n}/{len(todo)}  birds found in {out['score'].notna().mean():.1%}", flush=True)

    out = pd.concat([done, pd.DataFrame(rows, columns=COLUMNS)])
    out.to_csv(BOXES_CSV, index=False)
    print(f"Done: {len(out)} photos, bird found in {out['score'].notna().mean():.1%} -> {BOXES_CSV}")


if __name__ == "__main__":
    main()
