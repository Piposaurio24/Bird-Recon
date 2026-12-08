"""Split photos into train / val / test by observation, not by image.

Two photos from the same observation are usually the same bird, same light, same
background. If one lands in train and the other in test, the test score measures
memory, not recognition. So every observation goes wholly into one split, and the
split is done per species so each one keeps the same 70 / 15 / 15 proportions.

It also drops images that can't be opened, so training never trips on a bad file.

Usage:
    python src/data/make_splits.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IMAGES_DIR, PHOTOS_CSV, SPLITS_CSV  # noqa: E402

SEED = 42
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def readable(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def assign_splits(df: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """One split label per row; every observation's photos share a label."""
    rng = np.random.default_rng(seed)
    split_of_obs: dict[int, str] = {}
    for _, group in df.groupby("taxon_id"):
        obs = np.sort(group["observation_id"].unique())  # sorted first, so the result depends only on the seed
        rng.shuffle(obs)
        n_train = round(len(obs) * FRACTIONS["train"])
        n_val = round(len(obs) * FRACTIONS["val"])
        for i, o in enumerate(obs):
            split_of_obs[o] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return df["observation_id"].map(split_of_obs)


def main() -> None:
    df = pd.read_csv(PHOTOS_CSV)
    ok = df["path"].map(lambda p: readable(IMAGES_DIR / p))
    if (~ok).any():
        print(f"Dropping {(~ok).sum()} unreadable images")
    df = df[ok].copy()

    df["split"] = assign_splits(df)

    # A few photos are attached to several observations on iNaturalist, often a mixed flock
    # used as evidence for more than one species. They would carry conflicting labels and
    # could sit in two splits at once, so drop them. Dropping after assigning splits keeps
    # every other photo's split unchanged.
    shared = df["photo_id"].duplicated(keep=False)
    if shared.any():
        print(f"Dropping {shared.sum()} rows: {df.loc[shared, 'photo_id'].nunique()} photos shared by several observations")
    df = df[~shared].copy()
    df["month"] = pd.to_datetime(df["observed_on"], errors="coerce").dt.month

    # Sanity checks: no observation in two splits, no photo twice.
    assert df.groupby("observation_id")["split"].nunique().max() == 1
    assert df["photo_id"].is_unique

    df.to_csv(SPLITS_CSV, index=False, encoding="utf-8")
    print(f"{len(df)} photos -> {SPLITS_CSV}")
    print(pd.crosstab(df["split"], "photos").join(df.groupby("split")["observation_id"].nunique().rename("observations")))


if __name__ == "__main__":
    main()
