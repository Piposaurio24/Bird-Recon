"""A simple "where and when" prior: p(species | latitude band, season).

Chile is ~4,300 km long and only ~180 km wide, so latitude alone captures most of
its geography: the Atacama north, the Mediterranean centre, the rainy south and
Patagonia. Season matters for migrants. The prior counts training observations in
each (latitude band, season) cell and backs off to the latitude band alone, then to
uniform, where data is thin.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

BAND_DEGREES = 3.0
SMOOTHING = 1.0  # add-one counts within a latitude band
BACKOFF = 10.0  # pseudo-observations pulling a band+season cell toward its band


def season(month) -> int:
    """Southern-hemisphere seasons: 0 summer (Dec-Feb), 1 autumn, 2 winter, 3 spring."""
    return int(month % 12 // 3)


def band(lat) -> int:
    return int(np.floor(float(lat) / BAND_DEGREES))


@dataclass
class LocationPrior:
    classes: list[int]
    band_counts: dict[int, np.ndarray]
    cell_counts: dict[tuple[int, int], np.ndarray]

    @classmethod
    def fit(cls, frame: pd.DataFrame, classes: list[int]) -> "LocationPrior":
        index = {t: i for i, t in enumerate(classes)}
        # One vote per observation, not per photo.
        obs = frame.drop_duplicates("observation_id").dropna(subset=["lat"])
        band_counts: dict[int, np.ndarray] = {}
        cell_counts: dict[tuple[int, int], np.ndarray] = {}
        for t, lat, month in zip(obs["taxon_id"], obs["lat"], obs["month"]):
            b = band(lat)
            band_counts.setdefault(b, np.zeros(len(classes)))[index[t]] += 1
            if not pd.isna(month):
                cell_counts.setdefault((b, season(month)), np.zeros(len(classes)))[index[t]] += 1
        return cls(classes, band_counts, cell_counts)

    def probs(self, lat, month) -> np.ndarray:
        k = len(self.classes)
        uniform = np.full(k, 1.0 / k)
        if lat is None or pd.isna(lat):
            return uniform
        b = band(lat)
        counts = self.band_counts.get(b)
        if counts is None:
            return uniform
        p_band = (counts + SMOOTHING) / (counts.sum() + SMOOTHING * k)
        if month is None or pd.isna(month):
            return p_band
        cell = self.cell_counts.get((b, season(month)))
        if cell is None:
            return p_band
        return (cell + BACKOFF * p_band) / (cell.sum() + BACKOFF)

    def predict(self, lats, months) -> np.ndarray:
        return np.stack([self.probs(lat, m) for lat, m in zip(lats, months)])

    # Saved as JSON so the web demo can use it without the training data.
    def to_json(self) -> str:
        return json.dumps(
            {
                "classes": self.classes,
                "band_counts": {str(k): v.tolist() for k, v in self.band_counts.items()},
                "cell_counts": {f"{b},{s}": v.tolist() for (b, s), v in self.cell_counts.items()},
            }
        )

    @classmethod
    def from_json(cls, text: str) -> "LocationPrior":
        d = json.loads(text)
        return cls(
            d["classes"],
            {int(k): np.array(v) for k, v in d["band_counts"].items()},
            {tuple(int(x) for x in k.split(",")): np.array(v) for k, v in d["cell_counts"].items()},
        )
