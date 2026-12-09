"""Data for the browser app's accuracy check (web/check/accuracy.mjs).

Writes runs/web/<split>_photos.json: path, class index, latitude and month of each photo, and
runs/web/<split>_reference.json: what the Python app computes for the first --reference photos
(box, logits), so the JavaScript pipeline can be compared number by number.

Usage: python src/web/make_check_data.py [--split val] [--reference 40]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import open_clip
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.birdcrop import crop, find_bird, load_detector, load_fast_detector  # noqa: E402
from paths import IMAGES_DIR, ROOT, RUNS, SPLITS_CSV  # noqa: E402
from web.export_onnx import Classifier  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val")
    p.add_argument("--reference", type=int, default=40)
    args = p.parse_args()
    out = RUNS / "web"
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ROOT / "app" / "model.pt", map_location="cpu", weights_only=False)
    index = {t: i for i, t in enumerate(ckpt["classes"])}
    frame = pd.read_csv(SPLITS_CSV).query("split == @args.split").reset_index(drop=True)
    photos = [{"path": str(IMAGES_DIR / r.path).replace("\\", "/"), "label": index[r.taxon_id],
               "lat": None if pd.isna(r.lat) else float(r.lat), "month": None if pd.isna(r.month) else int(r.month),
               "observation": int(r.observation_id)} for r in frame.itertuples()]
    (out / f"{args.split}_photos.json").write_text(json.dumps(photos), encoding="utf-8")

    model = Classifier(ckpt).eval()
    transform = open_clip.create_model_and_transforms(ckpt["model"])[2]
    fast, slow = load_fast_detector("cpu"), load_detector("cpu")
    ref = []
    with torch.no_grad():
        for ph in photos[: args.reference]:
            image = Image.open(ph["path"]).convert("RGB")
            image.thumbnail((500, 500))
            box = find_bird(fast, slow, image)
            logits = model(transform(crop(image, box))[None])[0]
            ref.append({"path": ph["path"], "box": list(box) if box else None, "logits": logits.tolist()})
    (out / f"{args.split}_reference.json").write_text(json.dumps(ref), encoding="utf-8")
    print(f"{len(photos)} photos, {len(ref)} references -> {out}")


if __name__ == "__main__":
    main()
