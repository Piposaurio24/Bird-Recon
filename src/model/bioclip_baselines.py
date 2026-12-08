"""BioCLIP models on the same splits, for comparison with the fine-tuned EfficientNet.

BioCLIP (Imageomics) is a CLIP model trained on 10M images across the tree of life.
    zero-shot     no training at all: each photo is matched to the text
                  "a photo of <scientific name>, <common name>." for each of the 75 species
    linear probe  BioCLIP's image embeddings stay frozen; a logistic regression is
                  trained on the train split, its strength C chosen on val

Each is reported like any other run (evaluate.report: test metrics, the place + season
prior ablation, per-species accuracy, confusion matrix) into
    runs/bioclip_zeroshot[_crop]/  and  runs/bioclip_probe[_crop]/
The probe's weights are saved as runs/bioclip_probe[_crop]/head.pt for the web demo.
Embeddings are cached in runs/bioclip_cache/, so re-running is fast.

Usage:
    python src/model/bioclip_baselines.py            # whole photos
    python src/model/bioclip_baselines.py --crop     # cropped to the detected bird
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.birdcrop import crop  # noqa: E402
from model.data import load_boxes  # noqa: E402
from model.evaluate import report, topk_acc  # noqa: E402
from paths import IMAGES_DIR, PROCESSED, RUNS, SPECIES_CSV, SPLITS_CSV  # noqa: E402

MODEL = "hf-hub:imageomics/bioclip"


class Photos(Dataset):
    def __init__(self, frame, transform, boxes):
        self.paths = frame["path"].tolist()
        self.boxes = [boxes.get(i) for i in frame["photo_id"]] if boxes else [None] * len(frame)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(IMAGES_DIR / self.paths[i]) as im:
            return self.transform(crop(im.convert("RGB"), self.boxes[i]))


@torch.no_grad()
def embed(model, transform, frame, boxes, device, workers) -> np.ndarray:
    out = []
    for x in DataLoader(Photos(frame, transform, boxes), batch_size=128, num_workers=workers):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = model.encode_image(x.to(device))
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crop", action="store_true", help="crop each photo to the detected bird (needs boxes.csv)")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()

    suffix = "_crop" if args.crop else ""
    cache_dir = RUNS / "bioclip_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, transform = open_clip.create_model_and_transforms(MODEL)
    tokenizer = open_clip.get_tokenizer(MODEL)
    model.to(device).eval()

    species = pd.read_csv(SPECIES_CSV)
    splits = pd.read_csv(SPLITS_CSV)
    classes = species["taxon_id"].tolist()
    index = {t: i for i, t in enumerate(classes)}
    boxes = load_boxes(PROCESSED / "boxes.csv") if args.crop else None

    feats, labels = {}, {}
    for split in ("train", "val", "test"):
        frame = splits[splits["split"] == split].reset_index(drop=True)
        cache = cache_dir / f"emb_{split}{suffix}.npz"  # keyed by photo id, so it survives split edits
        cached = dict(np.load(cache)) if cache.exists() else {"ids": np.array([], int), "emb": np.zeros((0, 512))}
        known = dict(zip(cached["ids"].tolist(), range(len(cached["ids"]))))
        missing = frame[~frame["photo_id"].isin(known)]
        if len(missing):
            print(f"Embedding {len(missing)} {split} photos{', cropped' if boxes else ''}...", flush=True)
            new = embed(model, transform, missing, boxes, device, args.workers)
            cached = {"ids": np.concatenate([cached["ids"], missing["photo_id"].to_numpy()]),
                      "emb": np.concatenate([cached["emb"], new])}
            np.savez(cache, **cached)
            known = dict(zip(cached["ids"].tolist(), range(len(cached["ids"]))))
        feats[split] = cached["emb"][[known[i] for i in frame["photo_id"]]]
        labels[split] = frame["taxon_id"].map(index).to_numpy()

    # --- Zero-shot -------------------------------------------------------------------------
    prompts = [f"a photo of {r.scientific_name}, {r.name_en}." for r in species.itertuples()]
    with torch.no_grad():
        text = model.encode_text(tokenizer(prompts).to(device))
        text = torch.nn.functional.normalize(text.float(), dim=-1).cpu().numpy()
    scale = model.logit_scale.exp().item()
    run = RUNS / f"bioclip_zeroshot{suffix}"
    run.mkdir(parents=True, exist_ok=True)
    print(f"\n=== BioCLIP zero-shot{suffix} ===")
    report(run, classes, log_softmax(scale * feats["val"] @ text.T), log_softmax(scale * feats["test"] @ text.T))

    # --- Linear probe ------------------------------------------------------------------------
    best = None
    for c in (0.5, 1, 2, 5, 10):
        clf = LogisticRegression(C=c, max_iter=2000).fit(feats["train"], labels["train"])
        acc = topk_acc(clf.predict_log_proba(feats["val"]), labels["val"], 1)
        print(f"  linear probe C={c}: val top-1 {acc:.3f}", flush=True)
        if best is None or acc > best[0]:
            best = (acc, c, clf)
    _, best_c, clf = best
    run = RUNS / f"bioclip_probe{suffix}"
    run.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": MODEL,
            "kind": "bioclip_probe",
            "crop": args.crop,
            "classes": classes,
            "C": best_c,
            "weight": torch.tensor(clf.coef_, dtype=torch.float32),
            "bias": torch.tensor(clf.intercept_, dtype=torch.float32),
        },
        run / "head.pt",
    )
    (run / "config.json").write_text(json.dumps({"model": MODEL, "crop": args.crop, "C": best_c}, indent=2))
    print(f"\n=== BioCLIP linear probe{suffix} (C={best_c}) ===")
    report(run, classes, clf.predict_log_proba(feats["val"]), clf.predict_log_proba(feats["test"]))


if __name__ == "__main__":
    main()
