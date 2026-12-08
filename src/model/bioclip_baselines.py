"""Two BioCLIP baselines on the same splits, for comparison with the fine-tuned model.

BioCLIP (Imageomics) is a CLIP model trained on 10M images across the tree of life.
    zero-shot     no training at all: each photo is matched to the text
                  "a photo of <scientific name>, <common name>." for each of the 75 species
    linear probe  BioCLIP's image embeddings stay frozen; a logistic regression is
                  trained on the train split, its strength C chosen on val

Both are also scored with the place + season prior, its weight chosen on val.
Embeddings are cached in runs/bioclip/, so re-running is fast.

Usage:
    python src/model/bioclip_baselines.py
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
from model.prior import LocationPrior  # noqa: E402
from paths import IMAGES_DIR, RUNS, SPECIES_CSV, SPLITS_CSV  # noqa: E402

MODEL = "hf-hub:imageomics/bioclip"


class Photos(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(IMAGES_DIR / self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


@torch.no_grad()
def embed(model, transform, paths, device, workers) -> np.ndarray:
    out = []
    for x in DataLoader(Photos(paths, transform), batch_size=128, num_workers=workers):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = model.encode_image(x.to(device))
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def topk(scores, y, k):
    return float((np.argsort(-scores, axis=1)[:, :k] == y[:, None]).any(axis=1).mean())


def with_prior(logp_val, logp_test, prior_val, prior_test, y_val, y_test) -> dict:
    weights = np.round(np.arange(0, 2.01, 0.1), 2)
    w = max(weights, key=lambda w: topk(logp_val + w * prior_val, y_val, 1))
    s = logp_test + w * prior_test
    return {"weight": float(w), "top1": topk(s, y_test, 1), "top5": topk(s, y_test, 5)}


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()

    out = RUNS / "bioclip"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, transform = open_clip.create_model_and_transforms(MODEL)
    tokenizer = open_clip.get_tokenizer(MODEL)
    model.to(device).eval()

    species = pd.read_csv(SPECIES_CSV)
    splits = pd.read_csv(SPLITS_CSV)
    classes = species["taxon_id"].tolist()
    index = {t: i for i, t in enumerate(classes)}

    feats, labels = {}, {}
    for split in ("train", "val", "test"):
        frame = splits[splits["split"] == split]
        cache = out / f"emb_{split}.npy"
        if cache.exists():
            feats[split] = np.load(cache)
        else:
            print(f"Embedding {split} ({len(frame)} photos)...", flush=True)
            feats[split] = embed(model, transform, frame["path"].tolist(), device, args.workers)
            np.save(cache, feats[split])
        labels[split] = frame["taxon_id"].map(index).to_numpy()

    prior = LocationPrior.fit(splits[splits["split"] == "train"], classes)
    val, test = splits[splits["split"] == "val"], splits[splits["split"] == "test"]
    prior_val = np.log(prior.predict(val["lat"], val["month"]))
    prior_test = np.log(prior.predict(test["lat"], test["month"]))
    y_val, y_test = labels["val"], labels["test"]

    # --- Zero-shot -------------------------------------------------------------------------
    prompts = [f"a photo of {r.scientific_name}, {r.name_en}." for r in species.itertuples()]
    with torch.no_grad():
        text = model.encode_text(tokenizer(prompts).to(device))
        text = torch.nn.functional.normalize(text.float(), dim=-1).cpu().numpy()
    scale = model.logit_scale.exp().item()
    zs_val, zs_test = log_softmax(scale * feats["val"] @ text.T), log_softmax(scale * feats["test"] @ text.T)

    # --- Linear probe ------------------------------------------------------------------------
    best = None
    for c in (0.5, 1, 2, 5, 10, 20):
        clf = LogisticRegression(C=c, max_iter=2000).fit(feats["train"], labels["train"])
        acc = topk(clf.predict_log_proba(feats["val"]), y_val, 1)
        print(f"  linear probe C={c}: val top-1 {acc:.3f}", flush=True)
        if best is None or acc > best[0]:
            best = (acc, c, clf)
    _, best_c, clf = best
    lp_val, lp_test = clf.predict_log_proba(feats["val"]), clf.predict_log_proba(feats["test"])

    results = {
        "zero_shot": {
            "top1": topk(zs_test, y_test, 1),
            "top5": topk(zs_test, y_test, 5),
            "with_prior": with_prior(zs_val, zs_test, prior_val, prior_test, y_val, y_test),
        },
        "linear_probe": {
            "C": best_c,
            "top1": topk(lp_test, y_test, 1),
            "top5": topk(lp_test, y_test, 5),
            "with_prior": with_prior(lp_val, lp_test, prior_val, prior_test, y_val, y_test),
        },
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, r in results.items():
        print(
            f"{name:13s} top-1 {r['top1']:.1%}  top-5 {r['top5']:.1%}  "
            f"| + prior top-1 {r['with_prior']['top1']:.1%} (w={r['with_prior']['weight']})"
        )


if __name__ == "__main__":
    main()
