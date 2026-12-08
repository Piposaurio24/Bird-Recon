"""Evaluate a trained model on the held-out test set.

Reports:
    - top-1 and top-5 accuracy
    - accuracy per species, and the pairs of species most often mixed up
    - a confusion matrix image
    - an ablation: the image model alone vs. the image model combined with a
      "where and when" prior, p(species | latitude band, season)

The prior is built from the training split's observations only. It is combined as
    score = log p(species | image) + w * log p(species | place, season)
and w is chosen on the validation split, then applied once to the test split.
(Species in the training data are capped at a similar number of observations, so
the classes are roughly balanced and no division by p(species) is needed.)

Writes to runs/<name>/:
    metrics.json, per_species.csv, confused_pairs.csv, confusion_matrix.png

Usage:
    python src/model/evaluate.py --name effnet_b0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.data import BirdPhotos, eval_transform, load_boxes  # noqa: E402
from model.prior import LocationPrior  # noqa: E402
from paths import IMAGES_DIR, PROCESSED, RUNS, SPECIES_CSV, SPLITS_CSV  # noqa: E402


@torch.no_grad()
def predict(model, frame, class_index, img_size, device, workers, boxes=None) -> np.ndarray:
    ds = BirdPhotos(frame, IMAGES_DIR, class_index, eval_transform(img_size), boxes)
    dl = DataLoader(ds, batch_size=128, num_workers=workers, pin_memory=True)
    out = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        out.append(torch.log_softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def topk_acc(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argsort(-scores, axis=1)[:, :k]
    return float((top == y[:, None]).any(axis=1).mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="effnet_b0")
    p.add_argument("--workers", type=int, default=3, help="data workers; on Windows each loads its own copy of PyTorch")
    args = p.parse_args()

    run = RUNS / args.name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run / "best.pt", map_location=device)
    classes = ckpt["classes"]
    class_index = {t: i for i, t in enumerate(classes)}
    model = timm.create_model(ckpt["model"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    splits = pd.read_csv(SPLITS_CSV)
    val = splits[splits["split"] == "val"].reset_index(drop=True)
    test = splits[splits["split"] == "test"].reset_index(drop=True)
    boxes = load_boxes(PROCESSED / "boxes.csv") if ckpt.get("crop") else None
    print(f"Predicting val and test{' (cropped to detected birds)' if boxes else ''}...")
    logp_val = predict(model, val, class_index, ckpt["img_size"], device, args.workers, boxes)
    logp_test = predict(model, test, class_index, ckpt["img_size"], device, args.workers, boxes)
    report(run, classes, logp_val, logp_test)


def report(run: Path, classes: list[int], logp_val: np.ndarray, logp_test: np.ndarray) -> dict:
    """Shared by every model: log-probabilities in, metrics + prior ablation + plots out.

    logp_val / logp_test rows follow the order of the val / test rows in splits.csv.
    """
    class_index = {t: i for i, t in enumerate(classes)}
    species = pd.read_csv(SPECIES_CSV).set_index("taxon_id")
    names = [
        species.loc[t, "name_en"] if pd.notna(species.loc[t, "name_en"]) else species.loc[t, "scientific_name"]
        for t in classes
    ]
    splits = pd.read_csv(SPLITS_CSV)
    val = splits[splits["split"] == "val"].reset_index(drop=True)
    test = splits[splits["split"] == "test"].reset_index(drop=True)
    y_val = val["taxon_id"].map(class_index).to_numpy()
    y_test = test["taxon_id"].map(class_index).to_numpy()

    # --- Ablation: add the place + season prior, weight chosen on val -------------------
    prior = LocationPrior.fit(splits[splits["split"] == "train"], classes)
    (run / "prior.json").write_text(prior.to_json(), encoding="utf-8")
    prior_val = np.log(prior.predict(val["lat"], val["month"]))
    prior_test = np.log(prior.predict(test["lat"], test["month"]))
    weights = np.round(np.arange(0, 2.01, 0.1), 2)
    val_curve = {float(w): topk_acc(logp_val + w * prior_val, y_val, 1) for w in weights}
    best_w = max(val_curve, key=val_curve.get)

    image_only = logp_test
    combined = logp_test + best_w * prior_test
    metrics = {
        "test_photos": len(test),
        "test_observations": int(test["observation_id"].nunique()),
        "image_only": {"top1": topk_acc(image_only, y_test, 1), "top5": topk_acc(image_only, y_test, 5)},
        "with_prior": {
            "weight": best_w,
            "top1": topk_acc(combined, y_test, 1),
            "top5": topk_acc(combined, y_test, 5),
        },
        "prior_alone": {"top1": topk_acc(prior_test, y_test, 1), "top5": topk_acc(prior_test, y_test, 5)},
        "val_top1_by_weight": val_curve,
    }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # --- Per species and confusions (image model alone) ----------------------------------
    pred = image_only.argmax(axis=1)
    cm = confusion_matrix(y_test, pred, labels=range(len(classes)))
    support = cm.sum(axis=1)
    per_species = pd.DataFrame(
        {
            "taxon_id": classes,
            "name": names,
            "test_photos": support,
            "top1": np.divide(np.diag(cm), support, out=np.zeros(len(classes)), where=support > 0),
        }
    ).sort_values("top1")
    per_species.to_csv(run / "per_species.csv", index=False)

    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": names[i], "predicted": names[j], "count": int(cm[i, j])})
    confused = pd.DataFrame(pairs).sort_values("count", ascending=False)
    confused.to_csv(run / "confused_pairs.csv", index=False)

    # Row-normalised confusion matrix image.
    norm = cm / np.maximum(support[:, None], 1)
    fig, ax = plt.subplots(figsize=(16, 16))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(classes)), names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix, test set (top-1 {metrics['image_only']['top1']:.1%})")
    fig.tight_layout()
    fig.savefig(run / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    m = metrics
    print(f"\nTest set: {m['test_photos']} photos from {m['test_observations']} observations")
    print(f"  Image only      top-1 {m['image_only']['top1']:.1%}   top-5 {m['image_only']['top5']:.1%}")
    print(
        f"  + place/season  top-1 {m['with_prior']['top1']:.1%}   top-5 {m['with_prior']['top5']:.1%}"
        f"   (w = {best_w}, chosen on val)"
    )
    print(f"  Prior alone     top-1 {m['prior_alone']['top1']:.1%}   top-5 {m['prior_alone']['top5']:.1%}")
    print("\nHardest species:\n" + per_species.head(8).to_string(index=False))
    print("\nMost confused pairs:\n" + confused.head(10).to_string(index=False))
    return metrics

if __name__ == "__main__":
    main()
