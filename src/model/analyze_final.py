"""Checks on the final model beyond top-1: is the gain real, and can its confidence be trusted?

1. Flip test-time augmentation: average the logits of each crop and its mirror image.
   Kept only if it adds at least 0.5 points on validation (it doubles the cost of a photo).
2. Confidence intervals: a paired bootstrap over test *observations* (photos of one sighting
   are resampled together) for the fine-tuned model, the frozen-BioCLIP linear probe, and
   the gain between them.
3. Calibration: temperature scaling fitted on validation; expected calibration error (ECE)
   on test before and after; a reliability diagram.
4. Selective prediction: when the app shows "Not sure" (top probability below a threshold),
   how many photos are flagged, and how accurate are the rest?

Writes results/bioclip_ft_crop/analysis.json and reliability.png, and caches the
logits in runs/bioclip_ft_crop/logits.npz.

Usage:
    python src/model/analyze_final.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import open_clip  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.data import BirdPhotos, load_boxes  # noqa: E402
from model.finetune_bioclip import Classifier, eval_transform  # noqa: E402
from paths import IMAGES_DIR, PROCESSED, ROOT, RUNS, SPLITS_CSV  # noqa: E402

RUN, PROBE = "bioclip_ft_crop", "bioclip_probe_crop"
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
APP_THRESHOLD = 0.4


@torch.no_grad()
def logits_with_flip(model, frame, class_index, boxes, size, device):
    dl = DataLoader(BirdPhotos(frame, IMAGES_DIR, class_index, eval_transform(size), boxes),
                    batch_size=128, num_workers=3, pin_memory=True)
    plain, flip = [], []
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            plain.append(model(x).float().cpu())
            flip.append(model(x.flip(3)).float().cpu())
    return torch.cat(plain).numpy(), torch.cat(flip).numpy()


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def fit_temperature(logits, y) -> float:
    grid = np.exp(np.linspace(np.log(0.3), np.log(5), 200))
    nll = [-log_softmax(logits / t)[np.arange(len(y)), y].mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def ece(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = (pred[m] == y[m]).mean(), conf[m].mean()
            total += m.mean() * abs(acc - c)
            rows.append((c, acc, int(m.sum())))
    return float(total), rows


def cluster_bootstrap(correct_a, correct_b, groups, n=2000, seed=0):
    """95% intervals for mean(a), mean(b) and mean(a) - mean(b), resampling whole observations."""
    rng = np.random.default_rng(seed)
    codes, inv = np.unique(groups, return_inverse=True)
    sa = np.bincount(inv, weights=correct_a)
    sb = np.bincount(inv, weights=correct_b)
    cnt = np.bincount(inv)
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        tot = (w * cnt).sum()
        out.append(((w * sa).sum() / tot, (w * sb).sum() / tot))
    out = np.array(out)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"a": ci(out[:, 0]), "b": ci(out[:, 1]), "diff": ci(out[:, 0] - out[:, 1])}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = RUNS / RUN
    ckpt = torch.load(run / "best.pt", map_location="cpu")
    classes = ckpt["classes"]
    class_index = {t: i for i, t in enumerate(classes)}
    splits = pd.read_csv(SPLITS_CSV)
    frames = {s: splits[splits["split"] == s].reset_index(drop=True) for s in ("val", "test")}
    y = {s: f["taxon_id"].map(class_index).to_numpy() for s, f in frames.items()}

    cache = run / "logits.npz"
    if cache.exists():
        L = dict(np.load(cache))
    else:
        clip_model = open_clip.create_model(ckpt["model"])
        state = ckpt["state_dict"]
        model = Classifier(clip_model.visual, state["head.weight"], state["head.bias"])
        model.load_state_dict(state)
        model.to(device).eval()
        boxes = load_boxes(PROCESSED / "boxes.csv")
        L = {}
        for s, f in frames.items():
            print(f"Scoring {len(f)} {s} photos (plain + flipped)...", flush=True)
            L[f"{s}_plain"], L[f"{s}_flip"] = logits_with_flip(model, f, class_index, boxes, ckpt["img_size"], device)
        np.savez(cache, **L)

    acc = lambda z, s: float((z.argmax(1) == y[s]).mean())  # noqa: E731
    res = {"val_top1_plain": acc(L["val_plain"], "val"),
           "val_top1_flip_tta": acc((L["val_plain"] + L["val_flip"]) / 2, "val")}
    use_tta = res["val_top1_flip_tta"] - res["val_top1_plain"] >= 0.005  # worth doubling the app's CPU time?
    pick = (lambda s: (L[f"{s}_plain"] + L[f"{s}_flip"]) / 2) if use_tta else (lambda s: L[f"{s}_plain"])
    res["flip_tta_used"] = bool(use_tta)
    res["test_top1_plain"] = acc(L["test_plain"], "test")
    res["test_top1_flip_tta"] = acc((L["test_plain"] + L["test_flip"]) / 2, "test")
    print(f"Flip TTA: val {res['val_top1_plain']:.4f} -> {res['val_top1_flip_tta']:.4f} "
          f"({'used' if use_tta else 'not used'}); test {res['test_top1_plain']:.4f} -> {res['test_top1_flip_tta']:.4f}")
    val_logits, test_logits = pick("val"), pick("test")

    # --- 2. Paired bootstrap against the linear probe ------------------------------------------
    probe = torch.load(RUNS / PROBE / "head.pt", map_location="cpu")
    emb = dict(np.load(RUNS / "bioclip_cache" / "emb_test_crop.npz"))
    row = {pid: i for i, pid in enumerate(emb["ids"].tolist())}
    feats = emb["emb"][[row[p] for p in frames["test"]["photo_id"]]]
    probe_logits = feats @ probe["weight"].numpy().T + probe["bias"].numpy()
    ft_correct = (L["test_plain"].argmax(1) == y["test"]).astype(float)  # the reported number: no TTA
    pr_correct = (probe_logits.argmax(1) == y["test"]).astype(float)
    ci = cluster_bootstrap(ft_correct, pr_correct, frames["test"]["observation_id"].to_numpy())
    res["bootstrap_95ci"] = {"finetuned_top1": ci["a"], "probe_top1": ci["b"], "gain": ci["diff"]}
    print(f"Fine-tuned {ft_correct.mean():.4f} {ci['a']}, probe {pr_correct.mean():.4f} {ci['b']}, gain {ci['diff']}")

    # --- 3. Calibration --------------------------------------------------------------------------
    T = fit_temperature(val_logits, y["val"])
    p_raw = np.exp(log_softmax(test_logits))
    p_cal = np.exp(log_softmax(test_logits / T))
    e_raw, bins_raw = ece(p_raw, y["test"])
    e_cal, bins_cal = ece(p_cal, y["test"])
    res["temperature"] = T
    res["test_ece_raw"], res["test_ece_calibrated"] = e_raw, e_cal
    res["test_mean_confidence_raw"] = float(p_raw.max(1).mean())
    res["test_mean_confidence_calibrated"] = float(p_cal.max(1).mean())
    print(f"Temperature {T:.2f}: ECE {e_raw:.3f} -> {e_cal:.3f}")

    # --- 4. Selective prediction -----------------------------------------------------------------
    sel = []
    for name, p in (("raw", p_raw), ("calibrated", p_cal)):
        conf, ok = p.max(1), p.argmax(1) == y["test"]
        for t in THRESHOLDS:
            keep = conf >= t
            sel.append({"probs": name, "threshold": t, "answered": float(keep.mean()),
                        "accuracy_answered": float(ok[keep].mean()),
                        "accuracy_flagged": float(ok[~keep].mean()) if (~keep).any() else None})
    res["selective"] = sel
    for r in sel:
        print(f"  {r['probs']:10s} conf >= {r['threshold']:.1f}: answers {r['answered']:.1%}, "
              f"right {r['accuracy_answered']:.1%} of those; flagged right {r['accuracy_flagged']:.1%}")

    # Reliability diagram (two series: before / after temperature scaling)
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": "#666666",
                         "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--")
    for rows, color, label in ((bins_raw, "#257de0", f"raw (ECE {e_raw:.3f})"),
                               (bins_cal, "#f47230", f"T = {T:.2f} (ECE {e_cal:.3f})")):
        c, a, _ = zip(*rows)
        ax.plot(c, a, color=color, linewidth=2, marker="o", markersize=4, markeredgecolor="white", label=label)
    ax.set_xlabel("Confidence of top guess")
    ax.set_ylabel("Share of top guesses that are right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(run / "reliability.png", dpi=200)
    plt.close(fig)

    (run / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    out = ROOT / "results" / RUN
    out.mkdir(parents=True, exist_ok=True)
    for f in ("analysis.json", "reliability.png"):
        shutil.copy(run / f, out / f)
    print("wrote", out)


if __name__ == "__main__":
    main()
