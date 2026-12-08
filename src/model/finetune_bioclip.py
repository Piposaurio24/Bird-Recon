"""Fine-tune BioCLIP's image encoder end to end on the (cropped) bird photos.

Recipe (LP-FT + layer-wise learning-rate decay + WiSE-FT):
    1. Start from the linear probe (runs/bioclip_probe[_crop]/head.pt): the classifier
       already scores ~87%, so the first gradients do not scramble the pretrained features.
    2. Train every weight of the ViT-B/16 image encoder and the linear head. Learning rates
       shrink by --layer-decay per block going down the network: the last blocks adapt to
       Chilean birds, the first ones (edges, textures) barely move.
    3. WiSE-FT: blend the fine-tuned weights with the original ones,
       theta = (1 - a) * theta_start + a * theta_finetuned, with a chosen on val.
       Blending often keeps most of the gain while staying robust to unusual photos.

Writes runs/<name>/: best.pt (encoder + head with the chosen blend), history.csv,
config.json, and the usual evaluate.report files (metrics.json, prior.json, ...).

Usage:
    python src/model/finetune_bioclip.py --crop
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.data import BirdPhotos, load_boxes  # noqa: E402
from model.evaluate import report, topk_acc  # noqa: E402
from model.train import seed_everything  # noqa: E402
from paths import IMAGES_DIR, PROCESSED, RUNS, SPECIES_CSV, SPLITS_CSV  # noqa: E402

MODEL = "hf-hub:imageomics/bioclip"
MEAN, STD = open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD


class Classifier(nn.Module):
    """BioCLIP image encoder -> unit-length embedding -> linear layer (same form as the probe)."""

    def __init__(self, visual: nn.Module, weight: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.visual = visual
        self.head = nn.Linear(weight.shape[1], weight.shape[0])
        self.head.weight.data.copy_(weight)
        self.head.bias.data.copy_(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(F.normalize(self.visual(x), dim=-1))


def train_transform(size: int) -> T.Compose:
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.5, 1.0), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.15, 0.15),  # brightness and contrast only: plumage colour is a field mark
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_transform(size: int) -> T.Compose:  # matches open_clip's own preprocessing
    return T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def param_groups(model: Classifier, lr: float, head_lr: float, decay: float, wd: float) -> list[dict]:
    """One group per (depth, decay/no-decay). Depth 0 = patch embedding, 1..n = blocks, n+1 = top."""
    n = len(model.visual.transformer.resblocks)
    groups: dict[tuple, dict] = {}
    for name, p in model.named_parameters():
        if name.startswith("head."):
            depth, group_lr = n + 2, head_lr
        else:
            sub = name.removeprefix("visual.")
            if sub.startswith("transformer.resblocks."):
                depth = int(sub.split(".")[2]) + 1
            elif sub.startswith(("ln_post", "proj")):
                depth = n + 1
            else:  # conv1, class_embedding, positional_embedding, ln_pre
                depth = 0
            group_lr = lr * decay ** (n + 1 - depth)
        no_wd = p.ndim < 2 or "embedding" in name
        key = (depth, no_wd)
        g = groups.setdefault(key, {"params": [], "lr": group_lr, "weight_decay": 0.0 if no_wd else wd})
        g["params"].append(p)
    return list(groups.values())


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        out.append(torch.log_softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def blend(start: dict, end: dict, a: float) -> dict:
    return {k: (1 - a) * start[k] + a * end[k] if start[k].is_floating_point() else end[k] for k in end}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default=None, help="default: bioclip_ft[_crop]")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5, help="learning rate of the top encoder block")
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--layer-decay", type=float, default=0.75)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--crop", action="store_true", help="crop each photo to the detected bird (needs boxes.csv)")
    p.add_argument("--checkpointing", action="store_true", help="halves GPU memory, ~20% slower")
    args = p.parse_args()

    suffix = "_crop" if args.crop else ""
    name = args.name or f"bioclip_ft{suffix}"
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    probe = torch.load(RUNS / f"bioclip_probe{suffix}" / "head.pt", map_location="cpu")
    classes = probe["classes"]
    class_index = {t: i for i, t in enumerate(classes)}
    species = pd.read_csv(SPECIES_CSV)
    assert classes == species["taxon_id"].tolist()
    splits = pd.read_csv(SPLITS_CSV)
    boxes = load_boxes(PROCESSED / "boxes.csv") if args.crop else None

    clip_model = open_clip.create_model(MODEL)
    size = clip_model.visual.image_size
    size = size[0] if isinstance(size, (tuple, list)) else size
    model = Classifier(clip_model.visual, probe["weight"], probe["bias"]).to(device)
    del clip_model
    if args.checkpointing:
        model.visual.set_grad_checkpointing(True)
    start_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def loader(split, transform, shuffle):
        ds = BirdPhotos(splits[splits["split"] == split], IMAGES_DIR, class_index, transform, boxes)
        return DataLoader(ds, batch_size=args.batch_size if shuffle else 128, shuffle=shuffle,
                          num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
                          drop_last=shuffle)

    train_loader = loader("train", train_transform(size), True)
    val_loader = loader("val", eval_transform(size), False)
    test_loader = loader("test", eval_transform(size), False)
    y_val = np.array(val_loader.dataset.labels)
    print(f"{len(classes)} species | train {len(train_loader.dataset)} | val {len(y_val)} | {device}", flush=True)

    optimizer = torch.optim.AdamW(param_groups(model, args.lr, args.head_lr, args.layer_decay, args.weight_decay))
    for g in optimizer.param_groups:
        g["base_lr"] = g["lr"]
    total = args.epochs * len(train_loader)
    warm = max(1, int(args.warmup * total))

    def lr_factor(step):
        return step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))

    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    config = {**vars(args), "name": name, "model": MODEL, "img_size": size, "classes": classes,
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "open_clip": open_clip.__version__,
                           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    val0 = topk_acc(predict(model, val_loader, device), y_val, 1)
    print(f"start (linear probe): val top-1 {val0:.3f}", flush=True)
    history, best, best_state, step = [], -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, seen = time.time(), 0.0, 0
        for x, y in train_loader:
            for g in optimizer.param_groups:
                g["lr"] = g["base_lr"] * lr_factor(step)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x).float(), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            loss_sum += loss.item() * len(y)
            seen += len(y)
        logp = predict(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "val_top1": topk_acc(logp, y_val, 1),
               "val_top5": topk_acc(logp, y_val, 5)}
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        flag = ""
        if row["val_top1"] > best:
            best, flag = row["val_top1"], "  * best"
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:2d} | train loss {row['train_loss']:.3f} | val top1 {row['val_top1']:.3f} "
              f"| top5 {row['val_top5']:.3f} | {time.time() - t0:.0f}s{flag}", flush=True)

    # --- WiSE-FT: pick the blend of start and fine-tuned weights on val ----------------------
    wise = []
    for a in (0.25, 0.5, 0.75, 1.0):
        model.load_state_dict(blend(start_state, best_state, a))
        logp = predict(model, val_loader, device)
        wise.append({"alpha": a, "val_top1": topk_acc(logp, y_val, 1), "logp_val": logp})
        print(f"  WiSE-FT alpha={a}: val top-1 {wise[-1]['val_top1']:.3f}", flush=True)
    chosen = max(wise, key=lambda r: (r["val_top1"], r["alpha"]))
    model.load_state_dict(blend(start_state, best_state, chosen["alpha"]))
    pd.DataFrame([{k: v for k, v in r.items() if k != "logp_val"} for r in wise]).to_csv(out / "wise_ft.csv", index=False)
    torch.save({"model": MODEL, "kind": "bioclip_finetune", "crop": args.crop, "classes": classes,
                "alpha": chosen["alpha"], "img_size": size,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, out / "best.pt")

    print(f"\n=== BioCLIP fine-tuned{suffix} (WiSE-FT alpha={chosen['alpha']}) ===", flush=True)
    report(out, classes, chosen["logp_val"], predict(model, test_loader, device))


if __name__ == "__main__":
    main()
