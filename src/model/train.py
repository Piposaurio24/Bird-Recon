"""Fine-tune an ImageNet-pretrained model (EfficientNet-B0 by default) on the bird photos.

Transfer learning: the pretrained network already knows edges, textures and shapes;
we replace its last layer with one output per species and train the whole network
briefly at a low learning rate.

Saves to runs/<name>/:
    best.pt        weights with the best validation top-1, plus the class list
    history.csv    loss and accuracy per epoch
    config.json    every setting and library version, so the run can be repeated

Usage:
    python src/model/train.py --name effnet_b0
    python src/model/train.py --model convnext_tiny --name convnext --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.data import BirdPhotos, eval_transform, load_boxes, train_transform  # noqa: E402
from paths import IMAGES_DIR, PROCESSED, RUNS, SPECIES_CSV, SPLITS_CSV  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total, loss_sum, top1, top5 = 0, 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        loss_sum += loss_fn(logits, y).item() * len(y)
        top = logits.topk(5, dim=1).indices
        top1 += (top[:, 0] == y).sum().item()
        top5 += (top == y[:, None]).any(dim=1).sum().item()
        total += len(y)
    return {"loss": loss_sum / total, "top1": top1 / total, "top5": top5 / total}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="effnet_b0")
    p.add_argument("--model", default="efficientnet_b0", help="any timm model name")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=3, help="data workers; on Windows each loads its own copy of PyTorch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--crop", action="store_true", help="crop each photo to the detected bird (needs boxes.csv)")
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)

    species = pd.read_csv(SPECIES_CSV)
    splits = pd.read_csv(SPLITS_CSV)
    species = species[species["taxon_id"].isin(splits["taxon_id"])].reset_index(drop=True)
    classes = species["taxon_id"].tolist()
    class_index = {t: i for i, t in enumerate(classes)}
    boxes = load_boxes(PROCESSED / "boxes.csv") if args.crop else None

    def loader(split: str, transform, shuffle: bool) -> DataLoader:
        ds = BirdPhotos(splits[splits["split"] == split], IMAGES_DIR, class_index, transform, boxes)
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=args.workers > 0,
            drop_last=shuffle,
        )

    train_loader = loader("train", train_transform(args.img_size), True)
    val_loader = loader("val", eval_transform(args.img_size), False)
    print(f"{len(classes)} species | train {len(train_loader.dataset)} | val {len(val_loader.dataset)} | {device}")

    model = timm.create_model(args.model, pretrained=True, num_classes=len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    config = {
        **vars(args),
        "num_classes": len(classes),
        "classes": classes,
        "images_dir": str(IMAGES_DIR),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "timm": timm.__version__,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        },
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, loss_sum, seen = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            seen += len(y)

        val = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss_sum / seen, **{f"val_{k}": v for k, v in val.items()}}
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        flag = ""
        if val["top1"] > best:
            best = val["top1"]
            torch.save(
                {
                    "model": args.model,
                    "img_size": args.img_size,
                    "crop": args.crop,
                    "classes": classes,
                    "state_dict": model.state_dict(),
                },
                out / "best.pt",
            )
            flag = "  * saved"
        print(
            f"epoch {epoch:2d} | train loss {row['train_loss']:.3f} | val loss {val['loss']:.3f} "
            f"| top1 {val['top1']:.3f} | top5 {val['top5']:.3f} | {time.time() - start:.0f}s{flag}",
            flush=True,
        )

    print(f"Best val top-1: {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
