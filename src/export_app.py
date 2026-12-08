"""Copy a trained run into app/ so the folder can be deployed as a Hugging Face Space.

Writes:
    app/model.pt            weights + class list + model name: ~8 MB for EfficientNet-B0 (fp16),
                            ~150 KB for a BioCLIP linear probe (BioCLIP itself loads from the Hub),
                            ~175 MB for fine-tuned BioCLIP
    app/model_meta.json     prior weight and temperature chosen on validation, test metrics, run name
    app/prior.json          the place + season prior
    app/prior.py            copied from src/model/prior.py (the Space only sees app/)
    app/birdcrop.py         copied from src/model/birdcrop.py, if the model was trained on crops
    app/species_info.csv    names, status, facts, photo, song

Usage:
    python src/export_app.py --name effnet_b0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import PROCESSED, ROOT, RUNS  # noqa: E402

APP = ROOT / "app"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="effnet_b0")
    args = p.parse_args()
    run = RUNS / args.name

    if (run / "head.pt").exists():  # BioCLIP + linear probe: just the head; BioCLIP loads from the Hub
        ckpt = torch.load(run / "head.pt", map_location="cpu")
        torch.save(ckpt, APP / "model.pt")
    else:  # fine-tuned network (timm or BioCLIP), stored in half precision to halve the file
        ckpt = torch.load(run / "best.pt", map_location="cpu")
        state = {k: v.to(torch.float16) if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()}
        torch.save({**ckpt, "state_dict": state}, APP / "model.pt")

    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    meta = {
        "run": args.name,
        "prior_weight": metrics["with_prior"]["weight"],
        "test_top1": metrics["image_only"]["top1"],
        "test_top5": metrics["image_only"]["top5"],
        "test_top1_with_prior": metrics["with_prior"]["top1"],
        "test_photos": metrics["test_photos"],
    }
    analysis = run / "analysis.json"  # from src/model/analyze_final.py, if it was run
    if analysis.exists():
        meta["temperature"] = json.loads(analysis.read_text(encoding="utf-8"))["temperature"]
    (APP / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.copy(run / "prior.json", APP / "prior.json")
    shutil.copy(ROOT / "src" / "model" / "prior.py", APP / "prior.py")
    if ckpt.get("crop"):
        shutil.copy(ROOT / "src" / "model" / "birdcrop.py", APP / "birdcrop.py")
    else:
        (APP / "birdcrop.py").unlink(missing_ok=True)
    shutil.copy(PROCESSED / "species_info.csv", APP / "species_info.csv")
    size = (APP / "model.pt").stat().st_size / 1e6
    print(f"Exported {args.name} to {APP} (model.pt {size:.1f} MB)")


if __name__ == "__main__":
    main()
