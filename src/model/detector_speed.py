"""Can the app's bird detector be cheaper on CPU without costing accuracy?

On a free Hugging Face Space (2 vCPUs) the detector takes ~7 s per photo and the classifier ~0.7 s.
For each candidate detector this script finds the boxes on one split (on the GPU), classifies the
crops with the fine-tuned model, and times the detector on CPU with 2 threads:

    r50_512    the current one (Faster R-CNN ResNet-50 FPN v2, 512 px): the boxes in boxes.csv
    r50_384    the same at 384 px
    r50_320    the same at 320 px
    mbv3_512   Faster R-CNN MobileNet-v3 FPN at 512 px
    mbv3_320   Faster R-CNN MobileNet-v3 FPN at 320 px (torchvision's low-res model)
    none       no detector: the whole photo

    cascades   a MobileNet detector first, the current one only when it finds no confident bird

Choose on val (the fastest within 0.3 points of the current top-1), then check that one on test:
    python src/model/detector_speed.py --split val
    python src/model/detector_speed.py --split val --cascades
    python src/model/detector_speed.py --split test --only r50_512,mbv3_512
    python src/model/detector_speed.py --split test --cascades --cascade mbv3_512:0.7

Writes results/detector_speed/<split>.csv; boxes are cached in runs/detector_speed/.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.models import detection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.birdcrop import MIN_SCORE, find_birds  # noqa: E402
from model.data import BirdPhotos, load_boxes  # noqa: E402
from model.analyze_final import cluster_bootstrap  # noqa: E402
from model.finetune_bioclip import Classifier, eval_transform, predict  # noqa: E402
from paths import IMAGES_DIR, PROCESSED, ROOT, RUNS, SPLITS_CSV  # noqa: E402

RUN = "bioclip_ft_crop"
TOLERANCE = 0.003  # top-1 a cheaper detector may lose on val


def r50(size: int):
    return detection.fasterrcnn_resnet50_fpn_v2(weights=detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                                box_score_thresh=MIN_SCORE, min_size=size, max_size=size * 4 // 3)


def mbv3(size: int):
    if size == 320:
        return detection.fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=detection.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1, box_score_thresh=MIN_SCORE)
    return detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights=detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1, box_score_thresh=MIN_SCORE,
        min_size=size, max_size=size * 4 // 3)


CANDIDATES = {
    "r50_512": lambda: r50(512),
    "r50_384": lambda: r50(384),
    "r50_320": lambda: r50(320),
    "mbv3_512": lambda: mbv3(512),
    "mbv3_320": lambda: mbv3(320),
    "none": None,
}


def detect(name: str, frame: pd.DataFrame, device: torch.device) -> dict[int, tuple]:
    cache = RUNS / "detector_speed" / f"boxes_{name}.csv"
    if name == "r50_512":  # the current detector: boxes.csv was made with it
        return load_boxes(PROCESSED / "boxes.csv")
    done = load_boxes(cache) if cache.exists() else {}
    seen = set(pd.read_csv(cache)["photo_id"]) if cache.exists() else set()
    todo = frame[~frame["photo_id"].isin(seen)]
    if len(todo):
        model = CANDIDATES[name]().to(device).eval()
        rows = []
        for start in range(0, len(todo), 8):
            chunk = todo.iloc[start:start + 8]
            images = [Image.open(IMAGES_DIR / p).convert("RGB") for p in chunk["path"]]
            for pid, box in zip(chunk["photo_id"], find_birds(model, images, device)):
                rows.append({"photo_id": pid, **dict(zip(["x0", "y0", "x1", "y1", "score"], box or [None] * 5))})
        cache.parent.mkdir(parents=True, exist_ok=True)
        new = pd.DataFrame(rows)
        (pd.concat([pd.read_csv(cache), new]) if cache.exists() else new).to_csv(cache, index=False)
        done = load_boxes(cache)
    return done


def cpu_seconds(name: str, paths: list[Path]) -> float:
    """Median detector time per photo on CPU with 2 threads (a free Hugging Face Space)."""
    if CANDIDATES[name] is None:
        return 0.0
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    model = CANDIDATES[name]().eval()
    times = []
    for i, p in enumerate(paths):
        image = Image.open(p).convert("RGB")
        start = time.perf_counter()
        find_birds(model, [image], "cpu")
        if i >= 2:  # first calls warm up
            times.append(time.perf_counter() - start)
    torch.set_num_threads(threads)
    return statistics.median(times)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--only", help="comma-separated candidate names (default: all)")
    p.add_argument("--timing-photos", type=int, default=22)
    p.add_argument("--cascades", action="store_true",
                   help="add fast-then-current cascades, from cached boxes and the saved timings")
    p.add_argument("--cascade", help="only this cascade, as fast:threshold (e.g. mbv3_512:0.7)")
    args = p.parse_args()
    names = args.only.split(",") if args.only else list(CANDIDATES)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(RUNS / RUN / "best.pt", map_location="cpu")
    class_index = {t: i for i, t in enumerate(ckpt["classes"])}
    clip_model = open_clip.create_model(ckpt["model"])
    state = ckpt["state_dict"]
    model = Classifier(clip_model.visual, state["head.weight"], state["head.bias"])
    model.load_state_dict(state)
    model.to(device).eval()

    splits = pd.read_csv(SPLITS_CSV)
    frame = splits[splits["split"] == args.split].reset_index(drop=True)
    y = frame["taxon_id"].map(class_index).to_numpy()
    timing = [IMAGES_DIR / p for p in frame["path"].sample(args.timing_photos, random_state=0)]

    def correct(boxes) -> np.ndarray:
        ds = BirdPhotos(frame, IMAGES_DIR, class_index, eval_transform(ckpt["img_size"]), boxes)
        with torch.no_grad():
            logp = predict(model, DataLoader(ds, batch_size=64, num_workers=4), device)
        return (logp.argmax(1) == y).astype(float)

    def top1(boxes) -> float:
        return float(correct(boxes).mean())

    out = ROOT / "results" / "detector_speed"
    out.mkdir(parents=True, exist_ok=True)
    saved = out / f"{args.split}.csv"
    rows = [] if not args.cascades else pd.read_csv(saved).query("detector in @CANDIDATES").to_dict("records")
    for name in ([] if args.cascades else names):
        boxes = detect(name, frame, device) if CANDIDATES[name] else None
        found = float(np.mean([pid in boxes for pid in frame["photo_id"]])) if boxes else 0.0
        rows.append({"detector": name, "split": args.split, "top1": top1(boxes),
                     "bird_found": found, "cpu_s_per_photo": cpu_seconds(name, timing)})
        print(f"{name:9s} top-1 {rows[-1]['top1']:.4f}  bird found {found:.1%}  "
              f"detector {rows[-1]['cpu_s_per_photo']:.2f} s/photo", flush=True)

    if args.cascades:  # fast detector; the current one only when the fast one finds no confident bird
        seconds = {r["detector"]: r["cpu_s_per_photo"] for r in rows}
        slow = detect("r50_512", frame, device)
        grid = ([(args.cascade.split(":")[0], float(args.cascade.split(":")[1]))] if args.cascade else
                [(f, t) for f in ("mbv3_512", "mbv3_320") for t in (0.3, 0.5, 0.7)])
        for fast, threshold in grid:
            fast_boxes = detect(fast, frame, device)
            keep = {k: v for k, v in fast_boxes.items() if v[4] >= threshold}
            hit = float(np.mean([pid in keep for pid in frame["photo_id"]]))
            boxes = {**slow, **keep}
            rows.append({"detector": f"{fast}>{threshold}|r50_512", "split": args.split, "top1": top1(boxes),
                         "bird_found": float(np.mean([pid in boxes for pid in frame["photo_id"]])),
                         "cpu_s_per_photo": seconds[fast] + (1 - hit) * seconds["r50_512"]})
            print(f"{rows[-1]['detector']:20s} top-1 {rows[-1]['top1']:.4f}  fast detector enough for {hit:.1%}  "
                  f"~{rows[-1]['cpu_s_per_photo']:.2f} s/photo", flush=True)
            if args.cascade:  # paired with the current detector, photo by photo
                a, b = correct(boxes), correct(slow)
                ci = cluster_bootstrap(a, b, frame["observation_id"].to_numpy())
                paired = {"cascade": rows[-1]["detector"], "split": args.split, "photos": len(frame),
                          "top1_cascade": float(a.mean()), "top1_current": float(b.mean()),
                          "fast_box_used": hit,
                          "now_right": int(((a == 1) & (b == 0)).sum()), "now_wrong": int(((a == 0) & (b == 1)).sum()),
                          "diff_ci95": ci["diff"]}
                (ROOT / "results" / "detector_speed" / f"{args.split}_paired.json").write_text(
                    json.dumps(paired, indent=2), encoding="utf-8")
                print(json.dumps(paired, indent=2))

    df = pd.DataFrame(rows)
    df.to_csv(saved, index=False)
    if args.split == "val" and "r50_512" in names:
        ref = df.loc[df["detector"] == "r50_512", "top1"].item()
        ok = df[df["top1"] >= ref - TOLERANCE].sort_values("cpu_s_per_photo")
        print(f"\nFastest within {TOLERANCE * 100:.1f} points of the current detector: {ok.iloc[0]['detector']}")


if __name__ == "__main__":
    main()
