"""Find the bird in a photo and crop to it, so the classifier sees the bird, not the landscape.

Many citizen-science photos show a distant bird: a speck against the sky, a gull far out
at sea. Resized whole to 224 px, the bird is a few pixels. A COCO-pretrained detector
(Faster R-CNN, whose 80 classes include "bird") finds it first; the crop is a square
around the box with a margin, so some context (water, branch, sky) survives.

If no bird is found the whole photo is used, as before.
Used for the training data (via detect_birds.py) and, identically, in the web demo.
"""

from __future__ import annotations

import torch
from PIL import Image
from torchvision.models import detection
from torchvision.transforms.functional import to_tensor

COCO_BIRD = 16
MIN_SCORE = 0.3
MARGIN = 0.25  # extra space around the box, as a fraction of its longer side
# Our photos are at most 500 px. torchvision's default enlarges them to 800 px, which
# costs twice the time and fills a 6 GB GPU; at 512 px it finds birds in 60/64 photos
# of a test sample vs 61/64 at 800 px, at 12 photos/s instead of 6.
MIN_SIZE, MAX_SIZE = 512, 683


def load_detector(device: torch.device | str = "cpu"):
    weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = detection.fasterrcnn_resnet50_fpn_v2(
        weights=weights, box_score_thresh=MIN_SCORE, min_size=MIN_SIZE, max_size=MAX_SIZE
    )
    return model.to(device).eval()


@torch.no_grad()
def find_birds(detector, images: list[Image.Image], device) -> list[tuple[float, float, float, float, float] | None]:
    """Best bird box per image as (x0, y0, x1, y1, score), or None."""
    on_gpu = torch.device(device).type == "cuda"
    with torch.autocast("cuda", dtype=torch.float16, enabled=on_gpu):
        outputs = detector([to_tensor(im).to(device) for im in images])
    found = []
    for out in outputs:
        keep = out["labels"] == COCO_BIRD
        if keep.any():
            i = out["scores"][keep].argmax()
            x0, y0, x1, y1 = out["boxes"][keep][i].float().tolist()
            found.append((x0, y0, x1, y1, out["scores"][keep][i].float().item()))
        else:
            found.append(None)
    return found


def crop(image: Image.Image, box) -> Image.Image:
    """Square crop around box (x0, y0, x1, y1, ...) with a margin, clamped to the image."""
    if box is None:
        return image
    x0, y0, x1, y1 = box[:4]
    w, h = image.size
    side = max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN)
    side = min(max(side, 64), max(w, h))  # never smaller than 64 px, never bigger than the photo
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(cx - side / 2, 0), max(w - side, 0))
    top = min(max(cy - side / 2, 0), max(h - side, 0))
    return image.crop((round(left), round(top), round(min(left + side, w)), round(min(top + side, h))))
