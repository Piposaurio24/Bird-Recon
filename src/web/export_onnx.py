"""Export the app's three networks to ONNX so the app can run in a web browser (web/).

    classifier.onnx   BioCLIP image encoder + linear head: [1, 3, 224, 224] normalised crop -> 75 logits
    det_fast.onnx     MobileNet-v3 Faster R-CNN: [3, H, W] image in 0..1 -> boxes, labels, scores
    det_slow.onnx     ResNet-50 FPN v2 Faster R-CNN: same, used only when MobileNet is unsure

Weights are then stored smaller, because every visitor downloads them:
    --weights fp16   16-bit floats, turned back into 32-bit when the model loads (about half the size)
    --weights int8   8-bit integers with one scale per output channel (about a quarter)
The arithmetic stays 32-bit either way; only the stored numbers are rounded.
Check what rounding costs with web/check/accuracy.mjs before choosing.

Usage: python src/web/export_onnx.py [--weights fp32|fp16|int8] [--out web/models]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import torchvision
from PIL import Image
import torch
from onnx import helper, numpy_helper
from torchvision.models import detection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.birdcrop import load_detector, load_fast_detector  # noqa: E402
from paths import IMAGES_DIR, ROOT, SPLITS_CSV  # noqa: E402

MIN_ELEMENTS = 4096  # smaller tensors (biases, norms) stay 32-bit: they are tiny and sensitive


class Classifier(torch.nn.Module):
    def __init__(self, ckpt):
        super().__init__()
        import open_clip

        clip_model = open_clip.create_model(ckpt["model"])
        state = {k: v.float() for k, v in ckpt["state_dict"].items()}
        clip_model.visual.load_state_dict({k[7:]: v for k, v in state.items() if k.startswith("visual.")})
        self.visual = clip_model.visual
        self.head = torch.nn.Linear(state["head.weight"].shape[1], state["head.weight"].shape[0])
        self.head.weight.data, self.head.bias.data = state["head.weight"], state["head.bias"]

    def forward(self, x):
        return self.head(torch.nn.functional.normalize(self.visual(x), dim=-1))


class Detector(torch.nn.Module):
    def __init__(self, det):
        super().__init__()
        self.det = det

    def forward(self, image):
        out = self.det([image])[0]
        return out["boxes"], out["labels"], out["scores"]


def _decode(self, rel_codes, boxes):
    """torchvision's BoxCoder.decode, with the box count read from the tensor's shape. The original
    adds the counts up in Python, so the export records whatever count the example photo had; MobileNet's
    count varies (it drops weak proposals), so its export broke on most photos. Same arithmetic."""
    concat = torch.cat(boxes, dim=0)
    per_box = rel_codes.shape[-1]
    pred = self.decode_single(rel_codes.reshape(concat.shape[0], per_box), concat)
    return pred.reshape(concat.shape[0], per_box // 4, 4)


detection._utils.BoxCoder.decode = _decode


def export(module, example, path: Path, dynamic_axes, inputs, outputs):
    torch.onnx.export(module.eval(), example, str(path), dynamo=False, opset_version=17, input_names=inputs,
                      output_names=outputs, dynamic_axes=dynamic_axes, do_constant_folding=True)


def shrink(path: Path, mode: str) -> None:
    """Store large float weights as fp16 or per-channel int8, with nodes that restore fp32 at run time."""
    if mode == "fp32":
        return
    model = onnx.load(str(path))
    graph = model.graph
    users = {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    keep, new_nodes = [], []
    for init in graph.initializer:
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.size < MIN_ELEMENTS:
            keep.append(init)
            continue
        stored = init.name + "_q"
        if mode == "fp16":
            keep.append(numpy_helper.from_array(w.astype(np.float16), stored))
            new_nodes.append(helper.make_node("Cast", [stored], [init.name], to=onnx.TensorProto.FLOAT))
        else:  # int8, symmetric, one scale per slice along axis 0
            flat = w.reshape(w.shape[0], -1) if w.ndim > 1 else w.reshape(1, -1)
            scale = np.abs(flat).max(axis=1) / 127.0
            scale[scale == 0] = 1.0
            q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8).reshape(w.shape)
            keep += [numpy_helper.from_array(q, stored),
                     numpy_helper.from_array(scale.astype(np.float32) if w.ndim > 1 else scale[:1].astype(np.float32).reshape(()), stored + "_scale")]
            attrs = {"axis": 0} if w.ndim > 1 else {}
            new_nodes.append(helper.make_node("DequantizeLinear", [stored, stored + "_scale"], [init.name], **attrs))
    del graph.initializer[:]
    graph.initializer.extend(keep)
    old = list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes + old)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="int8", choices=["fp32", "fp16", "int8"])
    p.add_argument("--out", default=str(ROOT / "web" / "models"))
    p.add_argument("--only", help="comma-separated: classifier,det_fast,det_slow")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else {"classifier", "det_fast", "det_slow"}

    if "classifier" in only:
        ckpt = torch.load(ROOT / "app" / "model.pt", map_location="cpu", weights_only=False)
        export(Classifier(ckpt), (torch.zeros(1, 3, 224, 224),), out / "classifier.onnx", None, ["crop"], ["logits"])
        shrink(out / "classifier.onnx", args.weights)
    # A real photo, so the export follows the path where proposals and birds are found.
    photo = Image.open(IMAGES_DIR / pd.read_csv(SPLITS_CSV).query("split == 'train'").iloc[0]["path"]).convert("RGB")
    photo.thumbnail((500, 500))
    image = torchvision.transforms.functional.to_tensor(photo)
    axes = {"image": {1: "height", 2: "width"}, "boxes": {0: "n"}, "labels": {0: "n"}, "scores": {0: "n"}}
    for name, load in (("det_fast", load_fast_detector), ("det_slow", load_detector)):
        if name in only:
            export(Detector(load("cpu")), (image,), out / f"{name}.onnx", axes, ["image"], ["boxes", "labels", "scores"])
            shrink(out / f"{name}.onnx", args.weights)
    for f in sorted(out.glob("*.onnx")):
        print(f"{f.name:18s} {f.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
