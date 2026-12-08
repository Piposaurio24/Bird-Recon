"""Chile Bird ID: upload a bird photo, get the Chilean species, a fact and its song.

Run locally:   python app/app.py
On Hugging Face Spaces this folder is the whole Space.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from prior import LocationPrior

try:  # present when the exported model was trained on bird crops
    from birdcrop import crop, find_birds, load_detector
except ImportError:
    crop = None

HERE = Path(__file__).resolve().parent

# --- Model ------------------------------------------------------------------------------
# Three kinds of exported model:
#   "bioclip_probe":    frozen BioCLIP image encoder + a linear layer (logistic regression)
#   "bioclip_finetune": BioCLIP image encoder + linear layer, all fine-tuned
#   anything else:   a fine-tuned timm network (e.g. EfficientNet-B0)
ckpt = torch.load(HERE / "model.pt", map_location="cpu")
CLASSES: list[int] = ckpt["classes"]

if ckpt.get("kind") in ("bioclip_probe", "bioclip_finetune"):
    import open_clip

    clip_model, _, transform = open_clip.create_model_and_transforms(ckpt["model"])
    clip_model.eval()
    if ckpt["kind"] == "bioclip_finetune":  # encoder and head both trained on our photos
        state = {k: v.float() for k, v in ckpt["state_dict"].items()}
        clip_model.visual.load_state_dict({k[7:]: v for k, v in state.items() if k.startswith("visual.")})
        weight, bias = state["head.weight"], state["head.bias"]
        MODEL_NAME = "BioCLIP, fine-tuned"
    else:  # frozen encoder + logistic regression
        weight, bias = ckpt["weight"].float(), ckpt["bias"].float()
        MODEL_NAME = "BioCLIP + linear probe"
    head = torch.nn.Linear(weight.shape[1], len(CLASSES))
    head.weight.data, head.bias.data = weight, bias

    def model(x: torch.Tensor) -> torch.Tensor:
        features = torch.nn.functional.normalize(clip_model.encode_image(x), dim=-1)
        return head(features)

else:
    import timm

    net = timm.create_model(ckpt["model"], pretrained=False, num_classes=len(CLASSES))
    net.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    net.eval()
    model = net
    size = ckpt["img_size"]
    transform = T.Compose(
        [
            T.Resize(int(size * 1.14)),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    MODEL_NAME = ckpt["model"]

USE_CROP = bool(ckpt.get("crop")) and crop is not None
detector = load_detector("cpu") if USE_CROP else None

META = json.loads((HERE / "model_meta.json").read_text(encoding="utf-8"))
PRIOR = LocationPrior.from_json((HERE / "prior.json").read_text(encoding="utf-8"))
INFO = pd.read_csv(HERE / "species_info.csv", keep_default_na=False).set_index("taxon_id")

# Approximate latitude of each region's capital: enough for 3-degree latitude bands.
REGIONS = {
    "Arica y Parinacota": -18.5,
    "Tarapacá": -20.2,
    "Antofagasta": -23.6,
    "Atacama": -27.4,
    "Coquimbo": -29.9,
    "Valparaíso": -33.0,
    "Metropolitana": -33.45,
    "O'Higgins": -34.2,
    "Maule": -35.4,
    "Ñuble": -36.6,
    "Biobío": -36.8,
    "La Araucanía": -38.7,
    "Los Ríos": -39.8,
    "Los Lagos": -41.5,
    "Aysén": -45.6,
    "Magallanes": -53.2,
}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
UNKNOWN = "Don't know"

STATUS = {
    "LC": "Least Concern", "NT": "Near Threatened", "VU": "Vulnerable",
    "EN": "Endangered", "CR": "Critically Endangered", "DD": "Data Deficient",
}


def name_of(taxon_id: int) -> str:
    r = INFO.loc[taxon_id]
    return f"{r['name_es']} · {r['name_en']}" if r["name_en"] else r["name_es"]


def exif_hints(path: str) -> tuple[float | None, int | None]:
    """Latitude and month from the photo's EXIF data, when the camera saved them."""
    lat, month = None, None
    try:
        exif = Image.open(path).getexif()
        taken = exif.get_ifd(0x8769).get(36867) or exif.get(306)  # DateTimeOriginal, DateTime
        if taken:
            month = datetime.strptime(str(taken)[:10], "%Y:%m:%d").month
        gps = exif.get_ifd(0x8825)
        if gps and 2 in gps:
            d, m, s = (float(x) for x in gps[2])
            lat = (d + m / 60 + s / 3600) * (-1 if gps.get(1) == "S" else 1)
    except Exception:
        pass
    return lat, month


def whole_sentences(text: str, limit: int) -> str:
    """Up to `limit` characters, ending at a full stop. iNaturalist's Wikipedia summaries
    are themselves cut off mid-sentence ("..."), so never show the tail as it comes."""
    text = text.removesuffix("...").strip()
    if len(text) <= limit and text.endswith("."):
        return text
    # Sentence ends inside the limit, skipping initials such as "Stephen C. Lougheed".
    ends = [m.end() for m in re.finditer(r"(?<! [A-Z])\.(?= )", text[: limit + 1])]
    return text[: ends[-1]] if ends else text[:limit].rsplit(" ", 1)[0] + "…"


def species_card(taxon_id: int, confidence: float) -> str:
    r = INFO.loc[taxon_id]
    lines = [f"## {r['name_es']}", f"*{r['scientific_name']}* · {r['name_en']} · {confidence:.0%} confidence", ""]
    tags = []
    if r["establishment_chile"] == "endemic":
        tags.append("**Endemic to Chile**")
    elif r["establishment_chile"]:
        tags.append(r["establishment_chile"].capitalize() + " in Chile")
    if r["iucn_status"]:
        tags.append(f"IUCN: {STATUS.get(r['iucn_status'], r['iucn_status'])}")
    if r["chile_status"]:
        tags.append(f"Chile: {r['chile_status']}")
    if r["name_mapuche"]:
        tags.append(f"Mapudungun: {r['name_mapuche']}")
    lines += [" · ".join(tags), ""]

    fact = r["fact_en"] or r["summary_en"] or r["summary_es"]
    if fact:
        fact = whole_sentences(fact, 450)
        lines += [fact, ""]
        if not r["fact_en"]:
            lines += ["<sub>From Wikipedia.</sub>", ""]
    lines.append(f"[More on iNaturalist]({r['inat_url']})")
    return "\n".join(lines)


def identify(image_path, region, month_name):
    if image_path is None:
        return {}, "Upload a photo of a bird to start.", None, None, "", None

    exif_lat, exif_month = exif_hints(image_path)
    lat = REGIONS.get(region) if region != UNKNOWN else exif_lat
    month = MONTHS.index(month_name) + 1 if month_name != UNKNOWN else exif_month

    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    image.thumbnail((500, 500))  # the size of the training photos (iNaturalist "medium")
    seen, found = image, None
    if USE_CROP:
        found = find_birds(detector, [image], "cpu")[0]
        seen = crop(image, found)
    with torch.no_grad():
        logp = torch.log_softmax(model(transform(seen)[None]), dim=1)[0].numpy()

    used = []
    if lat is not None or month is not None:
        logp = logp + META["prior_weight"] * np.log(PRIOR.probs(lat, month))
        if lat is not None:
            used.append("region" if region != UNKNOWN else "photo GPS")
        if month is not None:
            used.append("month" if month_name != UNKNOWN else "photo date")
    # Temperature scaling (fitted on validation photos): the ranking is unchanged, but the shown
    # confidence matches how often the model is right. T < 1 because label smoothing made it shy.
    probs = np.exp((logp - logp.max()) / META.get("temperature", 1.0))
    probs /= probs.sum()

    top = np.argsort(-probs)[:5]
    labels = {name_of(CLASSES[i]): float(probs[i]) for i in top}
    best = CLASSES[top[0]]
    r = INFO.loc[best]

    card = species_card(best, float(probs[top[0]]))
    if probs[top[0]] < 0.4:
        card = (
            "> **Not sure.** The top guesses are close: check the list on the right. "
            "If the bird isn't one of the 75 species this model knows, it will still guess one of them.\n\n"
            + card
        )
    context = f"Used {' and '.join(used)} to adjust the guess." if used else "Photo only (no region or month)."
    if USE_CROP:
        context += " Looked at the bird it found (left)." if found else " No bird found by the detector: used the whole photo."
    credits = [f"<sub>{context}"]
    if r["photo_attribution"]:
        credits.append(f"Reference photo: {r['photo_attribution']}")
    if r.get("sound_attribution"):
        credits.append(f"Recording: {r['sound_attribution']}")
    credits = " · ".join(credits) + "</sub>"

    return labels, card, r["photo_url"] or None, r.get("sound_url") or None, credits, seen if found else None


with gr.Blocks(title="Chile Bird ID") as demo:
    gr.Markdown(
        "# Chile Bird ID\n"
        "Upload a photo of a bird seen in Chile. The model names the species out of "
        f"{len(CLASSES)} common Chilean birds, and shows a fact and its song. "
        f"Test accuracy: **{META['test_top1']:.0%}** top-1, **{META['test_top5']:.0%}** top-5 "
        f"on {META['test_photos']:,} photos it never saw. Model: {MODEL_NAME}."
    )
    with gr.Row():
        with gr.Column():
            photo = gr.Image(type="filepath", label="Bird photo", sources=["upload", "webcam", "clipboard"])
            with gr.Row():
                region = gr.Dropdown([UNKNOWN, *REGIONS], value=UNKNOWN, label="Region (optional)")
                month = gr.Dropdown([UNKNOWN, *MONTHS], value=UNKNOWN, label="Month (optional)")
            button = gr.Button("Identify", variant="primary")
            looked_at = gr.Image(label="What the model looked at", interactive=False, height=200, visible=USE_CROP)
        with gr.Column():
            top5 = gr.Label(num_top_classes=5, label="Top 5")
            card = gr.Markdown()
            with gr.Row():
                ref_photo = gr.Image(label="What it looks like", interactive=False, height=220)
                song = gr.Audio(label="Its song", interactive=False)
            credits = gr.Markdown()

    inputs = [photo, region, month]
    outputs = [top5, card, ref_photo, song, credits, looked_at]
    button.click(identify, inputs, outputs)
    for component in inputs:
        component.change(identify, inputs, outputs)

    gr.Markdown(
        "<sub>Photos and recordings: iNaturalist contributors, Creative Commons licenses, credited per result. "
        "Region and month nudge the guess toward birds that are actually seen there at that time of year. "
        "If your photo has GPS and date data, they are used automatically.</sub>"
    )

if __name__ == "__main__":
    demo.launch()
