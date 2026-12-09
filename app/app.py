"""Chile Bird ID: upload a bird photo, get the Chilean species, a fact and its song.

Run locally:   python app/app.py
On Hugging Face Spaces this folder is the whole Space.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from i18n import LANGUAGES, TEXT, UNKNOWN, pick_language
from prior import LocationPrior
from text import whole_sentences

try:  # present when the exported model was trained on bird crops
    from birdcrop import crop, find_bird, load_detector, load_fast_detector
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
# MobileNet first; the slower ResNet-50 only when MobileNet is unsure (see birdcrop.py)
fast_detector = load_fast_detector("cpu") if USE_CROP else None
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


def t(lang: str, key: str, **kw) -> str:
    text = TEXT[lang][key]
    return text.format(**kw) if kw else text


def name_of(taxon_id: int, lang: str) -> str:
    r = INFO.loc[taxon_id]
    if lang == "en" and r["name_en"]:
        return f"{r['name_en']} · {r['name_es']}"
    return f"{r['name_es']} · {r['scientific_name']}"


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


def species_card(taxon_id: int, confidence: float, lang: str) -> str:
    r, text = INFO.loc[taxon_id], TEXT[lang]
    conf = t(lang, "confidence", p=f"{confidence:.0%}")
    if lang == "en" and r["name_en"]:
        lines = [f"## {r['name_en']}", f"*{r['scientific_name']}* · {r['name_es']} in Chile · {conf}", ""]
    else:
        lines = [f"## {r['name_es']}", f"*{r['scientific_name']}* · {r['name_en']} · {conf}", ""]

    tags = []
    if r["establishment_chile"] in ("endemic", "native", "introduced"):
        tags.append(text[r["establishment_chile"]])
    for code, key in ((r["iucn_status"], "iucn"), (r["chile_status"], "chile_status")):
        if code:
            tags.append(t(lang, key, s=text["status"].get(code, code)))
    if r["name_mapuche"]:
        tags.append(t(lang, "mapuche", s=r["name_mapuche"]))
    lines += [" · ".join(tags), ""]

    other = "en" if lang == "es" else "es"
    fact, note = r[f"fact_{lang}"], ""
    if not fact:
        fact, note = r[f"summary_{lang}"], text["from_wikipedia"]
    if not fact:  # no summary in this language: show the other one and say so
        fact, note = r[f"fact_{other}"] or r[f"summary_{other}"], text["other_language"]
    if fact:
        lines += [whole_sentences(fact, 450), ""]
        if note:
            lines += [f"<sub>{note}</sub>", ""]
    links = [f"[{text['inat']}]({r['inat_url']})"]
    if r.get("avesdechile_url"):
        links.append(f"[{text['avesdechile']}]({r['avesdechile_url']})")
    lines.append(" · ".join(links))
    return "\n".join(lines)


def identify(image_path, region, month_value, lang):
    lang = lang if lang in TEXT else "es"
    if image_path is None:
        return {}, t(lang, "start"), None, None, "", None

    exif_lat, exif_month = exif_hints(image_path)
    lat = REGIONS.get(region) if region != UNKNOWN else exif_lat
    month = int(month_value) if month_value not in (None, UNKNOWN) else exif_month

    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    image.thumbnail((500, 500))  # the size of the training photos (iNaturalist "medium")
    seen, found = image, None
    if USE_CROP:
        found = find_bird(fast_detector, detector, image)
        seen = crop(image, found)
    with torch.no_grad():
        logp = torch.log_softmax(model(transform(seen)[None]), dim=1)[0].numpy()

    used = []
    if lat is not None or month is not None:
        logp = logp + META["prior_weight"] * np.log(PRIOR.probs(lat, month))
        if lat is not None:
            used.append(t(lang, "u_region") if region != UNKNOWN else t(lang, "u_gps"))
        if month is not None:
            used.append(t(lang, "u_month") if month_value != UNKNOWN else t(lang, "u_date"))
    # Temperature scaling (fitted on validation photos): the ranking is unchanged, but the shown
    # confidence matches how often the model is right. T < 1 because label smoothing made it shy.
    probs = np.exp((logp - logp.max()) / META.get("temperature", 1.0))
    probs /= probs.sum()

    top = np.argsort(-probs)[:5]
    labels = {name_of(CLASSES[i], lang): float(probs[i]) for i in top}
    best = CLASSES[top[0]]
    r = INFO.loc[best]

    card = species_card(best, float(probs[top[0]]), lang)
    if probs[top[0]] < 0.4:
        card = t(lang, "not_sure", n=len(CLASSES)) + card
    context = t(lang, "used", what=t(lang, "and").join(used)) if used else t(lang, "photo_only")
    if USE_CROP:
        context += t(lang, "crop_found") if found else t(lang, "crop_none")
    credits = [f"<sub>{context}"]
    if r["photo_attribution"]:
        credits.append(t(lang, "ref_credit", s=r["photo_attribution"]))
    if r.get("sound_attribution"):
        credits.append(t(lang, "song_credit", s=r["sound_attribution"]))
    credits = " · ".join(credits) + "</sub>"

    return labels, card, r["photo_url"] or None, r.get("sound_url") or None, credits, seen if found else None


def region_choices(lang: str) -> list[tuple[str, str]]:
    return [(t(lang, "unknown"), UNKNOWN), *((name, name) for name in REGIONS)]


def month_choices(lang: str) -> list[tuple[str, str]]:
    return [(t(lang, "unknown"), UNKNOWN), *((m, str(i)) for i, m in enumerate(TEXT[lang]["months"], 1))]


def intro(lang: str) -> str:
    photos = f"{META['test_photos']:,}".replace(",", "." if lang == "es" else ",")
    return t(lang, "intro", n=len(CLASSES), top1=f"{META['test_top1']:.0%}", top5=f"{META['test_top5']:.0%}",
             photos=photos, model=MODEL_NAME if lang == "en" else
             MODEL_NAME.replace("fine-tuned", "ajustado con fotos de Chile").replace("linear probe", "capa lineal"))


START = "es"  # replaced on page load by the browser's preferred language

with gr.Blocks(title="Chile Bird ID") as demo:
    lang = gr.Radio(LANGUAGES, value=START, label="Idioma · Language")
    header = gr.Markdown(intro(START))
    with gr.Row():
        with gr.Column():
            photo = gr.Image(type="filepath", label=t(START, "photo"), sources=["upload", "webcam", "clipboard"])
            with gr.Row():
                region = gr.Dropdown(region_choices(START), value=UNKNOWN, label=t(START, "region"))
                month = gr.Dropdown(month_choices(START), value=UNKNOWN, label=t(START, "month"))
            button = gr.Button(t(START, "identify"), variant="primary")
            looked_at = gr.Image(label=t(START, "looked_at"), interactive=False, height=200, visible=USE_CROP)
        with gr.Column():
            top5 = gr.Label(num_top_classes=5, label=t(START, "top5"))
            card = gr.Markdown()
            with gr.Row():
                ref_photo = gr.Image(label=t(START, "ref_photo"), interactive=False, height=220)
                song = gr.Audio(label=t(START, "song"), interactive=False)
            credits = gr.Markdown()
    footer = gr.Markdown(t(START, "footer"))

    def relabel(lang_code: str):
        return (
            intro(lang_code),
            gr.update(label=t(lang_code, "photo")),
            gr.update(choices=region_choices(lang_code), label=t(lang_code, "region")),
            gr.update(choices=month_choices(lang_code), label=t(lang_code, "month")),
            gr.update(value=t(lang_code, "identify")),
            gr.update(label=t(lang_code, "looked_at")),
            gr.update(label=t(lang_code, "top5")),
            gr.update(label=t(lang_code, "ref_photo")),
            gr.update(label=t(lang_code, "song")),
            t(lang_code, "footer"),
        )

    def browser_language(request: gr.Request):
        return pick_language(request.headers.get("accept-language") if request else None)

    inputs = [photo, region, month, lang]
    outputs = [top5, card, ref_photo, song, credits, looked_at]
    translated = [header, photo, region, month, button, looked_at, top5, ref_photo, song, footer]
    button.click(identify, inputs, outputs)
    for component in (photo, region, month):
        component.change(identify, inputs, outputs)
    lang.change(relabel, lang, translated).then(identify, inputs, outputs)
    demo.load(browser_language, None, lang)

if __name__ == "__main__":
    demo.launch()
