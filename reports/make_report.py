"""Build the results-so-far PDF. Usage: python make_report.py <repo> <out.pdf>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
HERE = Path(__file__).resolve().parent
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

eff = json.loads((REPO / "runs/effnet_b0/metrics.json").read_text())
bio = json.loads((REPO / "runs/bioclip/metrics.json").read_text())
hist = pd.read_csv(REPO / "runs/effnet_b0/history.csv")
per = pd.read_csv(REPO / "runs/effnet_b0/per_species.csv")
pairs = pd.read_csv(REPO / "runs/effnet_b0/confused_pairs.csv")
splits = pd.read_csv(REPO / "data/processed/splits.csv")
info = pd.read_csv(REPO / "data/processed/species_info.csv")
es_name = dict(zip(info["name_en"], info["name_es"]))

models = [
    ("BioCLIP zero-shot", "no training", bio["zero_shot"]),
    ("EfficientNet-B0 fine-tuned", "15 epochs, ~30 min GPU", eff["image_only"] | {"with_prior": eff["with_prior"]}),
    ("BioCLIP + linear probe", "logistic regression, ~2 min", bio["linear_probe"]),
]

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})

# --- Chart 1: model comparison --------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 2.7))
h = 0.36
for i, (name, _, m) in enumerate(models):
    for j, (val, color) in enumerate([(m["top1"], BLUE), (m["with_prior"]["top1"], ORANGE)]):
        y = i + (h / 2 + 0.02) * (1 if j == 0 else -1)
        ax.barh(y, val * 100, height=h, color=color, edgecolor="white", linewidth=1)
        ax.text(val * 100 + 0.8, y, f"{val:.1%}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(models)), [m[0] for m in models])
ax.set_xlim(0, 100)
ax.set_xlabel("Top-1 accuracy on the test set (%)")
ax.xaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
          labels=["Photo only", "Photo + region & month"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
          frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "models.png", dpi=220)

# --- Chart 2: training curve -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 2.4))
for col, color, label in [("val_top5", ORANGE, "Top-5"), ("val_top1", BLUE, "Top-1")]:
    ax.plot(hist["epoch"], hist[col] * 100, color=color, linewidth=2, marker="o", markersize=4)
    last = hist[col].iloc[-1] * 100
    ax.text(hist["epoch"].iloc[-1] + 0.3, last, f"{label} {last:.1f}%", va="center", fontsize=8.5, color=INK)
ax.set_xlim(0.5, 17.5)
ax.set_ylim(55, 95)
ax.set_xticks(range(1, 16))
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation accuracy (%)")
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "training.png", dpi=220)

# --- PDF ---------------------------------------------------------------------------------------
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=11, textColor=colors.HexColor(MUTED))
h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, alignment=TA_LEFT,
                    textColor=INK, spaceAfter=2)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=INK,
                    spaceBefore=10, spaceAfter=5)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)


def table(rows, widths, align_right_from=1):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(MUTED)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
        ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def img(path, width):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


pct = lambda v: f"{v:.1%}"
W = A4[0] - 36 * mm
best = bio["linear_probe"]
story = [
    Paragraph("Chile Bird ID: results so far", h1),
    Paragraph("Photo in, Chilean bird species out. 75 species, 29,073 iNaturalist photos. Status as of 8 December 2026.",
              small),
    Spacer(1, 8),
    Paragraph("Summary", h2),
    Paragraph(f"<b>The best model so far is BioCLIP + a linear probe: {pct(best['top1'])} top-1 and {pct(best['top5'])} "
              f"top-5 on {eff['test_photos']:,} test photos</b> it never saw, {pct(best['with_prior']['top1'])} with region "
              "and month. It beats the fine-tuned EfficientNet-B0 "
              f"({pct(eff['image_only']['top1'])}) by about 7 points while training in about 2 minutes instead of 30.",
              bullet, bulletText="•"),
    Paragraph("BioCLIP was pretrained on 10 million images of living things, so it already separates species well. "
              f"Even with no training at all (zero-shot) it reaches {pct(bio['zero_shot']['top1'])}.", bullet,
              bulletText="•"),
    Paragraph(f"Knowing the region and month adds 1–2 points to every model. On its own it is a weak guess "
              f"({pct(eff['prior_alone']['top1'])} top-1), but it breaks ties between look-alikes.", bullet,
              bulletText="•"),
    Paragraph("Most remaining errors are photos with no usable view of the bird: a speck in the sky, a shot through "
              "binoculars, a feather, footprints. Cropping to the bird with an object detector is running now.",
              bullet, bulletText="•"),
    Paragraph("Model comparison", h2),
    img(HERE / "models.png", W),
    Spacer(1, 4),
    table([["Model", "Training", "Top-1", "Top-5", "Top-1 + region & month"]] + [
        [n, t, pct(m["top1"]), pct(m["top5"]), pct(m["with_prior"]["top1"])] for n, t, m in models
    ], [55 * mm, 45 * mm, 18 * mm, 18 * mm, 38 * mm], align_right_from=2),
    Spacer(1, 4),
    Paragraph("All models are scored once on the same held-out test set. The region & month weight is chosen on the "
              "validation set, never on the test set.", small),
    Paragraph("Data", h2),
    table([
        ["", "Photos", "Sightings"],
        *[[s.capitalize(), f"{(splits['split'] == s).sum():,}", f"{splits.loc[splits['split'] == s, 'observation_id'].nunique():,}"]
          for s in ("train", "val", "test")],
        ["Total", f"{len(splits):,}", f"{splits['observation_id'].nunique():,}"],
    ], [40 * mm, 30 * mm, 30 * mm]),
    Spacer(1, 4),
    Paragraph("The 75 most-observed bird species in Chile on iNaturalist, 300 research-grade sightings each, up to 2 "
              "Creative Commons photos per sighting. The split is made <b>by sighting, not by photo</b>: two photos of "
              "the same bird never end up on both sides, which would inflate the test score.", body),
    PageBreak(),
    Paragraph("Training: EfficientNet-B0", h2),
    img(HERE / "training.png", W),
    Paragraph("Fine-tuned from ImageNet weights on an RTX 4050 laptop GPU, about 2 minutes per epoch. Validation "
              "accuracy levels off after epoch 10. The test score (77.5%) matches validation (76.7%), so there is "
              "no sign of overfitting or leakage.", body),
    Paragraph("Where the model struggles (EfficientNet-B0)", h2),
]

hard = per.head(8)
conf = pairs.head(8)
left = table([["Hardest species", "Top-1"]] + [[f"{es_name.get(r.name, r.name)} ({r.name})", pct(r.top1)]
                                              for r in hard.itertuples()], [70 * mm, 14 * mm])
right = table([["True species", "Guessed as", "Times"]] + [[r.true, r.predicted, str(r.count)] for r in conf.itertuples()],
              [36 * mm, 36 * mm, 12 * mm], align_right_from=2)
story += [
    Table([[left, right]], colWidths=[W / 2, W / 2], style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                                                             ("LEFTPADDING", (0, 0), (-1, -1), 0)]),
    Spacer(1, 4),
    Paragraph("The hardest species are birds of prey, often photographed as distant silhouettes. The most-confused "
              "pairs are real look-alikes that birders also mix up: the two sierra-finches, the two yellow-billed "
              "ducks, cowbird vs. blackbird, the two hummingbirds.", body),
    KeepTogether([
        Paragraph("What the worst errors look like", h2),
        img(HERE / "worst.jpg", W),
        Spacer(1, 3),
        Paragraph("24 validation photos where the true species is not even in the model's top 5. Most are not a clear "
                  "view of a bird: cows in a field, a feather, footprints in sand, specks in the sky, shots through "
                  "binoculars. They are valid evidence on iNaturalist but unfair to an image classifier.", small),
    ]),
    Paragraph("In progress and next", h2),
    Paragraph("<b>Detect, then classify (running):</b> a Faster R-CNN detector finds the bird in each of the 29k photos; "
              "both models are then re-scored on crops around the bird.", bullet, bulletText="•"),
    Paragraph("<b>Pick the winner for the demo:</b> most likely BioCLIP + linear probe (about 1 second per photo on CPU).",
              bullet, bulletText="•"),
    Paragraph("<b>Web demo:</b> a Gradio app is built and tested. It shows the top 5, the Chilean name, conservation "
              "status, a fact, a reference photo and the song (68 of 75 species).", bullet, bulletText="•"),
    Paragraph("<b>Ship:</b> README with results, model card, deploy to Hugging Face Spaces once the GitHub repo exists.",
              bullet, bulletText="•"),
    Spacer(1, 8),
    Paragraph("Photos: iNaturalist contributors, Creative Commons licenses (76% CC BY-NC), credited per photo in the "
              "project data.", small),
]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                        bottomMargin=16 * mm, title="Chile Bird ID: results so far", author="Chile Bird ID")
doc.build(story)
print("->", OUT)
