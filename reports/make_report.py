"""Build the results PDF from results/ and runs/.

Usage: python reports/make_report.py <repo> <out.pdf> <worst-errors.jpg>
The worst-errors sheet is rendered separately (it needs the images).
"""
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
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPO, OUT, WORST = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TMP = WORST.parent
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

cmp_ = pd.read_csv(REPO / "results/comparison.csv")
final = cmp_[cmp_.run == "bioclip_probe_crop"].iloc[0]
eff_whole = cmp_[cmp_.run == "effnet_b0"].iloc[0]
per = pd.read_csv(REPO / "results/bioclip_probe_crop/per_species.csv")
pairs = pd.read_csv(REPO / "results/bioclip_probe_crop/confused_pairs.csv")
per_eff = pd.read_csv(REPO / "results/effnet_b0/per_species.csv").set_index("taxon_id")
h_whole = pd.read_csv(REPO / "results/effnet_b0/history.csv")
h_crop = pd.read_csv(REPO / "results/effnet_b0_crop/history.csv")
prior_alone = json.loads((REPO / "results/effnet_b0/metrics.json").read_text())["prior_alone"]["top1"]
splits = pd.read_csv(REPO / "data/processed/splits.csv")
boxes = pd.read_csv(REPO / "data/processed/boxes.csv")
info = pd.read_csv(REPO / "data/processed/species_info.csv")
es_name = dict(zip(info["name_en"], info["name_es"]))
models = ["BioCLIP zero-shot", "EfficientNet-B0 fine-tuned", "BioCLIP + linear probe"]

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})


def clean(ax, grid_axis):
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# --- Chart 1: whole photo vs cropped, per model ---------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 2.7))
h = 0.36
for i, model in enumerate(models):
    for j, (inp, color) in enumerate([("whole photo", BLUE), ("cropped to bird", ORANGE)]):
        v = cmp_[(cmp_.model == model) & (cmp_.input == inp)].top1.iloc[0] * 100
        y = i + (h / 2 + 0.02) * (1 if j == 0 else -1)
        ax.barh(y, v, height=h, color=color, edgecolor="white", linewidth=1)
        ax.text(v + 0.8, y, f"{v:.1f}%", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(models)), models)
ax.set_xlim(0, 100)
ax.set_xlabel("Top-1 accuracy on the test set (%), photo only")
clean(ax, "x")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
          labels=["Whole photo", "Cropped to the detected bird"], loc="lower left", bbox_to_anchor=(0, 1.0),
          ncol=2, frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(TMP / "models.png", dpi=220)
plt.close(fig)

# --- Chart 2: EfficientNet training, whole vs crop ----------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 2.3))
for hist, color, label in [(h_crop, ORANGE, "Cropped"), (h_whole, BLUE, "Whole photo")]:
    ax.plot(hist["epoch"], hist["val_top1"] * 100, color=color, linewidth=2, marker="o", markersize=4)
    last = hist["val_top1"].iloc[-1] * 100
    ax.text(hist["epoch"].iloc[-1] + 0.3, last, f"{label} {last:.1f}%", va="center", fontsize=8.5, color=INK)
ax.set_xlim(0.5, 18.5)
ax.set_ylim(55, 90)
ax.set_xticks(range(1, 16))
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation top-1 (%)")
clean(ax, "y")
fig.tight_layout()
fig.savefig(TMP / "training.png", dpi=220)
plt.close(fig)

# --- PDF ------------------------------------------------------------------------------------------
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=11, textColor=colors.HexColor(MUTED))
h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, alignment=TA_LEFT,
                    textColor=INK, spaceAfter=2)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=INK,
                    spaceBefore=10, spaceAfter=5)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)


def table(rows, widths, align_right_from=1, bold_row=None):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(MUTED)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
        ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if bold_row is not None:
        style.append(("FONT", (0, bold_row), (-1, bold_row), "Helvetica-Bold", 8.5))
    t.setStyle(TableStyle(style))
    return t


def img(path, width):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


pct = lambda v: f"{v:.1%}"
W = A4[0] - 36 * mm
found = boxes.drop_duplicates("photo_id")["score"].notna().mean()
n_test = int((splits.split == "test").sum())
rows = [["Model", "Input", "Top-1", "Top-5", "Top-1 + region & month"]]
for r in cmp_.itertuples():
    rows.append([r.model, r.input, pct(r.top1), pct(r.top5), pct(r.top1_with_prior)])

story = [
    Paragraph("Chile Bird ID: results", h1),
    Paragraph("Photo in, Chilean bird species out. 75 species, 29,046 iNaturalist photos. 8 December 2026.", small),
    Spacer(1, 8),
    Paragraph("Summary", h2),
    Paragraph(f"<b>Final model: find the bird, crop to it, then BioCLIP + a linear probe. {pct(final.top1)} top-1 and "
              f"{pct(final.top5)} top-5 on {n_test:,} test photos</b> it never saw; {pct(final.top1_with_prior)} with "
              f"region and month. The first model this morning, a fine-tuned EfficientNet-B0 on whole photos, scored "
              f"{pct(eff_whole.top1)}.", bullet, bulletText="•"),
    Paragraph("<b>The pretrained model mattered most.</b> A logistic regression on frozen BioCLIP features (BioCLIP was "
              "trained on 10 million images of living things) beats fully fine-tuning an ImageNet model by about 7 "
              "points, and fits in 5 seconds instead of 30 minutes of GPU training.", bullet, bulletText="•"),
    Paragraph(f"<b>Finding the bird first adds 2.6 to 5.8 points to every model.</b> A COCO-pretrained detector finds a "
              f"bird in {found:.0%} of photos; the classifier then sees a close-up instead of a speck.", bullet,
              bulletText="•"),
    Paragraph(f"<b>Region and month add about 1.5 points.</b> Alone they are a weak guess ({pct(prior_alone)} top-1), "
              "but they break ties between look-alikes.", bullet, bulletText="•"),
    Paragraph("Model comparison", h2),
    img(TMP / "models.png", W),
    Spacer(1, 4),
    table(rows, [50 * mm, 30 * mm, 18 * mm, 18 * mm, 38 * mm], align_right_from=2, bold_row=len(rows) - 1),
    Spacer(1, 4),
    Paragraph(f"Every model is scored once on the same held-out test set ({n_test:,} photos, "
              f"{splits.loc[splits.split == 'test', 'observation_id'].nunique():,} sightings). Settings such as the "
              "region & month weight are chosen on the validation set, never on the test set.", small),
    PageBreak(),
    Paragraph("Data and split", h2),
    table([
        ["", "Photos", "Sightings"],
        *[[s.capitalize(), f"{(splits['split'] == s).sum():,}",
           f"{splits.loc[splits['split'] == s, 'observation_id'].nunique():,}"] for s in ("train", "val", "test")],
        ["Total", f"{len(splits):,}", f"{splits['observation_id'].nunique():,}"],
    ], [40 * mm, 30 * mm, 30 * mm]),
    Spacer(1, 4),
    Paragraph("The 75 most-observed bird species in Chile on iNaturalist, 300 research-grade sightings each, up to 2 "
              "Creative Commons photos per sighting. The split is <b>by sighting, not by photo</b>, so two photos of "
              "the same bird never land on both sides. A data check found 13 photos attached to several sightings "
              "(mixed flocks, sometimes different species), 6 of them in two splits. They were removed, every "
              "experiment was re-run, and a test now guards the split.", body),
    Paragraph("Training: EfficientNet-B0, whole photo vs. cropped", h2),
    img(TMP / "training.png", W),
    Paragraph("Fine-tuned from ImageNet on an RTX 4050 laptop GPU, about 2 minutes per epoch. Cropping lifts the whole "
              "curve by about 8 points of validation accuracy. Test scores track validation closely, so there is no sign of overfitting.", body),
    Paragraph("Where the final model still struggles", h2),
]
hardest = table([["Hardest species for the final model", "Final model", "EfficientNet, whole photo"]] + [
    [f"{es_name.get(r.name, r.name)} ({r.name})", pct(r.top1), pct(per_eff.loc[r.taxon_id, "top1"])]
    for r in per.head(8).itertuples()], [86 * mm, 30 * mm, 44 * mm])
confused = table([["True species", "Guessed as", "Times"]] + [[r.true, r.predicted, str(r.count)]
                                                             for r in pairs.head(6).itertuples()],
                 [70 * mm, 70 * mm, 20 * mm], align_right_from=2)
story += [
    hardest,
    Spacer(1, 8),
    confused,
    Spacer(1, 4),
    Paragraph("Top-1 accuracy per species on the test set. The hard cases "
              "are look-alikes that birders also confuse: the two sierra-finches, blackbird vs. cowbird, and the large "
              "hawks and eagles, often photographed as distant silhouettes.", small),
    KeepTogether([
        Paragraph("What the final model gets wrong", h2),
        img(WORST, W),
        Spacer(1, 3),
        Paragraph("24 random validation photos where the true species is not in the top 5, shown as the crop the model "
                  "saw. Three kinds of error remain: <b>no usable view</b> (feathers, a speck in the sky, shots through "
                  "binoculars); <b>the wrong bird in frame</b> (the detector picked another bird, or the photo shows a "
                  "different species, such as egrets labeled Tiuque or a gull labeled Zarapito, probably extra photos "
                  "of a sighting); and <b>real look-alikes</b>.", small),
    ]),
    Paragraph("Next", h2),
    Paragraph("<b>Deploy</b> the Gradio app (top 5, Chilean name, conservation status, fact, reference photo, song, and "
              "the crop it looked at; about 2 s per photo on CPU) to Hugging Face Spaces once the GitHub repo exists.",
              bullet, bulletText="•"),
    Paragraph("<b>Check facts by hand</b> and add Mapudungun names; both are marked unverified in the species table.",
              bullet, bulletText="•"),
    Paragraph("<b>Possible improvements:</b> fine-tune BioCLIP end to end, drop photos whose detected bird disagrees "
              "with the label, and add an \"unknown bird\" answer for species outside the 75.", bullet, bulletText="•"),
    Spacer(1, 8),
    Paragraph("Photos: iNaturalist contributors, Creative Commons licenses (76% CC BY-NC), credited per photo in the "
              "project data. BioCLIP: Stevens et al., CVPR 2024.", small),
]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                        bottomMargin=16 * mm, title="Chile Bird ID: results", author="Chile Bird ID")
doc.build(story)
print("->", OUT)
