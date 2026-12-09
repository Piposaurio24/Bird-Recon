"""Two-page results summary from results/.

Usage: python reports/make_summary.py <repo> <out.pdf>
"""
import json
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
TMP = Path(tempfile.mkdtemp())
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
FINAL, PROBE = "bioclip_ft_crop", "bioclip_probe_crop"

cmp_ = pd.read_csv(REPO / "results/comparison.csv")
final = cmp_[cmp_.run == FINAL].iloc[0]
probe = cmp_[cmp_.run == PROBE].iloc[0]
hist = pd.read_csv(REPO / f"results/{FINAL}/history.csv")
wise = pd.read_csv(REPO / f"results/{FINAL}/wise_ft.csv")
pairs = pd.read_csv(REPO / f"results/{FINAL}/confused_pairs.csv")
per_ft = pd.read_csv(REPO / f"results/{FINAL}/per_species.csv").set_index("taxon_id")
per_pr = pd.read_csv(REPO / f"results/{PROBE}/per_species.csv").set_index("taxon_id")
prior_alone = json.loads((REPO / f"results/{FINAL}/metrics.json").read_text())["prior_alone"]["top1"]
ana = json.loads((REPO / f"results/{FINAL}/analysis.json").read_text())
ci, gci = ana["bootstrap_95ci"]["finetuned_top1"], ana["bootstrap_95ci"]["gain"]
sel = pd.DataFrame(ana["selective"])
gain = (per_ft.top1 - per_pr.top1)
models = ["BioCLIP zero-shot", "EfficientNet-B0 fine-tuned", "BioCLIP + linear probe", "BioCLIP fine-tuned end to end"]

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})

# Last frame of the README demo GIF
from PIL import Image as PILImage, ImageSequence  # noqa: E402

_gif = PILImage.open(REPO / "docs/demo.gif")
_frames = [f.convert("RGB") for f in ImageSequence.Iterator(_gif)]
_frames[-2].save(TMP / "demo_en.png")  # result in English, then the same result after switching to Spanish
_frames[-1].save(TMP / "demo_es.png")
demo_w, demo_h = _frames[-1].size

# Chart: top-1 per model; colour = input (whole photo / cropped). The new model only ran on crops.
fig, ax = plt.subplots(figsize=(6.6, 2.9))
h = 0.36
for i, model in enumerate(models):
    for j, (inp, color) in enumerate([("whole photo", BLUE), ("cropped to bird", ORANGE)]):
        row = cmp_[(cmp_.model == model) & (cmp_.input == inp)]
        if row.empty:
            continue
        v = row.top1.iloc[0] * 100
        y = i + (h / 2 + 0.02) * (1 if j == 0 else -1)
        ax.barh(y, v, height=h, color=color, edgecolor="white", linewidth=1, label=inp if i == 0 else None)
        bold = model == models[-1]
        ax.text(v + 0.8, y, f"{v:.1f}%", va="center", fontsize=8.5, color=INK, fontweight="bold" if bold else None)
ax.set_yticks(range(len(models)), models)
ax.set_xlim(50, 100)
ax.set_xlabel("Top-1 accuracy on 4,362 test photos (%)")
ax.xaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(TMP / "models.png", dpi=200)
plt.close(fig)

# Chart: validation top-1 per epoch, against the starting point (one series -> no legend)
fig, ax = plt.subplots(figsize=(3.2, 2.3))
ep = [0] + hist.epoch.tolist()
start_val = json.loads((REPO / f"results/{PROBE}/metrics.json").read_text())["val_top1_by_weight"]["0.0"] * 100
val = [start_val] + (hist.val_top1 * 100).tolist()
ax.plot(ep, val, color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor="white")
ax.annotate(f"{val[0]:.1f}% start", (0, val[0]), textcoords="offset points", xytext=(6, -4), fontsize=8, color=MUTED)
b = int(hist.val_top1.idxmax())
ax.annotate(f"{val[b + 1]:.1f}% best", (ep[b + 1], val[b + 1]), textcoords="offset points", xytext=(-14, 8), fontsize=8)
ax.set_xticks(ep)
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation top-1 (%)")
ax.set_ylim(87, 92.5)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(TMP / "curve.png", dpi=200)
plt.close(fig)

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=INK)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11, textColor=MUTED)
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=18, leading=22, spaceAfter=2)
h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=4)
cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11)
big = ParagraphStyle("big", parent=body, fontName="Helvetica-Bold", fontSize=26, leading=30, textColor=BLUE)


def table(rows, widths, bold_row=None):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5), ("FONT", (0, 1), (-1, -1), "Helvetica", 8.5),
             ("TEXTCOLOR", (0, 0), (-1, 0), MUTED), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(MUTED)),
             ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor(GRID)), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if bold_row is not None:
        style.append(("FONT", (0, bold_row), (-1, bold_row), "Helvetica-Bold", 8.5))
    t.setStyle(TableStyle(style))
    return t


pct = lambda v: f"{v * 100:.1f}%"  # noqa: E731
story = [
    Paragraph("Chile Bird ID: results summary", h1),
    Paragraph("8 December 2026 &middot; 75 Chilean bird species &middot; 29,046 iNaturalist photos", small),
    Spacer(1, 8),
    Table([[Paragraph(pct(final.top1), big), Paragraph(pct(final.top1_with_prior), big), Paragraph(pct(final.top5), big)],
           [Paragraph("of test photos named correctly<br/>(best model, photo only)", small),
            Paragraph("with the region and month<br/>of the sighting added", small),
            Paragraph("have the right species<br/>among the top 5 guesses", small)]],
          colWidths=[58 * mm] * 3, hAlign="LEFT",
          style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]),
    Paragraph("Best model: a bird detector crops each photo to the bird, then BioCLIP (a model pretrained on "
              "10 million images of living things), <b>fine-tuned end to end on our photos</b>, names the species. "
              f"That is {(final.top1 - probe.top1) * 100:.1f} points better than the previous best, which kept "
              f"BioCLIP frozen and trained only a final layer ({pct(probe.top1)}). Test photos come from sightings "
              "no model saw in training, and they were scored once. "
              f"95% interval: {pct(ci[0])} to {pct(ci[1])}; gain over the frozen model: "
              f"+{gci[0] * 100:.1f} to +{gci[1] * 100:.1f} points (bootstrap over sightings).", body),
    Paragraph("All models compared", h2),
    Image(str(TMP / "models.png"), width=170 * mm, height=170 * mm * 2.9 / 6.6),
    Spacer(1, 4),
]
rows = [["Model", "Input", "Top-1", "Top-5", "Top-1 + region/month"]]
for r in cmp_.itertuples():
    rows.append([r.model, r.input, pct(r.top1), pct(r.top5), pct(r.top1_with_prior)])
t = table(rows, [55 * mm, 30 * mm, 20 * mm, 20 * mm, 38 * mm], bold_row=len(rows) - 1)
t.setStyle(TableStyle([("ALIGN", (1, 0), (1, -1), "LEFT")]))
story.append(t)

story += [
    Paragraph("What we learned", h2),
    Paragraph("&bull; <b>The starting model mattered most.</b> Even frozen, BioCLIP beats a fully fine-tuned "
              "ImageNet EfficientNet-B0 (86.9% vs 83.5% on crops).", body),
    Paragraph(f"&bull; <b>Fine-tuning it carefully adds {(final.top1 - probe.top1) * 100:.1f} more points.</b> "
              f"{(gain > 0).sum()} of 75 species improved and {(gain < 0).sum()} got worse, six of them by a single test photo. The gains are "
              "on look-alikes that a frozen model mixes up.", body),
    Paragraph("&bull; <b>Find the bird first.</b> Cropping to the detected bird helps every model by 2.6 to 5.8 points.", body),
    Paragraph(f"&bull; <b>Where and when helps a little.</b> Region and month alone name only {pct(prior_alone)} "
              "of birds, but added to an image model they lift top-1 by 1 to 3 points.", body),
]

# --- Page 2: the fine-tune ---------------------------------------------------------------------
story += [
    Paragraph("How BioCLIP was fine-tuned", h2),
    Paragraph("Every weight of BioCLIP's image encoder (86M parameters) was trained on the 20,353 cropped "
              "training photos, with three safeguards so the new task does not erase what BioCLIP already knows:", body),
    Paragraph("&bull; <b>Start from the linear probe</b> (LP-FT): training begins at 88.1% validation accuracy, "
              "not from a random classifier.", body),
    Paragraph("&bull; <b>Layer-wise learning rates:</b> the top block learns at 3e-5 and each block below at 0.75&times; "
              "the one above, so early layers (edges, textures) barely move.", body),
    Paragraph("&bull; <b>WiSE-FT check:</b> blends of the original and fine-tuned weights were scored on validation. "
              "The pure fine-tuned model scored best, so no blend is used.", body),
    Paragraph("8 epochs, batch 32, label smoothing 0.1; the best epoch is chosen on validation. About 45 minutes "
              "on a laptop RTX 4050 when plugged in.", body),
    Spacer(1, 6),
]
wrows = [["Blend (share fine-tuned)", "Val top-1"]] + [[f"{a:.0%}", pct(v)] for a, v in zip(wise.alpha, wise.val_top1)]
story.append(Table([[Image(str(TMP / "curve.png"), width=82 * mm, height=82 * mm * 2.3 / 3.2),
                     table(wrows, [42 * mm, 22 * mm], bold_row=len(wrows) - 1)]],
                   colWidths=[90 * mm, 75 * mm], hAlign="LEFT",
                   style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))

srows = [["Species", "Frozen + probe", "Fine-tuned", "Change"]]
order = list(gain.sort_values(ascending=False).index[:6]) + list(gain.sort_values().index[:3])
for tid in order:
    srows.append([per_ft.name[tid], pct(per_pr.top1[tid]), pct(per_ft.top1[tid]), f"{gain[tid] * 100:+.0f}"])
story += [
    KeepTogether([Paragraph("Biggest changes per species (test top-1)", h2),
                  table(srows, [62 * mm, 30 * mm, 25 * mm, 20 * mm]),
                  Paragraph("Top 6 gains and the 3 largest drops. Each species has 49 to 68 test photos, so one "
                            "photo is worth 1.5 to 2 points. The two sierra-finches traded places: Gray-hooded "
                            "gained 14 points and Patagonian lost 10, so that look-alike pair is still not solved.", small)]),
    Paragraph("Errors that remain", h2),
    Paragraph("Most common mix-ups: " + "; ".join(f"{r.true} &rarr; {r.predicted} ({r.count})"
                                                  for r in pairs.head(4).itertuples())
              + ". These are pairs birders also confuse, often seen far away or as silhouettes.", body),
    KeepTogether([
        Paragraph("Can its confidence be trusted?", h2),
        Table([[Image(str(REPO / f"results/{FINAL}/reliability.png"), width=70 * mm, height=70 * mm * 3.2 / 3.6),
                [Paragraph(f"Out of the box the model was <b>underconfident</b> (a side effect of label smoothing): "
                           f"calibration error {ana['test_ece_raw'] * 100:.1f}%. Dividing its scores by a temperature of "
                           f"{ana['temperature']:.2f}, fitted on validation photos, brings that to "
                           f"{ana['test_ece_calibrated'] * 100:.1f}% on test without changing any answer. The app now "
                           "uses the calibrated numbers, so \"70%\" means right about 70% of the time.", body),
                 Spacer(1, 4),
                 table([["Not sure below", "Flagged", "Right, answered", "Right, flagged"]]
                       + [[f"{r.threshold:.0%}", pct(1 - r.answered), pct(r.accuracy_answered), pct(r.accuracy_flagged)]
                          for r in sel[sel.probs == "calibrated"].itertuples()],
                       [24 * mm, 17 * mm, 27 * mm, 25 * mm], bold_row=2),
                 Paragraph("The app uses 40% (bold). A random-noise image also gets the warning.", small)]]],
              colWidths=[74 * mm, 100 * mm], hAlign="LEFT",
              style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]),
        Paragraph(f"Averaging each photo with its mirror image (test-time augmentation) added only "
                  f"{(ana['val_top1_flip_tta'] - ana['val_top1_plain']) * 100:.2f} points on validation, "
                  "so the app skips it rather than doubling the time per photo.", body),
    ]),
    PageBreak(),
    Paragraph("Project status", h2),
    Paragraph("The app running locally: a CC BY test photo of a Magellanic Woodpecker, with region and month "
              "added, in English (left) and after the switch to Spanish (right). These are the last two frames of "
              "the demo GIF in the README. The app opens in the browser's language.", body),
    Spacer(1, 4),
    Table([[Image(str(TMP / f"demo_{l}.png"), width=86 * mm, height=86 * mm * demo_h / demo_w) for l in ("en", "es")]],
          colWidths=[88 * mm, 88 * mm], hAlign="LEFT",
          style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]),
    Paragraph("Demo photo: (c) Jorge Herreros de Lartundo, CC BY, via iNaturalist. Reference photo and song: "
              "iNaturalist contributors, credited in the app.", small),
    Spacer(1, 6),
    table([["Item", "Status"],
           ["Code on GitHub", Paragraph("github.com/Piposaurio24/Bird-Recon (public, MIT license for the code)", cell)],
           ["Automatic tests", Paragraph("25 tests run on every push with GitHub Actions; the README shows a badge", cell)],
           ["Demo GIF", Paragraph("Done; tools/record_demo.py re-records it from the running app", cell)],
           ["Spanish + English", Paragraph("<b>New.</b> Every label, month, status and message in both languages "
                                           "(app/i18n.py). Spanish view shows Spanish Wikipedia summaries: 74 of 75 "
                                           "(Hudsonian Whimbrel has no Spanish article, so English with a note).", cell)],
           ["avesdechile.cl", Paragraph("<b>New.</b> Every species links to its page (75 of 75, each page checked). "
                                        "Link only: the site's text and photos are not openly licensed. Using its "
                                        "text would need written permission from the author, Juan Tassara.", cell)],
           ["Mapuche names", Paragraph("4 of 75 (pütiw, traru, wala, yali), each stated in its Spanish Wikipedia "
                                       "article, with the link kept. The rest are blank rather than guessed; the "
                                       "egret's \"trüla\" was dropped because English Wikipedia contradicts it.", cell)],
           ["Species facts", Paragraph("Read through by Claude: none found false, 9 flagged (off-topic for Chile, "
                                       "introduced status missing, old genus names). Still needs a person's check.", cell)],
           ["Online demo", Paragraph("<b>Waiting on a Hugging Face login.</b> src/deploy_space.py creates the Space "
                                     "and uploads the app with its 173 MB model in one command.", cell)]],
          [38 * mm, 136 * mm]),
]
story[-1].setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "LEFT"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                        bottomMargin=16 * mm, title="Chile Bird ID: results summary")
doc.build(story)
print("wrote", OUT)
