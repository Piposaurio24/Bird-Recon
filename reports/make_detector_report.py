"""Build the detector-speed PDF from results/detector_speed/.

Usage: python reports/make_detector_report.py <repo> <out.pdf> <tmp-dir>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPO, OUT, TMP = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TMP.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
R = REPO / "results" / "detector_speed"

val = pd.read_csv(R / "val.csv")
test = pd.read_csv(R / "test.csv")
pv = json.loads((R / "val_paired.json").read_text())
pt = json.loads((R / "test_paired.json").read_text())
app = json.loads((R / "app_cpu_timing.json").read_text())
CHOSEN = "mbv3_512>0.7|r50_512"

NAMES = {
    "r50_512": "Current (ResNet-50, 512 px)",
    "r50_384": "ResNet-50 at 384 px",
    "r50_320": "ResNet-50 at 320 px",
    "mbv3_512": "MobileNet, 512 px",
    "mbv3_320": "MobileNet, 320 px",
    "none": "No detector (whole photo)",
}


def nice(d: str) -> str:
    if "|" in d:  # e.g. mbv3_512>0.7|r50_512
        fast, cut = d.split("|")[0].split(">")
        return f"Mix: MobileNet {fast.split('_')[1]} px, sure >= {cut}"
    return NAMES[d]


plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def clean(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# --- Chart 1: accuracy vs detector time on validation ----------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 3.4))
single = val[~val.detector.str.contains(r"\|")]
mixes = val[val.detector.str.contains(r"\|")]
ax.scatter(single.cpu_s_per_photo, single.top1 * 100, s=46, color=BLUE, marker="o", edgecolor="white",
           linewidth=1.5, zorder=3, label="One detector")
ax.scatter(mixes.cpu_s_per_photo, mixes.top1 * 100, s=52, color=ORANGE, marker="D", edgecolor="white",
           linewidth=1.5, zorder=3, label="Mix: MobileNet first, ResNet-50 if unsure")
ch = val[val.detector == CHOSEN].iloc[0]
ax.scatter([ch.cpu_s_per_photo], [ch.top1 * 100], s=190, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4)
labels = {"r50_512": ("Current", (0, 10), "center"), "r50_384": ("ResNet 384 px", (-8, -2), "right"),
          "r50_320": ("ResNet 320 px", (-8, -4), "right"), "mbv3_512": ("MobileNet 512", (7, -3), "left"),
          "mbv3_320": ("MobileNet 320", (7, -10), "left"), "none": ("No detector", (7, -3), "left"),
          CHOSEN: ("Chosen mix (sure >= 0.7)", (10, 6), "left")}
for d, (text, off, ha) in labels.items():
    r = val[val.detector == d].iloc[0]
    ax.annotate(text, (r.cpu_s_per_photo, r.top1 * 100), xytext=off, textcoords="offset points", fontsize=8,
                ha=ha, va="center", color=INK, fontweight="bold" if d == CHOSEN else "normal")
ax.set_xlabel("Detector time per photo on 2 CPU cores (seconds)  -  further left is faster")
ax.set_ylabel("Top-1 on validation (%)")
ax.set_xlim(-0.2, 5.6)
ax.set_ylim(86, 92)
clean(ax)
ax.legend(loc="lower right", frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(TMP / "tradeoff.png", dpi=220)
plt.close(fig)

# --- Chart 2: whole-app time per photo ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 1.6))
rows = [("Before: ResNet-50 only", app["current_mean_s"], app["current_median_s"]),
        ("Now: mix", app["mix_mean_s"], app["mix_median_s"])]
for i, (lab, mean, med) in enumerate(rows):
    ax.barh(i, mean, height=0.5, color=BLUE)
    ax.text(mean + 0.12, i, f"{mean:.1f} s on average  (typical photo {med:.1f} s)", va="center", fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.invert_yaxis()
ax.set_xlim(0, 14)
ax.set_xlabel("Whole app, seconds per photo on 2 CPU cores (laptop)")
ax.tick_params(axis="y", length=0, colors=INK)
ax.xaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(TMP / "apptime.png", dpi=220)
plt.close(fig)

# --- PDF ---------------------------------------------------------------------------------------
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=INK)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11, textColor=MUTED)
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=18, leading=22, spaceAfter=2)
h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=4)
h3 = ParagraphStyle("h3", parent=body, fontName="Helvetica-Bold", fontSize=10, leading=14, spaceBefore=6)
cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11)
big = ParagraphStyle("big", parent=body, fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=BLUE)


def table(rows, widths, bold_row=None, left_cols=1):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5), ("FONT", (0, 1), (-1, -1), "Helvetica", 8.5),
             ("TEXTCOLOR", (0, 0), (-1, 0), MUTED), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(MUTED)),
             ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor(GRID)),
             ("ALIGN", (left_cols, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if bold_row is not None:
        style.append(("FONT", (0, bold_row), (-1, bold_row), "Helvetica-Bold", 8.5))
    t.setStyle(TableStyle(style))
    return t


def pct(x):
    return f"{x * 100:.1f}%"


W = A4[0] - 36 * mm
story = []
P = lambda text, st=body: story.append(Paragraph(text, st))  # noqa: E731

P("Chile Bird ID: a faster bird detector", h1)
P("9 December 2026  -  results of the detector speed test, and what each number means", small)
story.append(Spacer(1, 8))

ref_t, mix_t = pt["top1_current"], pt["top1_cascade"]
tiles = Table([[Paragraph(f"{app['current_mean_s']:.1f} s  to  {app['mix_mean_s']:.1f} s", big),
                Paragraph(f"{(mix_t - ref_t) * 100:+.2f} points", big)],
               [Paragraph("average time per photo for the whole app on 2 CPU cores, the size of the free online "
                          "version (laptop measurement)", small),
                Paragraph(f"change in test accuracy ({pct(ref_t)} to {pct(mix_t)}), too small to tell apart "
                          f"from chance: 95% interval {pt['diff_ci95'][0] * 100:+.2f} to {pt['diff_ci95'][1] * 100:+.2f}",
                          small)]],
              colWidths=[W / 2, W / 2], hAlign="LEFT")
tiles.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
story.append(tiles)
story.append(Spacer(1, 6))

P("In one paragraph", h2)
P("Before the app can name a bird, a <i>detector</i> finds where the bird is in the photo so the classifier can "
  "look at a close-up. The current detector (a ResNet-50 Faster R-CNN) is accurate but slow on a CPU: it was most "
  "of the 8 seconds the free online version took per photo. We tried smaller and faster detectors. The best "
  "trade was a <b>mix</b>: a small MobileNet detector runs first, and its box is used when it is at least 70% "
  f"sure it found a bird ({pct(pt['fast_box_used'])} of test photos). For the rest, the big detector runs as "
  "before. Accuracy stays the same within measurement noise, and the app is about five times faster on average.")

P("What was decided", h2)
P(f"<b>The mix with a 0.7 cut-off is now in the app</b> (code, tests and docs updated). It was chosen on the "
  "validation photos, then checked once on the test photos, which were not used to choose it. "
  "<b>Not yet done:</b> putting it online. This computer is not logged in to Hugging Face, so the online Space "
  "still runs the old detector. After <font face='Courier'>hf auth login</font>, run "
  "<font face='Courier'>python src/deploy_space.py</font>.")

# --- Validation -------------------------------------------------------------------------------
P("1. All options, on the validation photos", h2)
P("Each dot is one way of finding the bird. Up is more accurate; left is faster. The ideal is the top-left corner. "
  "The single detectors (blue) form a line: faster means less accurate. The mixes (orange) break out of it, "
  "almost as accurate as the current detector at a third of its time.", body)
story.append(Image(str(TMP / "tradeoff.png"), width=W, height=W * 3.4 / 6.8))
rows = [["Option", "Top-1", "Bird found", "Detector time", "vs. current"]]
ref_v = val.loc[val.detector == "r50_512", "top1"].item()
order = val.sort_values("cpu_s_per_photo", ascending=False)
for _, r in order.iterrows():
    rows.append([nice(r.detector), pct(r.top1), pct(r.bird_found) if r.detector != "none" else "-",
                 f"{r.cpu_s_per_photo:.2f} s", f"{(r.top1 - ref_v) * 100:+.2f} pts" if r.detector != "r50_512" else "-"])
chosen_row = [i for i, (_, r) in enumerate(order.iterrows(), start=1) if r.detector == CHOSEN][0]
story.append(table(rows, [W * 0.42, W * 0.13, W * 0.15, W * 0.15, W * 0.15], bold_row=chosen_row))
P(f"Validation: {pv['photos']:,} photos. "
  "Detector time is the median over 20 photos on a laptop limited to 2 CPU cores; for a mix it is MobileNet's "
  "time plus the ResNet-50's time on the share of photos sent to it.", small)

# --- Test -------------------------------------------------------------------------------------
P("2. The one-time check on the test photos", h2)
P("The test photos are kept aside so the final number is honest: nothing was tuned on them. Only the chosen mix "
  "was run on them, next to the current detector and MobileNet alone.")
rows = [["Option", "Top-1", "Bird found", "Detector time"]]
for _, r in test.iterrows():
    rows.append([nice(r.detector), pct(r.top1), pct(r.bird_found), f"{r.cpu_s_per_photo:.2f} s"])
story.append(table(rows, [W * 0.46, W * 0.18, W * 0.18, W * 0.18], bold_row=len(rows) - 1))
P("Detector times here are timed on a different sample of 20 photos, so they differ a little from the validation "
  "ones; the ratio between options is what to compare (the mix takes about a quarter of the current time in both).",
  small)
story.append(Spacer(1, 6))
P("Photo by photo, the two detectors give the same answer almost everywhere:", body)
rows = [["", "Validation", "Test"],
        ["Photos", f"{pv['photos']:,}", f"{pt['photos']:,}"],
        ["Mix used MobileNet's box", pct(pv["fast_box_used"]), pct(pt["fast_box_used"])],
        ["Photos the mix gets right that the current one got wrong", str(pv["now_right"]), str(pt["now_right"])],
        ["Photos the mix gets wrong that the current one got right", str(pv["now_wrong"]), str(pt["now_wrong"])],
        ["Net change in top-1", f"{(pv['top1_cascade'] - pv['top1_current']) * 100:+.2f} pts",
         f"{(pt['top1_cascade'] - pt['top1_current']) * 100:+.2f} pts"],
        ["95% interval for that change",
         f"{pv['diff_ci95'][0] * 100:+.2f} to {pv['diff_ci95'][1] * 100:+.2f}",
         f"{pt['diff_ci95'][0] * 100:+.2f} to {pt['diff_ci95'][1] * 100:+.2f}"]]
story.append(table(rows, [W * 0.58, W * 0.21, W * 0.21]))
P(f"On test the mix loses {pt['now_wrong'] - pt['now_right']} photos net out of {pt['photos']:,}. Both intervals "
  "include zero, so the data cannot tell the two apart. The official test score of the final model is 90.7%. "
  f"This script measures the current detector at {pct(ref_t)}, 3 photos lower, because of small numerical "
  "differences between the two evaluation scripts. Both options here went through the same script, so the "
  "comparison between them is fair.", small)

# --- App time ---------------------------------------------------------------------------------
story.append(KeepTogether([
    Paragraph("3. Speed of the whole app", h2),
    Paragraph("Detector plus classifier, timed by running the app's own identify function on "
              f"{app['photos']} test photos with the laptop limited to 2 CPU cores.", body),
    Image(str(TMP / "apptime.png"), width=W, height=W * 1.6 / 6.8),
    Paragraph("The average is higher than the typical photo because about one photo in four still needs the slow "
              "detector and takes about 7 s. The old detector took 8.1 s here, close to the 8 s seen online, so "
              "the online version should drop to a similar 1-2 s. That is an expectation until it is measured "
              "after deploying.", small),
]))

# --- Glossary ---------------------------------------------------------------------------------
P("4. What each number means", h2)
terms = [
    ("Top-1 accuracy",
     "The share of photos where the app's first answer is the right species. 91% means about 91 of every 100 "
     "photos get the right name first. This is the main score."),
    ("Top-5 accuracy",
     "The share of photos where the right species is somewhere in the app's five suggestions. Always at least as "
     "high as top-1 (96.3% for the final model)."),
    ("Top-1 + region & month",
     "Top-1 when the user also gives where and when the photo was taken. The app then favours species that are "
     "common there at that time of year (91.7%)."),
    ("Points vs. percent",
     "A difference between two percentages is given in <i>points</i>: 91.2% to 90.9% is a drop of 0.3 points "
     "(not 0.3 percent). A 0.3-point drop means 3 more mistakes per 1,000 photos."),
    ("Validation set",
     "4,331 photos set aside from training and used to make choices: which detector, which cut-off. Because we "
     "chose using them, their scores are slightly flattering."),
    ("Test set",
     "4,362 other photos, never used for any choice and checked once at the end. Their score is the honest "
     "estimate of how the app does on new photos."),
    ("Bird found",
     "The share of photos where the detector found something it was at least 30% sure was a bird. When it finds "
     "none, the classifier sees the whole photo, which works but is less accurate for small or distant birds."),
    ("Detector time / seconds per photo",
     "How long finding the bird takes, on a computer limited to 2 CPU cores: the free online version has 2 cores "
     "and no graphics card. The detector, not the species classifier, was the slow part."),
    ("Median vs. average (mean)",
     "The median is the typical photo: half take less, half take more. The average includes the slow minority, "
     "so here it is higher. The average is what matters for total waiting time."),
    ("Confidence score and cut-off (sure >= 0.7)",
     "A detector rates each box from 0 to 1 for how sure it is that a bird is there. In the mix, MobileNet's box "
     "is trusted at 0.7 or above; below that, the big detector takes over. A higher cut-off is safer but sends "
     "more photos to the slow detector: 0.3, 0.5 and 0.7 were tried."),
    ("Mix (cascade)",
     "Running a cheap step first and an expensive one only when the cheap one is unsure. Most bird photos are "
     "easy, so the expensive detector is only needed for about 1 photo in 4."),
    ("512 px / 320 px",
     "The size the photo is shrunk to before the detector looks at it. Smaller is faster but tiny, distant birds "
     "become harder to see."),
    ("Newly right / newly wrong",
     "Comparing the two detectors photo by photo: how many answers flipped each way. Many small flips in both "
     "directions with a near-zero net is what 'no real difference' looks like."),
    ("95% interval (bootstrap by sighting)",
     "The range the true difference probably lies in, given that we only have a few thousand photos. It is found "
     "by re-drawing the test set thousands of times, keeping photos of the same sighting together. If the range "
     "includes zero, the difference is too small to separate from luck."),
    ("The 0.3-point rule",
     "Decided before looking: take the fastest option that loses at most 0.3 points of validation top-1. That "
     "picked the 0.5 cut-off (-0.25 points, 1.40 s). We took 0.7 instead: 0.2 s slower, and practically no loss "
     "(-0.02 points)."),
]
gl = Table([[Paragraph(f"<b>{a}</b>", cell), Paragraph(b, cell)] for a, b in terms],
           colWidths=[W * 0.27, W * 0.73], hAlign="LEFT")
gl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
                        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
story.append(gl)

P("5. Also done today", h2)
for line in [
    "README and model card: the old '3 s per photo' replaced with the measured speed, and the detector mix described.",
    "Spanish README (README.es.md), linked from the English one.",
    "A test that checks the mix falls back to the big detector when MobileNet is unsure or finds nothing "
    "(28 tests in total, all passing).",
    "Reproduce: python src/model/detector_speed.py --split val --cascades; results in results/detector_speed/.",
]:
    P(f"- {line}", body)

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                        bottomMargin=16 * mm, title="Chile Bird ID: a faster bird detector")
doc.build(story)
print(f"wrote {OUT}")
