# Chile Bird ID

*[Leer en español](README.es.md)*

[![tests](https://github.com/Piposaurio24/Bird-Recon/actions/workflows/tests.yml/badge.svg)](https://github.com/Piposaurio24/Bird-Recon/actions/workflows/tests.yml)

Upload a photo of a bird seen in Chile and get back the species, its Chilean name, conservation status, a short fact and its song. The app speaks Spanish and English: it follows the browser's language, with a switch at the top.

**Try it: [piposaurio24-chile-bird-id.static.hf.space](https://piposaurio24-chile-bird-id.static.hf.space)** (free, no sign-up). The models run in your browser, so the photo never leaves your device. The first visit downloads 107 MB of models; after that a photo takes about 1.5 s on a laptop.

![The app identifying a Magellanic Woodpecker half-hidden in branches, adding region and month, then switching to Spanish](docs/demo.gif)

<sub>Demo photo: (c) Jorge Herreros de Lartundo, CC BY, via iNaturalist (a test-set photo the model never trained on). Reference photo and song in the app: iNaturalist contributors, credited in the app.</sub>

The project covers the full ML pipeline: data collection from iNaturalist, a leak-free split, transfer learning, a detector in front of the classifier, honest evaluation on a held-out test set, and a demo you can click.

## Results

All models are scored once, on the same **4,362 test photos from 3,373 sightings** they never saw. Settings such as the region & month weight and the probe's regularisation, the best fine-tuning epoch and the WiSE-FT blend are chosen on the validation set.

| Model | Input | Top-1 | Top-5 | Top-1 + region & month |
|---|---|---|---|---|
| BioCLIP zero-shot (no training) | whole photo | 73.6% | 89.2% | 76.6% |
| BioCLIP zero-shot (no training) | cropped to bird | 78.6% | 91.1% | 80.8% |
| EfficientNet-B0, fine-tuned | whole photo | 77.7% | 90.4% | 79.4% |
| EfficientNet-B0, fine-tuned | cropped to bird | 83.5% | 92.3% | 84.8% |
| BioCLIP + linear probe | whole photo | 84.3% | 95.2% | 85.9% |
| BioCLIP + linear probe | cropped to bird | 86.9% | 95.4% | 88.5% |
| **BioCLIP, fine-tuned end to end** | **cropped to bird** | **90.7%** | **96.3%** | **91.7%** |

The demo uses the last row. The fine-tuning gain is real: a bootstrap that resamples whole sightings puts it at +3.0 to +4.7 points (95% interval), and the final top-1 at 89.7% to 91.7%.

**What I learned**

- **Choosing the pretrained model mattered most.** A logistic regression on frozen [BioCLIP](https://imageomics.github.io/bioclip/) features beats fully fine-tuning an ImageNet EfficientNet by 7 points. The probe fits in 5 seconds after one pass of BioCLIP over the photos, compared with 30 minutes of GPU fine-tuning. BioCLIP saw 10M images of living things, while ImageNet has only a few dozen bird classes.
- **Then fine-tune it carefully.** Training all of BioCLIP's weights adds another 3.8 points (86.9% → 90.7%), mostly on look-alikes: Harris's Hawk 74% → 89%, Gray-hooded Sierra-Finch 62% → 76%. The recipe protects what BioCLIP already knows: start from the linear probe (LP-FT), give lower layers smaller learning rates, and check a blend with the original weights on validation (WiSE-FT; the unblended model won here). 8 epochs take about 45 minutes on a laptop RTX 4050. 58 species improved and 7 got worse: six by one test photo, and Patagonian Sierra-Finch by 10 points as its look-alike, the Gray-hooded, gained 14.
- **Make the confidence honest.** Label smoothing left the model underconfident: when it said 70%, it was right more often than that. Dividing its scores by a temperature of 0.77, fitted on validation, cuts the calibration error (ECE) from 9.3% to 1.2% on test without changing any answer. The app then warns "Not sure" below 40% confidence: that flags 3.9% of test photos, and only a quarter of those top guesses are right. On the other 96% it is right 93.4% of the time. Averaging each photo with its mirror image added only 0.25 points on validation, so it isn't worth double the CPU time.
- **Find the bird first.** Citizen-science photos often show a speck in the sky or a gull far out at sea. A COCO-pretrained Faster R-CNN finds a bird in 94% of the photos; cropping to it adds 2.6 to 5.8 points to every model. But on a CPU the detector took most of the app's 8 seconds. A MobileNet detector is 11 times faster but costs 2 points; running it first and calling the big detector only when MobileNet is unsure costs 0.16 points on test, a difference within noise (95% interval −0.55 to +0.25), at a fifth of the time.
- **Where and when helps a little.** A simple prior, p(species | latitude band, season), adds 1 to 3 points. On its own it gets only 5.8% top-1, but it breaks ties between look-alikes.
- **The remaining errors are mostly hard cases**: look-alike pairs that birders also confuse (Patagonian vs. Gray-hooded Sierra-Finch, Austral Blackbird vs. Shiny Cowbird, the large hawks), plus photos with no usable view of the bird (a feather, footprints, a shot through binoculars). These are valid evidence on iNaturalist but unfair to a classifier.
- **Check the data, not just the code.** 13 photos were attached to more than one iNaturalist sighting, sometimes of different species, and 6 of them sat in two splits. They are now dropped, and a test checks the split.

- **The browser version keeps the accuracy.** Exported to ONNX with 8-bit weights, the three models shrink from 598 MB to 151 MB, and the page gets 90.5% top-1 on the test set, the same as the Python app (90.5%). On 1,000 validation photos the 8-bit weights turned 4 wrong answers right and 2 right answers wrong, compared with full precision. Matching Pillow's image resizing exactly in JavaScript keeps the page's answers the same as Python's (40 of 40 checked).

Per-run metrics, per-species accuracy, confusion matrices and training curves are in [results/](results/), and PDF summaries are in [reports/](reports/) (the latest are `summary_2026-12-08.pdf` and `detector_speed_2026-12-09.pdf`, on making the app faster).

## How it works

1. **Data.** The 75 bird species with the most research-grade iNaturalist observations in Chile, up to 300 observations each, and up to 2 Creative Commons photos per observation: 29,046 photos in total. Every photo keeps its license and credit.
2. **Split by observation, not by image.** Two photos of one observation are usually the same bird in the same light. Each observation goes wholly into train, validation or test (70 / 15 / 15 per species).
3. **Detect.** Faster R-CNN (ResNet-50 FPN v2, COCO) finds the most confident "bird" box. In the app, a lighter MobileNet-v3 Faster R-CNN runs first, and the ResNet-50 runs only when MobileNet is less than 70% sure it found a bird. The crop is a square around the box with a 25% margin, so some context survives. If no bird is found, the whole photo is used.
4. **Classify.** BioCLIP's image encoder (ViT-B/16) turns the crop into a 512-number embedding, and a linear layer maps it to the 75 species. The layer starts as a logistic regression fitted on frozen embeddings; then the encoder and layer are fine-tuned together on the 20,353 training crops (AdamW, layer-wise learning-rate decay 0.75, cosine schedule, label smoothing, 8 epochs; the best epoch is picked on validation).
5. **Where and when.** Chile is 4,300 km long and 180 km wide, so latitude captures most of its geography. Counts of training observations per 3° latitude band and season give p(species | place, season). This is added to the classifier's log-probabilities with a weight chosen on validation.
6. **Demo.** The live app is a static web page: [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) runs the same three models on the visitor's device, so hosting is free and the photo is never uploaded. It returns the top 5, the Chilean name, conservation status (IUCN and Chile's), a short fact, a reference photo and a recording, and shows the crop it looked at. Region and month are optional; GPS and date are read from the photo when present. In Edge on a laptop it takes about 1.5 s per photo, after a one-time 107 MB download (the slower detector, 44 MB more, is fetched the first time it is needed). The Gradio version in `app/` does the same in Python: on 2 CPU cores it takes about 1 s for most photos and 7 s for the quarter or so that need the slower detector (1.6 s on average, down from 8 s).

## Repository

```
src/
  paths.py                    shared paths (images can live outside the repo)
  data/pick_species.py        1. choose species
  data/download_photos.py     2. download photos + manifest (resumable)
  data/make_splits.py         3. train / val / test by observation
  data/build_species_info.py  4. names, status, facts, songs (Spanish and English)
  data/avesdechile_links.py      link each species to its avesdechile.cl page
  data/mapuche_candidates.py     Mapudungun names stated in Spanish Wikipedia, for review
  data/detect_birds.py        5. bird boxes for every photo
  model/birdcrop.py              detector + crop, shared with the app
  model/bioclip_baselines.py  6. BioCLIP zero-shot and linear probe
  model/finetune_bioclip.py   6. fine-tune BioCLIP end to end (the demo model)
  model/train.py              6. fine-tune a timm model (EfficientNet-B0)
  model/evaluate.py           7. test metrics, prior ablation, confusion matrix
  model/analyze_final.py      7. confidence intervals, calibration, flip TTA check
  model/prior.py                 the place + season prior
  model/detector_speed.py        faster detectors for the CPU app (MobileNet first, ResNet-50 as backup)
  export_app.py               8. copy a run into app/
  deploy_space.py             9. upload app/ to a Hugging Face Space (Gradio; needs a paid Space)
  web/export_onnx.py         10. export the three models to ONNX (fp16 or 8-bit weights)
  web/export_data.py         10. species info, prior and text for the web page
  web/make_check_data.py         photo lists and Python reference outputs for the checks
  web/deploy_web.py          11. upload web/ to a static Hugging Face Space (free)
app/                          the Gradio app (self-contained; i18n.py holds the Spanish and English text)
web/                          the live browser app (index.html, app.js, pipeline.js)
web/check/accuracy.mjs        runs the browser pipeline in Node on a whole split
results/                      metrics for every run
reports/                      PDF summary and the script that builds it
tests/                        split, prior, crop, detector fallback, fine-tuning and calibration tests (run on every push)
tools/serve_web.py            serves web/ locally with the headers the page needs
tools/check_web.py            opens the page in Edge and identifies 27 photos
tools/record_demo.py          records docs/demo.gif from the live page
```

## Reproduce

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash (PowerShell: .venv\Scripts\activate)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132

export BIRD_IMAGES_DIR=C:/bird-images   # ~2 GB of images, kept out of the repo

python src/data/pick_species.py --top 75
python src/data/download_photos.py --images-dir "$BIRD_IMAGES_DIR"   # ~1 hour
python src/data/make_splits.py
python src/data/build_species_info.py
python src/data/avesdechile_links.py
python src/data/detect_birds.py                    # ~45 min on an RTX 4050
python src/model/bioclip_baselines.py --crop       # zero-shot + linear probe
python src/model/finetune_bioclip.py --crop        # the demo model, ~45 min on an RTX 4050
python src/model/analyze_final.py                  # bootstrap CIs, temperature for the app
python src/model/train.py --name effnet_b0_crop --crop && python src/model/evaluate.py --name effnet_b0_crop
python src/export_app.py --name bioclip_ft_crop
python app/app.py                                  # http://127.0.0.1:7860
python src/deploy_space.py                         # needs a Hugging Face token (hf auth login)

python src/web/export_onnx.py --weights int8 --out web/models
python src/web/export_data.py
cd web/check && npm ci && cd ../..
python src/web/make_check_data.py --split val
node web/check/accuracy.mjs web/models runs/web/val_photos.json --reference runs/web/val_reference.json
python tools/serve_web.py 8765 & python tools/check_web.py --url http://localhost:8765
python src/web/deploy_web.py                       # a free static Space

pytest -q
```

`data/processed/splits.csv` is committed, so the exact split can be reused without re-downloading the metadata. Note that `pick_species.py` reads today's iNaturalist counts and may choose a slightly different list.

## Limitations

See the [model card](MODEL_CARD.md). In short: the model only knows 75 common species and will still name one of them when shown anything else; iNaturalist photos over-represent central Chile (43% of sightings, vs. 6% from the far north) and easy-to-photograph birds; and accuracy is lowest for large hawks seen as silhouettes.

## Credits and licenses

The code is released under the [MIT license](LICENSE). That covers the code only: the photos, recordings and Wikipedia text keep their own licenses (below), and the trained model learned from mostly CC BY-NC photos, so use its weights non-commercially.

Photos and sound recordings are by [iNaturalist](https://www.inaturalist.org) contributors under Creative Commons licenses, credited per photo in `data/processed/splits.csv` and in the app. Most are CC BY-NC, so this project is non-commercial. Species summaries come from Wikipedia (CC BY-SA): Spanish Wikipedia for the Spanish view, English for the English one. Each species also links to its page on [avesdechile.cl](https://www.avesdechile.cl/), Juan Tassara's guide to the birds of Chile; the site's text and photos are not openly licensed, so the app links to it rather than copying from it. BioCLIP: Stevens et al., *BioCLIP: A Vision Foundation Model for the Tree of Life*, CVPR 2024 (MIT license).
