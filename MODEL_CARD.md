# Model card: Chile Bird ID

## Model

- **Task:** given a photo of a bird seen in Chile, name the species, out of 75.
- **Pipeline:** Faster R-CNN (ResNet-50 FPN v2, COCO weights, torchvision) finds the bird and crops a square around it with a 25% margin, or keeps the whole photo if no bird is found. Then the BioCLIP ViT-B/16 image encoder produces a unit-length embedding, and a linear layer gives 75 class probabilities. The layer was initialised from a logistic regression on frozen embeddings, then encoder and layer were fine-tuned together (AdamW, top-block LR 3e-5 with layer-wise decay 0.75, head LR 3e-4, cosine schedule, label smoothing 0.1, 8 epochs, best epoch on validation; a WiSE-FT blend with the original weights was tried on validation and not needed). Optionally, a latitude-band × season prior is added in log space, with a weight of 0.5 chosen on validation.
- **Size:** detectors 43M (ResNet-50) and 19M (MobileNet-v3) parameters, downloaded at start-up; fine-tuned BioCLIP image encoder 86M and head 38K (`model.pt`, 173 MB in fp16).
- **Speed:** on 2 CPU cores, 1.1 s per photo (median) and 1.6 s on average. The app runs the MobileNet detector first and the ResNet-50 only when MobileNet is less than 70% sure of a bird (23% of test photos). On test this detector pair scores 0.16 points lower than the ResNet-50 alone, a difference within noise (95% interval −0.55 to +0.25 points); the figures above use the ResNet-50 alone.
- **Deployment:** the live app ([piposaurio24-chile-bird-id.static.hf.space](https://piposaurio24-chile-bird-id.static.hf.space)) runs the models in the visitor's browser with onnxruntime-web. They are exported to ONNX with 8-bit per-channel weights (arithmetic stays in 32-bit floats): classifier 87 MB, MobileNet detector 20 MB, ResNet-50 detector 44 MB, 151 MB in all. In Edge on a laptop a photo takes about 1.5 s after the first download.
- **Version:** run `bioclip_ft_crop`, 8 December 2026.

## Intended use

A portfolio demo and a learning aid: helping someone put a name to a common bird they photographed in Chile, and pointing them to iNaturalist for more. **Not** for scientific records, conservation decisions or anything where a wrong name has consequences.

## Training data

- 29,046 Creative Commons photos from 22,479 research-grade iNaturalist observations in Chile (place id 7182) of the 75 most-observed bird species, up to 300 observations and 2 photos per observation per species.
- Split 70 / 15 / 15 **by observation**, per species: 20,353 train, 4,331 validation, 4,362 test photos. Photos attached to more than one observation (13) are dropped.
- Licenses: 76% CC BY-NC, 15% CC BY, and the rest other CC licenses. Each photo's credit is in `data/processed/splits.csv`.

## Evaluation

Test set: 4,362 photos from 3,373 observations, scored once.

| | Top-1 | Top-5 |
|---|---|---|
| Photo only | 90.7% | 96.3% |
| Photo + region & month | 91.7% | 96.6% |

95% interval for photo-only top-1: 89.7% to 91.7% (bootstrap over sightings, so photos of one sighting are resampled together). Gain over the frozen-BioCLIP linear probe: +3.0 to +4.7 points.

**Calibration.** The app divides scores by a temperature of 0.77 (fitted on validation) before showing probabilities. Expected calibration error on test, photo only: 9.3% raw, 1.2% after scaling ([reliability diagram](results/bioclip_ft_crop/reliability.png)). Calibration with the region & month prior added was not measured separately.

**"Not sure" warning** (top probability below 40%): shown for 3.9% of test photos, and 24% of those top guesses are right. On the other 96.1% the model is right 93.4% of the time. A random-noise image also gets the warning (top guess 13%).

Lowest per-species top-1, photo only: Black-chested Buzzard-Eagle 74%, Gray-hooded Sierra-Finch 76%, Turkey Vulture 76%, Neotropic Cormorant 78%, Patagonian Sierra-Finch 78%, Austral Blackbird 80%. The most common confusions are Patagonian → Gray-hooded Sierra-Finch (13 of 67 test photos) and the reverse (11 of 63).

**Browser version** (8-bit weights, MobileNet first, scored once on the same test set): top-1 90.5% photo only and 91.3% with region & month, against 90.5% for the same detector pair in Python. Validation: 91.0% against 91.2% in Python. The "not sure" warning shows for 3.9% of test photos.

Comparisons with the frozen-BioCLIP linear probe (86.9%), EfficientNet-B0 and BioCLIP zero-shot, with and without cropping, are in the [README](README.md) and [results/](results/).

## Limitations

- **Closed set.** The model knows 75 species, about 15% of Chile's birds. Shown any other bird, or no bird, it still names one of the 75. The app warns when the top guess is below 40%, but a confident wrong answer is possible.
- **Photo style.** The training data is citizen-science photos, at most 500 px. Very different inputs, such as drawings, heavy zoom blur or night infrared, are untested.
- **Geography and season.** 43% of training observations come from central Chile (32–38°S) and 6% from north of 27°S. The region & month prior reflects where iNaturalist users go, not only where birds live, and can push against a correct but unusual sighting. It is optional in the app.
- **Look-alikes.** Sierra-finches, blackbirds vs. cowbirds, and large hawks seen as silhouettes remain hard. A top-5 list is shown for this reason.
- **Labels.** "Research grade" means two or more iNaturalist users agreed on the species, not expert verification. Some photos show evidence rather than a bird (feathers, tracks, remains), and they stay in the test set.
- **Detector.** The COCO detector was not trained on these species. It misses a bird in about 6% of photos (the whole photo is then used), and with several birds in a frame it picks the most confident one, which may not be the one the user means.

## Facts and recordings shown in the app

Chilean common names, establishment (native/introduced) and conservation status come from iNaturalist. Facts are the first sentences of the Wikipedia summary, in the language the visitor picks: Spanish Wikipedia (74 of 75 species; the Hudsonian Whimbrel has no Spanish article yet, so its English summary is shown with a note) or English Wikipedia (75 of 75). Each species links to its avesdechile.cl page; links were matched through the site's index of scientific names and every page was checked to name the species. They have **not** been checked by a person yet (`fact_checked` column). A read-through by Claude found no false statements but flagged 9 summaries in the `notes` column: off-topic for Chile (Kelp Gull, American Oystercatcher, American Kestrel), not saying the bird was introduced (California Quail, House Sparrow, Monk Parakeet), or using an old genus name (2), and Mapudungun names are given for only 4 species (pütiw, traru, wala, yali): those whose Spanish Wikipedia article states one, with the article in `name_mapuche_source` (found by `src/data/mapuche_candidates.py`). The rest are left blank rather than guessed; the Snowy Egret's "trüla" was dropped because English Wikipedia contradicts it. Recordings are CC-licensed iNaturalist sounds: 68 of 75 species have one, 61 of them recorded in Chile.
