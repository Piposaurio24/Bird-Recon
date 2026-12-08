# Model card: Chile Bird ID

## Model

- **Task:** given a photo of a bird seen in Chile, name the species, out of 75.
- **Pipeline:** Faster R-CNN (ResNet-50 FPN v2, COCO weights, torchvision) finds the bird and crops a square around it with a 25% margin, or keeps the whole photo if no bird is found. Then the BioCLIP ViT-B/16 image encoder (frozen) produces an embedding, and a multinomial logistic regression (scikit-learn, C = 1) gives 75 class probabilities. Optionally, a latitude-band × season prior is added in log space, with a weight of 0.2 chosen on validation.
- **Size:** detector 43M parameters, BioCLIP 150M (both downloaded at start-up), classifier head 38K. About 2 s per photo on a laptop CPU.
- **Version:** run `bioclip_probe_crop`, 8 December 2026.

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
| Photo only | 86.9% | 95.4% |
| Photo + region & month | 88.5% | 95.9% |

Lowest per-species top-1, photo only: Gray-hooded Sierra-Finch 62%, Black-chested Buzzard-Eagle 64%, Austral Blackbird 68%, Turkey Vulture 73%, Neotropic Cormorant 73%, Harris's Hawk 74%. The most common confusion is Gray-hooded → Patagonian Sierra-Finch (15 of 63 test photos).

Comparisons with EfficientNet-B0 and BioCLIP zero-shot, with and without cropping, are in the [README](README.md) and [results/](results/).

## Limitations

- **Closed set.** The model knows 75 species, about 15% of Chile's birds. Shown any other bird, or no bird, it still names one of the 75. The app warns when the top guess is below 40%, but a confident wrong answer is possible.
- **Photo style.** The training data is citizen-science photos, at most 500 px. Very different inputs, such as drawings, heavy zoom blur or night infrared, are untested.
- **Geography and season.** 43% of training observations come from central Chile (32–38°S) and 6% from north of 27°S. The region & month prior reflects where iNaturalist users go, not only where birds live, and can push against a correct but unusual sighting. It is optional in the app.
- **Look-alikes.** Sierra-finches, blackbirds vs. cowbirds, and large hawks seen as silhouettes remain hard. A top-5 list is shown for this reason.
- **Labels.** "Research grade" means two or more iNaturalist users agreed on the species, not expert verification. Some photos show evidence rather than a bird (feathers, tracks, remains), and they stay in the test set.
- **Detector.** The COCO detector was not trained on these species. It misses a bird in about 6% of photos (the whole photo is then used), and with several birds in a frame it picks the most confident one, which may not be the one the user means.

## Facts and recordings shown in the app

Chilean common names, establishment (native/introduced) and conservation status come from iNaturalist. Facts are the first sentences of the Wikipedia summary. They have **not** been checked by hand yet (`fact_checked` column), and Mapudungun names are not filled in. Recordings are CC-licensed iNaturalist sounds: 68 of 75 species have one, 61 of them recorded in Chile.
