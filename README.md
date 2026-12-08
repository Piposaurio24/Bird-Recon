# Chile Bird ID

Upload a photo of a bird seen in Chile and get back the species, a short fact and its song.

The project covers the full ML pipeline: data collection, transfer learning, honest evaluation and a demo you can click.

<!-- RESULTS -->
_Results will appear here after the first full training run._
<!-- /RESULTS -->

## How it works

1. **Data.** The 75 bird species with the most research-grade iNaturalist observations in Chile. For each species, up to 300 observations and 2 Creative Commons photos per observation, about 28,000 photos in total. Every photo keeps its license and credit.
2. **Split by observation, not by image.** Two photos from one observation are usually the same bird in the same light. If one were in training and the other in testing, the test would reward memory. Each observation therefore goes wholly into train, validation or test (70 / 15 / 15 per species).
3. **Transfer learning.** An ImageNet-pretrained EfficientNet-B0 (via `timm`) with a new 75-way output layer, fine-tuned end to end: AdamW, one-cycle learning rate, label smoothing, bf16 mixed precision. Seeds and library versions are fixed and saved with each run.
4. **Where and when.** Chile is long and thin, so latitude captures most of its geography. A simple prior, p(species | 3° latitude band, season), is counted from the training observations. It is combined with the image model's log-probabilities using a weight chosen on the validation set, and then measured once on the test set.
5. **Demo.** A Gradio app: photo in; top 5, Chilean name, status, a fact, a reference photo and a recording out. The region and month are optional. If the photo carries GPS or date data, the app reads it.

## Repository

```
src/
  paths.py                    shared paths (images can live outside the repo)
  data/pick_species.py        1. choose species
  data/download_photos.py     2. download photos + manifest
  data/make_splits.py         3. train / val / test by observation
  data/build_species_info.py  4. names, status, facts, songs
  model/train.py              5. fine-tune
  model/evaluate.py           6. test metrics, confusion matrix, prior ablation
  model/prior.py              the place + season prior
  export_app.py               7. copy a run into app/
app/                          the Hugging Face Space (self-contained)
tests/                        split and prior tests
```

## Reproduce

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash (PowerShell: .venv\Scripts\activate)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132

export BIRD_IMAGES_DIR=C:/bird-images   # ~2 GB of images, kept out of the repo

python src/data/pick_species.py --top 75
python src/data/download_photos.py --images-dir "$BIRD_IMAGES_DIR"   # resumable, ~1 hour
python src/data/make_splits.py
python src/data/build_species_info.py
python src/model/train.py --name effnet_b0
python src/model/evaluate.py --name effnet_b0
python src/export_app.py --name effnet_b0
python app/app.py                     # open http://127.0.0.1:7860

pytest -q
```

## Credits and licenses

Photos and sound recordings are from [iNaturalist](https://www.inaturalist.org) contributors under Creative Commons licenses. Each one is credited in `data/processed/photos.csv` and in the app. Most are CC BY-NC, so this project is non-commercial. Species summaries come from Wikipedia (CC BY-SA).
