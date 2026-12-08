"""Project paths shared by every script.

Images can live outside the repo (they are ~2 GB): set BIRD_IMAGES_DIR, e.g.
    export BIRD_IMAGES_DIR=C:/bird-images          (Git Bash)
    $env:BIRD_IMAGES_DIR = "C:\\bird-images"        (PowerShell)
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
IMAGES_DIR = Path(os.environ.get("BIRD_IMAGES_DIR", DATA / "images"))
RUNS = ROOT / "runs"

SPECIES_CSV = PROCESSED / "species.csv"
PHOTOS_CSV = PROCESSED / "photos.csv"
SPLITS_CSV = PROCESSED / "splits.csv"
