"""Download Creative Commons bird photos from iNaturalist for each species in species.csv.

For every species it fetches research-grade observations from Chile that have openly
licensed photos, keeps up to --photos-per-obs photos per observation, and writes:

    data/images/<taxon_id>/<photo_id>.jpg   the images (~500 px, iNaturalist "medium" size)
    data/processed/photos.csv               one row per photo: observation id (for splitting),
                                            license + attribution (for credits), date and
                                            coordinates (for the region + month prior)

It is resumable: observation metadata is cached in data/raw/ and photos already on disk
are skipped, so you can stop it and run it again.

Usage:
    python src/data/download_photos.py                       # all species, defaults
    python src/data/download_photos.py --limit-species 2 --max-obs 20   # quick test
    python src/data/download_photos.py --images-dir D:/bird-images      # keep images outside OneDrive
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://api.inaturalist.org/v1"
CHILE_PLACE_ID = 7182
HEADERS = {"User-Agent": "chile-bird-id/0.1 (portfolio project)"}
ROOT = Path(__file__).resolve().parents[2]
SPECIES_CSV = ROOT / "data" / "processed" / "species.csv"
PHOTOS_CSV = ROOT / "data" / "processed" / "photos.csv"
RAW_DIR = ROOT / "data" / "raw"

session = requests.Session()
session.headers.update(HEADERS)


def api_get(path: str, **params) -> dict:
    for attempt in range(5):
        resp = session.get(f"{API}{path}", params=params, timeout=60)
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = 2 ** attempt * 5
            print(f"  API returned {resp.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        time.sleep(1)  # iNaturalist asks for at most ~1 request per second
        return resp.json()
    raise RuntimeError(f"Gave up on {path} after repeated errors")


def fetch_observations(taxon_id: int, max_obs: int) -> list[dict]:
    """Research-grade Chilean observations with CC-licensed photos, cached on disk."""
    cache = RAW_DIR / f"obs_{taxon_id}.json"
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached["max_obs"] >= max_obs:
            return cached["observations"][:max_obs]

    observations: list[dict] = []
    id_above = 0
    while len(observations) < max_obs:
        data = api_get(
            "/observations",
            taxon_id=taxon_id,
            place_id=CHILE_PLACE_ID,
            quality_grade="research",
            photos="true",
            photo_licensed="true",
            order_by="id",
            order="asc",
            id_above=id_above,
            per_page=200,
        )
        results = data["results"]
        if not results:
            break
        for obs in results:
            observations.append(
                {
                    "observation_id": obs["id"],
                    "observed_on": obs.get("observed_on"),
                    "location": obs.get("location"),  # "lat,lng"; may be obscured for sensitive species
                    "photos": [
                        {
                            "photo_id": p["id"],
                            "url": p["url"].replace("/square.", "/medium."),
                            "license": p.get("license_code"),
                            "attribution": p.get("attribution"),
                        }
                        for p in obs.get("photos", [])
                        if p.get("license_code")  # skip all-rights-reserved photos
                    ],
                }
            )
        id_above = results[-1]["id"]

    observations = observations[:max_obs]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"max_obs": max_obs, "observations": observations}), encoding="utf-8")
    return observations


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(3):
        try:
            resp = session.get(url, timeout=60)
            resp.raise_for_status()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(resp.content)
            tmp.replace(dest)
            return True
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-obs", type=int, default=300, help="observations per species")
    parser.add_argument("--photos-per-obs", type=int, default=2, help="photos kept per observation")
    parser.add_argument("--limit-species", type=int, default=None, help="only the first N species (for testing)")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "data" / "images")
    parser.add_argument("--workers", type=int, default=4, help="parallel image downloads")
    args = parser.parse_args()

    species = pd.read_csv(SPECIES_CSV)
    if args.limit_species:
        species = species.head(args.limit_species)

    rows: list[dict] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, sp in enumerate(species.itertuples(), 1):
            observations = fetch_observations(sp.taxon_id, args.max_obs)
            species_dir = args.images_dir / str(sp.taxon_id)
            species_dir.mkdir(parents=True, exist_ok=True)

            jobs = []
            for obs in observations:
                lat, lng = (obs["location"].split(",") if obs["location"] else (None, None))
                for photo in obs["photos"][: args.photos_per_obs]:
                    dest = species_dir / f"{photo['photo_id']}.jpg"
                    row = {
                        "photo_id": photo["photo_id"],
                        "observation_id": obs["observation_id"],
                        "taxon_id": sp.taxon_id,
                        "scientific_name": sp.scientific_name,
                        "path": dest.relative_to(args.images_dir).as_posix(),
                        "observed_on": obs["observed_on"],
                        "lat": lat,
                        "lng": lng,
                        "license": photo["license"],
                        "attribution": photo["attribution"],
                        "url": photo["url"],
                    }
                    jobs.append((row, pool.submit(download, photo["url"], dest)))

            ok = 0
            for row, future in jobs:
                if future.result():
                    rows.append(row)
                    ok += 1
                else:
                    failed += 1
            print(f"[{i}/{len(species)}] {sp.scientific_name}: {len(observations)} obs, {ok} photos")

    df = pd.DataFrame(rows)
    PHOTOS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PHOTOS_CSV, index=False, encoding="utf-8")
    print(f"\n{len(df)} photos from {df['observation_id'].nunique()} observations -> {PHOTOS_CSV}")
    print(f"Images in {args.images_dir}")
    if failed:
        print(f"{failed} photos failed to download; run again to retry them.")
    print("\nLicenses:\n" + df["license"].value_counts().to_string())


if __name__ == "__main__":
    main()
