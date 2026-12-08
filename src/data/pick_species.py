"""Pick the most-observed bird species in Chile from iNaturalist.

Uses research-grade observation counts as a proxy for "common and well photographed",
which is exactly what a classifier needs: lots of labelled images.

Usage:
    python src/data/pick_species.py --top 75 --min-obs 200
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.inaturalist.org/v1"
AVES_TAXON_ID = 3
HEADERS = {"User-Agent": "chile-bird-id/0.1 (portfolio project)"}
OUT = Path(__file__).resolve().parents[2] / "data" / "processed" / "species.csv"


def get(path: str, **params) -> dict:
    resp = requests.get(f"{API}{path}", params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    time.sleep(1)  # iNaturalist asks for at most ~1 request per second
    return resp.json()


def find_chile_place_id() -> int:
    results = get("/places/autocomplete", q="Chile")["results"]
    for place in results:
        if place.get("name") == "Chile" and place.get("admin_level") == 0:
            return place["id"]
    raise RuntimeError(f"Could not find the country 'Chile' among: {[p.get('display_name') for p in results]}")


def species_counts(place_id: int, locale: str, local_names: bool) -> list[dict]:
    data = get(
        "/observations/species_counts",
        place_id=place_id,
        taxon_id=AVES_TAXON_ID,
        quality_grade="research",
        rank="species",
        per_page=500,
        locale=locale,
        # Chilean common names, e.g. "Chincol" not "Gorrión Chingolo". Only for Spanish:
        # a preferred place overrides the locale, so English would come back in Spanish too.
        **({"preferred_place_id": place_id} if local_names else {}),
    )
    return data["results"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top", type=int, default=75, help="how many species to keep")
    parser.add_argument("--min-obs", type=int, default=200, help="drop species with fewer research-grade observations")
    args = parser.parse_args()

    place_id = find_chile_place_id()
    print(f"Chile place_id = {place_id}")

    es = species_counts(place_id, "es", local_names=True)
    en_names = {r["taxon"]["id"]: r["taxon"].get("preferred_common_name") for r in species_counts(place_id, "en", local_names=False)}

    rows = [
        {
            "taxon_id": r["taxon"]["id"],
            "scientific_name": r["taxon"]["name"],
            "name_es": r["taxon"].get("preferred_common_name"),
            "name_en": en_names.get(r["taxon"]["id"]),
            "observations": r["count"],
        }
        for r in es
    ]
    df = pd.DataFrame(rows).sort_values("observations", ascending=False)
    df = df[df["observations"] >= args.min_obs].head(args.top).reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"Kept {len(df)} species (min {args.min_obs} obs) -> {OUT}")
    print(df.head(10).to_string(index=False))
    if len(df) < args.top:
        print(f"Note: only {len(df)} species met --min-obs {args.min_obs}; lower it to get {args.top}.")


if __name__ == "__main__":
    main()
