"""Build the species info table the demo shows next to a prediction.

For each species in species.csv it collects, from iNaturalist:
    - the Chilean common name (Spanish names as used in Chile, e.g. "Chincol")
    - whether the species is native, endemic or introduced in Chile
    - its global IUCN status, and a Chile-specific status if iNaturalist has one
    - the Spanish and English Wikipedia summaries, as a starting point for the fact
      (when iNaturalist has no Spanish one, the intro of the Spanish Wikipedia article is used)
    - a reference photo and one CC-licensed song recording, preferably from Chile

Columns it can't fill reliably are left empty for checking by hand:
    name_mapuche (+ name_mapuche_source: where it is stated; see mapuche_candidates.py),
    fact_es, fact_en (and fact_checked stays False until you do)

If data/processed/species_info.csv already exists, hand-edited columns are kept.

Usage:
    python src/data/build_species_info.py
    python src/data/build_species_info.py --summaries-only   # only fill missing Spanish summaries
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PROCESSED, SPECIES_CSV  # noqa: E402

from mapuche_candidates import article_text  # noqa: E402

API = "https://api.inaturalist.org/v1"
CHILE = 7182
HEADERS = {"User-Agent": "chile-bird-id/0.1 (portfolio project)"}
OUT = PROCESSED / "species_info.csv"
HAND_COLUMNS = ["name_mapuche", "name_mapuche_source", "avesdechile_url", "fact_es", "fact_en", "fact_checked", "notes"]

session = requests.Session()
session.headers.update(HEADERS)


def api_get(path: str, **params) -> dict:
    for attempt in range(5):
        resp = session.get(f"{API}{path}", params=params, timeout=60)
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt * 5)
            continue
        resp.raise_for_status()
        time.sleep(1)
        return resp.json()
    raise RuntimeError(f"Gave up on {path}")


def plain(text: str | None) -> str:
    """Wikipedia summaries come with HTML tags; keep the words."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", text))).replace("''", "").strip()


def taxa(ids: list[int], locale: str, place: int | None = None) -> dict[int, dict]:
    """Taxon details. With a place, common names are the ones used there (in any language)."""
    out = {}
    for i in range(0, len(ids), 30):
        chunk = ",".join(map(str, ids[i : i + 30]))
        params = {"locale": locale, **({"preferred_place_id": place} if place else {})}
        for t in api_get(f"/taxa/{chunk}", **params)["results"]:
            out[t["id"]] = t
    return out


def song(taxon_id: int) -> dict:
    """One CC-licensed recording, from Chile if possible, else from anywhere."""
    for place in (CHILE, None):
        params = dict(taxon_id=taxon_id, sounds="true", quality_grade="research", order_by="votes", per_page=20)
        if place:
            params["place_id"] = place
        for obs in api_get("/observations", **params)["results"]:
            for s in obs.get("sounds", []):
                if s.get("license_code") and s.get("file_url"):
                    return {
                        "sound_url": s["file_url"],
                        "sound_license": s["license_code"],
                        "sound_attribution": s.get("attribution"),
                        "sound_observation": f"https://www.inaturalist.org/observations/{obs['id']}",
                        "sound_from_chile": place == CHILE,
                    }
    return {}


STATUS_WORDS = {
    "PREOCUPACION MENOR": "LC", "PREOCUPACIÓN MENOR": "LC", "LEAST CONCERN": "LC",
    "CASI AMENAZADA": "NT", "NEAR THREATENED": "NT",
    "VULNERABLE": "VU", "EN PELIGRO": "EN", "ENDANGERED": "EN",
    "EN PELIGRO CRITICO": "CR", "EN PELIGRO CRÍTICO": "CR", "CRITICALLY ENDANGERED": "CR",
    "DATOS INSUFICIENTES": "DD", "DATA DEFICIENT": "DD", "RARA": "R",
}


def status_code(raw: str) -> str:
    """Chilean statuses come as words or codes, sometimes both: normalise to the IUCN-style code."""
    raw = (raw or "").strip().upper()
    match = re.search(r"\(([A-Z]{2})\)", raw)
    if match:
        return match.group(1)
    return STATUS_WORDS.get(raw, raw)


def statuses(t: dict) -> tuple[str, str]:
    iucn, chile = "", ""
    for c in t.get("conservation_statuses", []):
        place = (c.get("place") or {}).get("id")
        if place == CHILE:
            chile = status_code(c.get("status"))
        elif not place and "IUCN" in (c.get("authority") or ""):
            iucn = (c.get("status") or "").upper()
    return iucn, chile


def first_paragraph(text: str) -> str:
    """The article's lead paragraph (Wikipedia plain-text extracts put a newline between paragraphs)."""
    return next((p.strip() for p in text.splitlines() if len(p.strip()) > 40 and not p.startswith("=")), "")


def fill_spanish_summaries(df: pd.DataFrame) -> pd.DataFrame:
    """For species without a Spanish summary on iNaturalist, use the Spanish Wikipedia lead paragraph."""
    for i in df.index[df["summary_es"].fillna("") == ""]:
        url = df.at[i, "wikipedia_es"]
        linked = isinstance(url, str) and "/wiki/" in url
        title = url.rsplit("/wiki/", 1)[1].replace("_", " ") if linked else df.at[i, "scientific_name"]
        text, found = article_text(title)
        lead = first_paragraph(text)
        if not lead:  # renamed species are often still under the old name: try the Chilean common name,
            text, found = article_text(df.at[i, "name_es"])  # but only if it lands on one species
            lead = first_paragraph(text) if "especie" in first_paragraph(text)[:400] else ""
        if lead:
            df.at[i, "summary_es"], df.at[i, "wikipedia_es"] = lead, found
        print(f"summary_es for {df.at[i, 'scientific_name']}: {'found' if lead else 'none'}")
        time.sleep(1)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summaries-only", action="store_true",
                        help="only fill missing Spanish summaries in the existing table")
    if parser.parse_args().summaries_only:
        df = fill_spanish_summaries(pd.read_csv(OUT, keep_default_na=False))
        df.to_csv(OUT, index=False, encoding="utf-8")
        print(f"-> {OUT}")
        return

    species = pd.read_csv(SPECIES_CSV)
    ids = species["taxon_id"].tolist()
    print(f"Fetching taxon details for {len(ids)} species...")
    es, en = taxa(ids, "es", place=CHILE), taxa(ids, "en")

    rows = []
    for i, sp in enumerate(species.itertuples(), 1):
        t_es, t_en = es.get(sp.taxon_id, {}), en.get(sp.taxon_id, {})
        iucn, chile_status = statuses(t_es)
        photo = t_es.get("default_photo") or {}
        row = {
            "taxon_id": sp.taxon_id,
            "scientific_name": sp.scientific_name,
            "name_es": t_es.get("preferred_common_name") or sp.name_es,
            "name_en": t_en.get("preferred_common_name") or sp.name_en,
            "establishment_chile": (t_es.get("establishment_means") or {}).get("establishment_means", ""),
            "iucn_status": iucn,
            "chile_status": chile_status,
            "summary_es": plain(t_es.get("wikipedia_summary")),
            "summary_en": plain(t_en.get("wikipedia_summary")),
            "wikipedia_es": t_es.get("wikipedia_url") or "",
            "photo_url": photo.get("medium_url", ""),
            "photo_attribution": photo.get("attribution", ""),
            "inat_url": f"https://www.inaturalist.org/taxa/{sp.taxon_id}",
            **song(sp.taxon_id),
        }
        rows.append(row)
        print(f"[{i}/{len(species)}] {row['name_es']} | {row['establishment_chile']} | song: {'yes' if row.get('sound_url') else 'no'}")

    df = fill_spanish_summaries(pd.DataFrame(rows))
    for col in HAND_COLUMNS:
        df[col] = False if col == "fact_checked" else ""

    # Keep anything already written by hand.
    if OUT.exists():
        old = pd.read_csv(OUT, keep_default_na=False).set_index("taxon_id")
        for col in HAND_COLUMNS:
            if col in old:
                df[col] = df["taxon_id"].map(old[col]).where(df["taxon_id"].isin(old.index), df[col])

    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"\n-> {OUT}")
    print(df["establishment_chile"].value_counts().to_string())
    print(f"songs: {df['sound_url'].notna().sum()} / {len(df)}")


if __name__ == "__main__":
    main()
