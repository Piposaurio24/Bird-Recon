"""Link each species to its page on avesdechile.cl (Juan Tassara's guide to the birds of Chile).

Only the link is stored. The site's text and photos carry no open license ("no pueden ser reproducidas
o utilizadas sin el consentimiento expreso" of their authors), so the app points to the page rather
than copying from it.

The site has no search; its index of scientific names (aves08.htm) is matched to ours:
    1. the same scientific name,
    2. else the same species epithet stem under another genus (Milvago chimango = Daptrius chimango,
       Spinus barbata = Spinus barbatus), if only one entry has it,
    3. else ALIASES, for species split since the site's taxonomy (the site's page covers ours).

Writes the avesdechile_url column of data/processed/species_info.csv (kept by build_species_info.py).

Usage:
    python src/data/avesdechile_links.py
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PROCESSED  # noqa: E402

SITE = "https://www.avesdechile.cl/"
HEADERS = {"User-Agent": "BirdRecon/0.1 (portfolio project)"}
OUT = PROCESSED / "species_info.csv"
ALIASES = {
    "Troglodytes musculus": "troglodytes aedon",  # southern house wren, split from house wren
    "Numenius hudsonicus": "numenius phaeopus",  # Hudsonian whimbrel, split from whimbrel
}


def normalize(name: str) -> str:
    name = re.sub(r"\([^)]*\)", " ", html.unescape(name))  # "Tachycineta leucopyga (meyeni)"
    return re.sub(r"\s+", " ", name).strip().lower()


def parse_index(page: str) -> dict[str, str]:
    """Scientific name -> page URL, from the site's index of scientific names."""
    links = re.findall(r'href\s*=\s*"(\d+\.htm)"\s*>\s*(?:<[^>]+>\s*)*([^<]+)', page)
    return {normalize(name): SITE + href for href, name in links if normalize(name)}


def match(scientific_name: str, index: dict[str, str]) -> str:
    name = scientific_name.lower()
    if name in index:
        return index[name]
    stem = name.split()[-1][:6]
    hits = {url for n, url in index.items() if len(n.split()) > 1 and n.split()[-1].startswith(stem)}
    if len(hits) == 1:
        return hits.pop()
    alias = ALIASES.get(scientific_name)
    return index.get(alias, "") if alias else ""


def main() -> None:
    r = requests.get(SITE + "aves08.htm", headers=HEADERS, timeout=30)
    r.raise_for_status()
    index = parse_index(r.content.decode("latin-1"))
    info = pd.read_csv(OUT, keep_default_na=False)
    info["avesdechile_url"] = [match(n, index) for n in info["scientific_name"]]
    info.to_csv(OUT, index=False, encoding="utf-8")
    missing = info.loc[info["avesdechile_url"] == "", "scientific_name"].tolist()
    print(f"{len(info) - len(missing)}/{len(info)} linked -> {OUT}" + (f"; no page: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
