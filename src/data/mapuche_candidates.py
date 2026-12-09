"""Find Mapudungun names that Spanish Wikipedia states for each species, for review.

For every species, finds its Spanish Wikipedia article (the linked one, else by scientific name), downloads
the article's plain text and keeps each sentence that mentions Mapudungun / Mapuche, with the
article URL. Nothing is written into species_info.csv: a person (or a reviewer citing the source)
copies the name into name_mapuche and the URL into name_mapuche_source.

Writes data/processed/mapuche_candidates.csv: taxon_id, name_es, sentence, source.

Usage:
    python src/data/mapuche_candidates.py
"""

from __future__ import annotations

import re
import sys
import time
import urllib.parse
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import PROCESSED  # noqa: E402

API = "https://es.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "BirdRecon/0.1 (bird ID portfolio project; research use)"}
PATTERN = re.compile(r"mapudung|mapuche|mapuzug|huilliche|williche", re.I)


def article_text(title: str) -> tuple[str, str]:
    """Plain text and URL of the Spanish Wikipedia article with this title (redirects followed)."""
    params = {"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "titles": title,
              "format": "json", "formatversion": 2, "maxlag": 5}
    for attempt in range(6):
        r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        if r.status_code != 429:
            break
        time.sleep(int(r.headers.get("Retry-After", 0)) or 5 * 2**attempt)  # rate limited: back off
    r.raise_for_status()
    pages = r.json()["query"]["pages"]
    if not pages or "missing" in pages[0]:
        return "", ""
    final = pages[0]["title"]
    return pages[0].get("extract", ""), "https://es.wikipedia.org/wiki/" + urllib.parse.quote(final.replace(" ", "_"))


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+", text) if s.strip()]


def main() -> None:
    info = pd.read_csv(PROCESSED / "species_info.csv")
    rows, found = [], 0
    for r in info.itertuples():
        # iNaturalist links a Spanish article for only some species; the scientific name redirects for most
        if isinstance(r.wikipedia_es, str) and "/wiki/" in r.wikipedia_es:
            title = urllib.parse.unquote(r.wikipedia_es.rsplit("/wiki/", 1)[1]).replace("_", " ")
        else:
            title = r.scientific_name
        text, url = article_text(title)
        found += bool(text)
        for s in sentences(text):
            if PATTERN.search(s):
                rows.append({"taxon_id": r.taxon_id, "name_es": r.name_es, "sentence": s, "source": url})
        time.sleep(1.0)  # be polite to the API
    out = pd.DataFrame(rows, columns=["taxon_id", "name_es", "sentence", "source"])
    out.to_csv(PROCESSED / "mapuche_candidates.csv", index=False)
    print(f"Articles found for {found} of {len(info)} species; {out.taxon_id.nunique()} mention Mapudungun/Mapuche")


if __name__ == "__main__":
    main()
