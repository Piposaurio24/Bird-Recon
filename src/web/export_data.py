"""Copy the app's data into web/data/ as JSON for the browser app.

    meta.json      model settings (temperature, prior weight, test scores) and the class order
    prior.json     the place + season prior (same file as app/prior.json)
    species.json   per species: names, status, facts, links, reference photo and song with credits
    text.json      the interface text in Spanish and English (app/i18n.py) and the regions (app/app.py)

Usage: python src/web/export_data.py   (after src/export_app.py has filled app/)
"""

from __future__ import annotations

import ast
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT  # noqa: E402

APP, OUT = ROOT / "app", ROOT / "web" / "data"
FIELDS = ["scientific_name", "name_es", "name_en", "establishment_chile", "iucn_status", "chile_status",
          "summary_es", "summary_en", "fact_es", "fact_en", "name_mapuche", "photo_url", "photo_attribution",
          "inat_url", "sound_url", "sound_attribution", "avesdechile_url"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(APP / "model.pt", map_location="cpu", weights_only=False)
    meta = json.loads((APP / "model_meta.json").read_text(encoding="utf-8"))
    meta["classes"] = ckpt["classes"]
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    shutil.copy(APP / "prior.json", OUT / "prior.json")
    info = pd.read_csv(APP / "species_info.csv", keep_default_na=False).set_index("taxon_id")
    species = {str(t): {f: info.loc[t, f] for f in FIELDS} for t in ckpt["classes"]}
    (OUT / "species.json").write_text(json.dumps(species, ensure_ascii=False), encoding="utf-8")
    sys.path.insert(0, str(APP))
    from i18n import TEXT  # noqa: PLC0415

    tree = ast.parse((APP / "app.py").read_text(encoding="utf-8"))
    regions = next(ast.literal_eval(n.value) for n in tree.body
                   if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "REGIONS")
    (OUT / "text.json").write_text(json.dumps({"text": TEXT, "regions": regions}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(f"wrote {', '.join(f.name for f in sorted(OUT.iterdir()))} to {OUT}")


if __name__ == "__main__":
    main()
