"""Upload app/ to a Hugging Face Space (creates the Space on first run).

Needs a Hugging Face write token: run `hf auth login` once, or set HF_TOKEN.
The fine-tuned weights (app/model.pt, ~173 MB) are not in git; they go straight to the Space,
which stores large files with Git LFS/Xet automatically.

Usage:
    python src/export_app.py --name bioclip_ft_crop    # refresh app/ first
    python src/deploy_space.py                          # -> https://huggingface.co/spaces/<user>/chile-bird-id
    python src/deploy_space.py --dry-run                # list what would be uploaded
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT  # noqa: E402

APP = ROOT / "app"
IGNORE = ["__pycache__/*", "*.pyc", "flagged/*", ".gradio/*"]
REQUIRED = ["README.md", "app.py", "text.py", "i18n.py", "requirements.txt", "model.pt", "model_meta.json", "prior.json", "prior.py",
            "species_info.csv"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="chile-bird-id", help="Space name")
    p.add_argument("--private", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    missing = [f for f in REQUIRED if not (APP / f).exists()]
    if missing:
        sys.exit(f"app/ is incomplete ({', '.join(missing)}): run src/export_app.py first")
    files = sorted(f for f in APP.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    for f in files:
        print(f"  {f.relative_to(APP)}  {f.stat().st_size / 1e6:.1f} MB")
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]  # fails clearly if not logged in
    repo_id = f"{user}/{args.name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=APP, repo_id=repo_id, repo_type="space", ignore_patterns=IGNORE,
                      commit_message="Deploy from Bird-Recon")
    print(f"Uploaded. The Space builds in a few minutes: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
