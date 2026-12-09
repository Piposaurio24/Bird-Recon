"""Upload the browser app (web/) to a free static Hugging Face Space.

Before: python src/web/export_onnx.py && python src/web/export_data.py, and `npm install` in web/check
(it provides onnxruntime-web, whose browser files are copied to web/vendor/ort/).

Usage:
    python src/web/deploy_web.py               # -> https://huggingface.co/spaces/<user>/chile-bird-id
    python src/web/deploy_web.py --dry-run     # list what would be uploaded
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT  # noqa: E402

WEB = ROOT / "web"
ORT = WEB / "check" / "node_modules" / "onnxruntime-web" / "dist"
ORT_FILES = ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
REQUIRED = ["README.md", "index.html", "app.js", "pipeline.js", "exif.js", "style.css", "data/meta.json",
            "data/prior.json", "data/species.json", "data/text.json", "models/classifier.onnx",
            "models/det_fast.onnx", "models/det_slow.onnx"]
IGNORE = ["check/*", "models/accuracy_*", "**/*.map"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="chile-bird-id", help="Space name")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    (WEB / "vendor" / "ort").mkdir(parents=True, exist_ok=True)
    for f in ORT_FILES:
        if not (ORT / f).exists():
            sys.exit(f"missing {ORT / f}: run `npm install` in web/check first")
        shutil.copy(ORT / f, WEB / "vendor" / "ort" / f)
    missing = [f for f in REQUIRED if not (WEB / f).exists()]
    if missing:
        sys.exit(f"web/ is incomplete ({', '.join(missing)}): run src/web/export_onnx.py and export_data.py")

    files = sorted(f for f in WEB.rglob("*") if f.is_file() and "check" not in f.relative_to(WEB).parts)
    for f in files:
        print(f"  {f.relative_to(WEB).as_posix()}  {f.stat().st_size / 1e6:.1f} MB")
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{args.name}"
    api.create_repo(repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(folder_path=WEB, repo_id=repo_id, repo_type="space", ignore_patterns=IGNORE,
                      commit_message="Deploy the browser app from Bird-Recon")
    print(f"Uploaded: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
