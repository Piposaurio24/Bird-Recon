"""Check the browser app in a real browser (Edge) before and after deploying.

The Node check (web/check/accuracy.mjs) measures accuracy but runs the models without the page's
worker, so it missed a bug that broke 1 photo in 4 in the browser. This script opens the page,
identifies photos one after another and fails on any error. The photos include ones where MobileNet
is unsure (so the second detector runs), a 4000 x 3000 photo and a PNG.

Usage:
    python tools/serve_web.py &                       # local copy of web/
    python tools/check_web.py --url http://127.0.0.1:8000
    python tools/check_web.py                         # the live Space
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import IMAGES_DIR, SPLITS_CSV  # noqa: E402

LIVE = "https://piposaurio24-chile-bird-id.static.hf.space/"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=LIVE)
    p.add_argument("--photos", type=int, default=25, help="validation photos to try (the first N)")
    args = p.parse_args()

    val = pd.read_csv(SPLITS_CSV).query("split == 'val'")
    files = [str(IMAGES_DIR / f) for f in val["path"].head(args.photos)]
    tmp = Path(tempfile.mkdtemp())
    Image.open(files[0]).convert("RGB").resize((4000, 3000)).save(tmp / "large.jpg", quality=92)
    Image.open(files[1]).convert("RGB").save(tmp / "photo.png")
    files += [str(tmp / "large.jpg"), str(tmp / "photo.png")]

    errors, failed, slow_used, times = [], [], False, []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        page = browser.new_page(locale="en-US")
        page.on("pageerror", lambda e: errors.append(f"page error: {e}"))
        page.on("console", lambda m: m.type == "error" and errors.append(f"console: {m.text}"))
        page.goto(args.url)
        page.wait_for_selector("body[data-ready='1']", timeout=600_000)
        for f in files:
            page.evaluate("document.querySelector('#timing').textContent = ''; document.querySelector('#card').textContent = ''")
            start = time.time()
            page.set_input_files("#file", f)
            page.wait_for_function("document.querySelector('#timing').textContent.length > 0 || "
                                   "document.querySelector('#card .warn')", timeout=600_000)
            times.append(time.time() - start)
            if page.query_selector("#card .warn"):
                failed.append(Path(f).name)
        slow_used = page.evaluate("performance.getEntriesByType('resource').some(e => e.name.includes('det_slow'))")
        browser.close()

    print(f"{len(files) - len(failed)}/{len(files)} photos identified; second detector used: {slow_used}; "
          f"median {sorted(times)[len(times) // 2]:.1f} s per photo")
    for line in failed + errors:
        print("  ", line)
    if failed or errors or not slow_used:
        sys.exit(1)


if __name__ == "__main__":
    main()
