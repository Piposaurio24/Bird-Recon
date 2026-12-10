"""Record the README demo GIF from the browser app (web/), live or local.

Drives the page in Microsoft Edge with Playwright, takes screenshots at each step and joins
them into docs/demo.gif: upload a photo, add region and month, then switch to Spanish.

Usage:
    pip install playwright            # uses the installed Edge; no browser download needed
    python tools/record_demo.py <photo.jpg> --region Maule --month 11
    python tools/record_demo.py <photo.jpg> --url http://127.0.0.1:8000   # python tools/serve_web.py
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
LIVE = "https://piposaurio24-chile-bird-id.static.hf.space/"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("photo")
    p.add_argument("--region", help="as in the region list, e.g. Maule")
    p.add_argument("--month", help="1-12")
    p.add_argument("--url", default=LIVE)
    p.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    p.add_argument("--width", type=int, default=900, help="GIF width in pixels")
    args = p.parse_args()

    frames: list[tuple[Image.Image, int]] = []  # (frame, milliseconds on screen)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        # English browser, so the app starts in English; the GIF ends by switching to Spanish
        page = browser.new_page(viewport={"width": 1200, "height": 1000}, device_scale_factor=1, locale="en-US")

        def snap(ms: int) -> None:
            frames.append((Image.open(io.BytesIO(page.screenshot())).convert("RGB"), ms))

        def wait_for_result() -> None:
            page.wait_for_function("document.querySelector('#thinking').hidden && "
                                   "document.querySelector('#timing').textContent.length > 0", timeout=600_000)
            page.wait_for_timeout(300)

        def clear_timing() -> None:
            page.evaluate("document.querySelector('#timing').textContent = ''")

        page.goto(args.url)
        page.wait_for_selector("#intro:not(:empty)")
        # Load the models before recording: a visitor waits for this only once.
        page.wait_for_selector("body[data-ready='1']", timeout=600_000)
        page.wait_for_timeout(800)
        snap(1800)

        page.set_input_files("#file", args.photo)
        page.wait_for_timeout(250)
        snap(700)  # photo shown, model working
        wait_for_result()
        page.wait_for_function("document.querySelector('#ref-photo').complete", timeout=30_000)
        page.wait_for_timeout(500)
        snap(3800)

        for sel, value in (("#region", args.region), ("#month", args.month)):
            if value:
                clear_timing()
                page.select_option(sel, value)
                wait_for_result()
                snap(1400)
        frames[-1] = (frames[-1][0], 3800)

        clear_timing()
        page.click("[data-lang=es]")  # the same result, in Spanish
        wait_for_result()
        page.wait_for_timeout(500)
        snap(4500)
        browser.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    h = round(frames[0][0].height * args.width / frames[0][0].width)
    imgs = [f.resize((args.width, h), Image.LANCZOS) for f, _ in frames]
    # one shared palette keeps colours stable from frame to frame and the file small
    pal = imgs[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    imgs = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=[ms for _, ms in frames], loop=0,
                 optimize=True)
    print(f"wrote {out} ({len(imgs)} frames, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
