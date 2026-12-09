"""Record the README demo GIF from the running app (python app/app.py).

Drives the local Gradio app in Microsoft Edge with Playwright, takes screenshots at each
step and joins them into docs/demo.gif.

Usage:
    pip install playwright            # uses the installed Edge; no browser download needed
    python app/app.py &               # in another terminal
    python tools/record_demo.py <photo.jpg> --region Maule --month November
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("photo")
    p.add_argument("--region")
    p.add_argument("--month")
    p.add_argument("--url", default="http://127.0.0.1:7860")
    p.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    p.add_argument("--width", type=int, default=900, help="GIF width in pixels")
    args = p.parse_args()

    frames: list[tuple[Image.Image, int]] = []  # (frame, milliseconds on screen)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        # English browser, so the app starts in English; the GIF ends by switching to Spanish
        page = browser.new_page(viewport={"width": 1280, "height": 1000}, device_scale_factor=1, locale="en-US")

        def snap(ms: int) -> None:
            frames.append((Image.open(io.BytesIO(page.screenshot())).convert("RGB"), ms))

        def wait_for_result(timeout=90, done=("Used ", "Photo only")) -> None:
            start = time.time()
            page.wait_for_timeout(500)
            while time.time() - start < timeout:
                busy = page.locator(".progress-text, .eta-bar, .generating").count()
                if not busy and sum(page.get_by_text(text).count() for text in done):
                    return
                page.wait_for_timeout(300)
            raise TimeoutError("no result from the app")

        page.goto(args.url)
        page.wait_for_selector("input[type=file]", state="attached")
        page.wait_for_timeout(1500)
        snap(1800)

        page.locator("input[type=file]").first.set_input_files(args.photo)
        page.wait_for_timeout(700)
        snap(900)  # photo shown, model working
        wait_for_result()
        page.wait_for_timeout(2500)  # reference photo loads from iNaturalist
        snap(3500)

        for label, value in (("Region (optional)", args.region), ("Month (optional)", args.month)):
            if not value:
                continue
            box = page.get_by_label(label)
            box.click()
            page.wait_for_timeout(300)
            box.fill(value)
            page.wait_for_timeout(500)
            snap(700)
            page.get_by_role("option", name=value, exact=True).click()
            wait_for_result()
            page.wait_for_timeout(1200)
        snap(4000)

        page.get_by_label("Español").check()  # the same result, in Spanish
        wait_for_result(done=("Usó ", "Solo la foto"))
        page.wait_for_timeout(1500)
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
