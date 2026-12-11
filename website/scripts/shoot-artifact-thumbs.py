#!/usr/bin/env python3
"""Screenshot each artifact for its homepage card (light and dark).

Each shot is the most telling block of the page (charts, not page chrome), padded out with
the page's own background to the card's shape (about 1.2 wide to 1 high).

Needs Playwright with Chrome, Pillow, and a running site:
    npm run build && npx astro preview --port 4329
    python3 scripts/shoot-artifact-thumbs.py [base_url] [slug ...]
Writes public/work/artifacts/<slug>-light.jpg and -dark.jpg.
"""
import asyncio
import io
import sys
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:4329"
ONLY = set(sys.argv[2:])  # slugs to shoot; empty means all
OUT = Path(__file__).resolve().parent.parent / "public" / "work" / "artifacts"
ASPECT = 1.2  # card thumbnail width / height
PAD = 22  # margin kept around the block
# slug -> (page width to lay out at, selector of the block to shoot[, URL hash[, button to click first
# (or ""), then the element to wait for]]); widths chosen so each block is about card-shaped
SHOTS = {
    "budget": (880, "#cat-title, .charts"),
    "neural-net": (1000, ".pg"),
    "llm": (1000, ".pg"),
    "israel-palestine": (1000, ".landgrid"),
    "dino-tree": (1000, "#fan svg", "#view=fan"),
    "pregnancy": (1100, "#art", "#w24"),
    "architecture": (1300, ".sys"),
    "health": (1000, "#grid"),
    "dog-breeds": (1000, ".cls", "&sample=Golden%20Retriever", "", "#top10 li"),  # opens with that sample classified
}
# sticky bars that would cover the shot, and text that would peek in at its edges
HIDE = ".nav,.tl-ctl,#sources,#land .wrap > p,.fanhint{visibility:hidden!important}"


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        for slug, (width, selector, *rest) in SHOTS.items():
            if ONLY and slug not in ONLY:
                continue
            for theme in ("light", "dark"):
                page = await browser.new_page(viewport={"width": width, "height": 1400}, device_scale_factor=1.5)
                await page.goto(f"{BASE}/artifacts/{slug}/embed/index.html?theme={theme}{rest[0] if rest else ''}", wait_until="networkidle")
                await page.add_style_tag(content=HIDE)
                if len(rest) > 1 and rest[1]:
                    await page.locator(rest[1]).first.click()
                if len(rest) > 2:
                    await page.locator(rest[2]).first.wait_for(timeout=120_000)
                await page.wait_for_timeout(3000)
                boxes = [await el.bounding_box() for el in await page.locator(selector).all()]
                left = min(b["x"] for b in boxes) - PAD
                right = max(b["x"] + b["width"] for b in boxes) + PAD
                top = min(b["y"] for b in boxes) - PAD
                bottom = max(b["y"] + b["height"] for b in boxes) + PAD
                bg = await page.evaluate("getComputedStyle(document.body).backgroundColor")
                png = await page.screenshot(full_page=True, clip={"x": left, "y": top, "width": right - left, "height": bottom - top})
                await page.close()

                shot = Image.open(io.BytesIO(png)).convert("RGB")
                rgb = tuple(int(float(v)) for v in bg[bg.index("(") + 1 : bg.index(")")].split(",")[:3])
                w = max(shot.width, round(shot.height * ASPECT))
                h = max(shot.height, round(w / ASPECT))
                card = Image.new("RGB", (w, h), rgb)
                card.paste(shot, ((w - shot.width) // 2, (h - shot.height) // 2))
                path = OUT / f"{slug}-{theme}.jpg"
                card.save(path, quality=82, optimize=True, progressive=True)
                print("wrote", path.relative_to(OUT.parent.parent.parent))
        await browser.close()


asyncio.run(main())
