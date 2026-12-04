#!/usr/bin/env python3
"""Homepage card images for each artifact (light and dark): one visual from the page,
centred on the page's own background, without headings or captions.

Needs Playwright with Chrome, Pillow, and a running site:
    npm run build && npx astro preview --port 4329
    python3 scripts/shoot-artifact-thumbs.py [base_url]
Writes public/work/artifacts/<slug>-light.jpg and -dark.jpg.
"""
import asyncio
import io
import sys
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:4329"
OUT = Path(__file__).resolve().parent.parent / "public" / "work" / "artifacts"

# slug -> (element to shoot, CSS that strips text around it, seconds to wait, share of the frame it fills)
SHOTS = {
    "budget": ("#map", "#map-h,#map-cap{display:none}", 3, 0.86),
    "neural-net": (".sq", "", 9, 0.80),
    "israel-palestine": (".maps", ".maps h3,.maps .cap,.map .city text,.map .sea{display:none}", 3, 0.84),
}
W, H = 1500, 1080  # card thumbs are about 1.2-1.45 wide; the visual sits in the middle so any crop works


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        for slug, (selector, css, wait, fill) in SHOTS.items():
            for theme in ("light", "dark"):
                page = await browser.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=2)
                await page.goto(f"{BASE}/artifacts/{slug}/embed/?theme={theme}", wait_until="networkidle")
                if css:
                    await page.add_style_tag(content=css)
                await page.wait_for_timeout(wait * 1000)
                target = page.locator(selector).first
                await target.scroll_into_view_if_needed()
                await page.wait_for_timeout(300)
                bg = await page.evaluate("getComputedStyle(document.body).backgroundColor")
                shot = Image.open(io.BytesIO(await target.screenshot())).convert("RGB")
                await page.close()

                rgb = tuple(int(float(v)) for v in bg[bg.index("(") + 1 : bg.index(")")].split(",")[:3])
                canvas = Image.new("RGB", (W, H), rgb)
                scale = min(W * fill / shot.width, H * fill / shot.height)
                shot = shot.resize((round(shot.width * scale), round(shot.height * scale)), Image.LANCZOS)
                canvas.paste(shot, ((W - shot.width) // 2, (H - shot.height) // 2))
                path = OUT / f"{slug}-{theme}.jpg"
                canvas.save(path, quality=84, optimize=True, progressive=True)
                print("wrote", path.relative_to(OUT.parent.parent.parent))
        await browser.close()


asyncio.run(main())
