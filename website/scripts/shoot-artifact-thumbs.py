#!/usr/bin/env python3
"""Screenshot each artifact for its homepage card (light and dark).

Needs Playwright with Chrome, and a running site:
    npm run build && npx astro preview --port 4329
    python3 scripts/shoot-artifact-thumbs.py [base_url]
Writes public/work/artifacts/<slug>-light.jpg and -dark.jpg.
"""
import asyncio
import sys
from pathlib import Path

from playwright.async_api import async_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:4329"
OUT = Path(__file__).resolve().parent.parent / "public" / "work" / "artifacts"
# slug -> CSS selector of the most telling part of the page
SHOTS = {"budget": "#map", "neural-net": "#playground", "israel-palestine": "#land"}


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        for slug, selector in SHOTS.items():
            for theme in ("light", "dark"):
                page = await browser.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=1.5)
                await page.goto(f"{BASE}/artifacts/{slug}/embed/?theme={theme}", wait_until="networkidle")
                await page.wait_for_timeout(2500)
                target = page.locator(selector).first
                await target.scroll_into_view_if_needed()
                path = OUT / f"{slug}-{theme}.jpg"
                await target.screenshot(path=str(path), type="jpeg", quality=82)
                print("wrote", path.relative_to(OUT.parent.parent.parent))
                await page.close()
        await browser.close()


asyncio.run(main())
