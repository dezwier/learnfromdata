#!/usr/bin/env python3
"""Store screenshots for an app, from the phone shots the website already shows.

    python3 scripts/store_screenshots.py encyclopia [cycletravels ...]

Reads the app's `shots` from website/src/lib/apps.ts (already framed, with their own
headline) and fits each one, whole, to the store sizes, in the app repo next to this one:

    marketing/play-store/screenshots/   1080 x 1920 (9:16, Play's promotion minimum)
    marketing/play-store/foldable-*/    1920 x 1920, 2048 x 1536, 1200 x 1920 (Play foldables)
    marketing/app-store/iphone-6.9/     1320 x 2868
    marketing/app-store/iphone-6.5/     1284 x 2778
    marketing/app-store/ipad-13/        2064 x 2752 (apps that run on iPad)
    marketing/app-store/header/universal.png  5244 x 2950, App Store header and search-result art

A blurred copy of the shot fills the edges. The website shots are 800 px wide, so the
App Store sizes enlarge them: keep the originals at full size for sharper store images.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "website"
APPS_TS = WEBSITE / "src" / "lib" / "apps.ts"
APPS_JSON = ROOT / "apps.json"

OUTPUTS = (
    ("play-store/screenshots", (1080, 1920)),
    # Play's optional foldable set: unfolded 1:1 and 4:3, folded portrait 10:16.
    ("play-store/foldable-1x1", (1920, 1920)),
    ("play-store/foldable-4x3", (2048, 1536)),
    ("play-store/foldable-10x16", (1200, 1920)),
    ("app-store/iphone-6.9", (1320, 2868)),
    ("app-store/iphone-6.5", (1284, 2778)),
    ("app-store/ipad-13", (2064, 2752)),
)


def app_block(slug: str) -> str:
    text = APPS_TS.read_text()
    start = text.find(f'slug: "{slug}"')
    if start < 0:
        sys.exit(f"{slug}: not in {APPS_TS}")
    end = text.find("slug:", start + 1)
    return text[start : end if end > 0 else len(text)]


def shots(slug: str) -> list[tuple[Path, str]]:
    block = app_block(slug)
    named = re.search(r"shots:\s*(\w+),", block)
    if named:  # a list kept in work.ts (talivoShots, mesozoicaShots)
        work = (APPS_TS.parent / "work.ts").read_text()
        start = work.find(f"export const {named.group(1)}")
        block = work[start : work.find("];", start)] if start >= 0 else ""
    found = re.findall(r'\{\s*src:\s*"([^"]+)",\s*alt:\s*"([^"]+)"\s*\}', block)
    if not found:
        sys.exit(f"{slug}: no shots in {APPS_TS}")
    return [(WEBSITE / "public" / src.lstrip("/"), alt) for src, alt in found]


def repo(slug: str) -> Path:
    for app in json.loads(APPS_JSON.read_text())["apps"]:
        if app["slug"] == slug:
            path = ROOT.parent / app["github"].split("/")[1]
            for candidate in (path, ROOT.parent / slug, ROOT.parent / slug.replace("travels", "_travels")):
                if candidate.is_dir():
                    return candidate
    sys.exit(f"{slug}: no app repo found next to {ROOT}")


def compose(shot: Image.Image, size: tuple[int, int]) -> Image.Image:
    """The shot whole, fitted to the store size; a blurred copy of it fills the edges."""
    w, h = size
    cover = max(w / shot.width, h / shot.height)
    back = shot.resize((int(shot.width * cover) + 1, int(shot.height * cover) + 1), Image.LANCZOS)
    back = back.crop(((back.width - w) // 2, (back.height - h) // 2, (back.width - w) // 2 + w, (back.height - h) // 2 + h))
    canvas = Image.blend(back.filter(ImageFilter.GaussianBlur(40)), Image.new("RGB", size, (0, 0, 0)), 0.25)
    fit = min(w / shot.width, h / shot.height)
    img = shot.resize((round(shot.width * fit), round(shot.height * fit)), Image.LANCZOS)
    canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return canvas


def header(paths: list[Path], size: tuple[int, int] = (5244, 2950)) -> Image.Image:
    """App Store header and search-result art (one Universal asset): the shots fanned out
    on a dark backdrop, the website's first shot large in the centre safe area."""
    w, h = size
    with Image.open(paths[0]) as first:
        corner = first.convert("RGB").getpixel((4, 4))
    top, bottom = tuple(min(255, int(c * 1.25) + 8) for c in corner), tuple(int(c * 0.45) for c in corner)
    canvas = Image.new("RGB", size)
    for y in range(h):
        t = y / h
        canvas.paste(tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3)), (0, y, w, y + 1))
    order = paths[:7]  # the first in the centre, the rest alternating left and right, outward
    # Slots from the outside in, so the centre shot is drawn last, on top.
    slots = []  # (index into order, x offset in card widths, scale, angle)
    for k in range(1, len(order)):
        side = -1 if k % 2 else 1
        step = (k + 1) // 2
        slots.append((k, side * step * 0.78, 1 - 0.1 * step, -side * 4 * step))
    slots.sort(key=lambda s: -abs(s[1]))
    slots.append((0, 0.0, 1.0, 0))
    card_h = int(h * 0.80)
    for index, offset, scale, angle in slots:
        with Image.open(order[index]) as im:
            shot = im.convert("RGB")
        ch = int(card_h * scale)
        cw = int(shot.width * ch / shot.height)
        card = shot.resize((cw, ch), Image.LANCZOS).convert("RGBA")
        radius = int(cw * 0.07)
        mask = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, cw - 1, ch - 1], radius=radius, fill=255)
        card.putalpha(mask)
        card = card.rotate(angle, resample=Image.BICUBIC, expand=True)
        x = int(w / 2 + offset * int(card_h * shot.width / shot.height) - card.width / 2)
        y = int(h / 2 - card.height / 2)
        shadow = Image.new("L", size, 0)
        shadow.paste(card.getchannel("A").point(lambda a: int(a * 0.55)), (x + 30, y + 50))
        canvas.paste((0, 0, 0), (0, 0), shadow.filter(ImageFilter.GaussianBlur(60)))
        canvas.paste(card, (x, y), card)
    return canvas


def main(slugs: list[str]) -> None:
    for slug in slugs:
        target = repo(slug) / "marketing"
        for folder, size in OUTPUTS:
            out = target / folder
            out.mkdir(parents=True, exist_ok=True)
            for old in out.glob("*.png"):
                old.unlink()
            for path, _alt in shots(slug)[:8]:
                # The full-size render make-store-shots.py leaves in the app repo, when there is one.
                full = target / "app-store" / "framed" / path.name
                with Image.open(full if full.exists() else path) as shot:
                    image = compose(shot.convert("RGB"), size)
                image.save(out / f"{path.stem}.png", optimize=True)
        art = target / "app-store" / "header"
        art.mkdir(parents=True, exist_ok=True)
        header([path for path, _ in shots(slug)]).save(art / "universal.png", optimize=True)
        print(f"{slug}: {len(shots(slug)[:8])} shots -> {target}/play-store, {target}/app-store")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
