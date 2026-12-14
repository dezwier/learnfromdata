#!/usr/bin/env python3
"""Copy Talivo's language flags (the app's own, talivo/app/assets/languages/<code>.png) into the
site, for the card shop's language picker: public/work/talivo/flags/<code>.png, 48 px wide.

    python3 website/scripts/sync-talivo-flags.py   # needs the talivo repo next to this one

Rerun it when the app gets a new language; a language without a flag shows a globe.
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parents[1] / "talivo" / "app" / "assets" / "languages"
OUT = ROOT / "public" / "work" / "talivo" / "flags"
WIDTH = 48  # shown 24 px wide, sharp on 2x screens


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    count = 0
    for src in sorted(SOURCE.glob("*.png")):
        im = Image.open(src).convert("RGBA")
        im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS)
        im.save(OUT / src.name, optimize=True)
        count += 1
    print(f"{count} flags -> {OUT}")


if __name__ == "__main__":
    main()
