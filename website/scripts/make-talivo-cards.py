#!/usr/bin/env python3
"""The Talivo page's flip cards ("Two sides"): one card from each of four exports, four languages.

    python3 website/scripts/make-talivo-cards.py it=~/Downloads/talivo-flashcards-it-en-….pdf \\
        lt=~/Downloads/talivo-flashcards-lt-en-….pdf am=~/Downloads/ethiopian.pdf ja=~/Downloads/talivo-flashcards-jp-en-….pdf

Each export is an A1.1 Vocab deck in the app, A7 landscape. CARDS says which card of it is shown,
by the word on its back (the learner's own language, English here). Writes
website/public/work/talivo/shop/cards/<code>-<name>-front.jpg (the language learnt) and -back.jpg,
the faces without their bleed; lib/talivoShop.ts FLIP_CARDS lists them.

Needs macOS (PDFKit renders the pages, through `swift`) and Pillow; it shares the rendering of
make-talivo-box.py.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

_spec = importlib.util.spec_from_file_location("talivo_box", Path(__file__).with_name("make-talivo-box.py"))
box = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(box)

# Export code: (file name, the word on the card's back).
CARDS = {
    "it": ("cat", "cat"),
    "lt": ("dog", "dog"),
    "am": ("coffee", "coffee"),
    "ja": ("tea", "tea"),
}


def page_texts(pdf: Path) -> dict[int, str]:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "text.swift"
        script.write_text(box.TEXT_SWIFT)
        out = subprocess.run(["swift", str(script), str(pdf)], check=True, capture_output=True, text=True).stdout
    texts = {}
    for chunk in out.split("\x1e")[1:]:
        number, _, text = chunk.partition("\n")
        texts[int(number)] = text
    return texts


def main(pdfs: dict[str, Path]) -> None:
    out = box.OUT / "cards"
    out.mkdir(parents=True, exist_ok=True)
    for code, pdf in pdfs.items():
        name, word = CARDS[code]
        texts = page_texts(pdf)
        # The back has the word alone on a line (its example is a sentence); the other face
        # of its card (pages 2k and 2k+1) is the language learnt.
        back = next(
            (p for p in sorted(texts) if p >= 2 and any(line.strip().lower() == word for line in texts[p].splitlines())),
            None,
        )
        if back is None:
            sys.exit(f"No card for {word!r} in {pdf.name}")
        front = back ^ 1
        with tempfile.TemporaryDirectory() as tmp:
            box.render_pages(pdf, [front, back], Path(tmp))
            for side, p in (("front", front), ("back", back)):
                im = box.trim_bleed(Image.open(Path(tmp) / f"p{p}.png"))
                im.resize((1000, round(1000 * im.height / im.width)), Image.LANCZOS).save(
                    out / f"{code}-{name}-{side}.jpg", quality=84, optimize=True, progressive=True
                )
        print(f"{code}-{name}: pages {front}, {back} of {pdf.name}")


if __name__ == "__main__":
    args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if sorted(args) != sorted(CARDS):
        sys.exit(__doc__)
    main({code: Path(path).expanduser() for code, path in args.items()})
