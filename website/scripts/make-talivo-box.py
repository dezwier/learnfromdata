#!/usr/bin/env python3
"""The Talivo shop's pictures: real card faces and a walnut A7 box, drawn from a card export.

    python3 website/scripts/make-talivo-box.py ~/Downloads/talivo-flashcards-it-en-a7-landscape-….pdf

The export: the A1.1 Vocab deck in the app, A7 landscape with its title card (the page's example
language is Italian, lib/talivoShop.ts EXAMPLE). The cards in CARDS are found by their English word.

Needs macOS (PDFKit renders the pages, through `swift`), Pillow, NumPy and SciPy. Writes into
website/public/work/talivo/shop/:

- cards/<name>-front.jpg and -back.jpg: card faces without the 3 mm bleed (CARDS below);
- cards/guide.jpg: the How to practise card;
- box-open.jpg: a flat lay, the open box with the A1.1 title card, its lid and three cards;
- box-closed.png: the closed box with the engraved logo, on transparency.

The wood is drawn, not photographed: walnut grain from noise, so it is ours to use.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "work" / "talivo" / "shop"
LOGO = ROOT / "public" / "work" / "logos" / "talivo.png"
SANS = "/System/Library/Fonts/Avenir Next.ttc"

# The cards shown, by their English word: the flip cards (lib/talivoShop.ts FLIP_CARDS) and the flat lay.
CARDS = ("cat", "dog", "bread", "coffee")
# Page 0 and 1 are the title card; a card's faces are pages 2k and 2k+1, found by its English
# word; the How to practise card by its heading.

SCALE = 4  # render scale: a 111 mm page is 1258 px wide
BLEED_PT = 3 / 25.4 * 72

TEXT_SWIFT = r"""
import PDFKit
let doc = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1]))!
for p in 0..<doc.pageCount {
  let text = (doc.page(at: p)?.string ?? "").replacingOccurrences(of: "\u{1e}", with: " ")
  print("\u{1e}\(p)\n\(text)")
}
"""

RENDER_SWIFT = r"""
import PDFKit
import AppKit
let a = CommandLine.arguments
let doc = PDFDocument(url: URL(fileURLWithPath: a[1]))!
let scale = CGFloat(Double(a[3])!)
for s in a[4].split(separator: ",") {
  let p = Int(s)!
  guard let page = doc.page(at: p) else { continue }
  let box = page.bounds(for: .mediaBox)
  let w = Int(box.width * scale), h = Int(box.height * scale)
  let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8,
    samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
  NSGraphicsContext.saveGraphicsState()
  let ctx = NSGraphicsContext(bitmapImageRep: rep)!
  NSGraphicsContext.current = ctx
  ctx.cgContext.setFillColor(NSColor.white.cgColor)
  ctx.cgContext.fill(CGRect(x: 0, y: 0, width: w, height: h))
  ctx.cgContext.scaleBy(x: scale, y: scale)
  page.draw(with: .mediaBox, to: ctx.cgContext)
  NSGraphicsContext.restoreGraphicsState()
  try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(a[2])/p\(p).png"))
}
"""


def render_pages(pdf: Path, pages: list[int], into: Path) -> None:
    script = into / "render.swift"
    script.write_text(RENDER_SWIFT)
    subprocess.run(
        ["swift", str(script), str(pdf), str(into), str(SCALE), ",".join(map(str, pages))],
        check=True,
    )


def find_pages(pdf: Path) -> tuple[dict[str, tuple[int, int]], int]:
    """{word: (front page, back page)} for CARDS, and the How to practise page."""
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "text.swift"
        script.write_text(TEXT_SWIFT)
        out = subprocess.run(["swift", str(script), str(pdf)], check=True, capture_output=True, text=True).stdout
    texts = {}
    for chunk in out.split("\x1e")[1:]:
        number, _, text = chunk.partition("\n")
        texts[int(number)] = text
    found = {}
    for word in CARDS:
        # The English face has the word alone on a line (its examples are sentences); the
        # other face of its card (pages 2k and 2k+1) is the language learnt.
        english = next(
            (p for p in sorted(texts) if p >= 2 and any(line.strip().lower() == word for line in texts[p].splitlines())),
            None,
        )
        if english is None:
            sys.exit(f"No card for {word!r} in {pdf.name}")
        found[word] = (english ^ 1, english)
    guide = next((p for p in sorted(texts) if "how to practise" in texts[p].lower()), None)
    if guide is None:
        sys.exit(f"No How to practise card in {pdf.name}")
    return found, guide


def trim_bleed(im: Image.Image) -> Image.Image:
    b = round(BLEED_PT * SCALE)
    return im.crop((b, b, im.width - b, im.height - b)).convert("RGB")


# --- wood -------------------------------------------------------------------------------------

WALNUT = np.array(
    [
        (0.00, (31, 19, 13)),
        (0.30, (52, 33, 23)),
        (0.55, (76, 51, 35)),
        (0.80, (101, 70, 48)),
        (1.00, (128, 92, 63)),
    ],
    dtype=object,
)


def _palette(t: np.ndarray) -> np.ndarray:
    stops = [s for s, _ in WALNUT]
    cols = np.array([c for _, c in WALNUT], dtype=float)
    out = np.empty(t.shape + (3,))
    for ch in range(3):
        out[..., ch] = np.interp(t, stops, cols[:, ch])
    return out


def walnut(w: int, h: int, seed: int) -> Image.Image:
    """Quarter-sawn walnut, the grain along x."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    # Slow waves and a lazy field bend the grain.
    field = gaussian_filter(rng.standard_normal((h // 8 + 2, w // 8 + 2)), (4, 14)) * 70
    bend = map_coordinates(field, [y / 8, x / 8], order=1)
    yw = y + bend + 7 * np.sin(x / 340 + rng.uniform(0, 6)) + 0.04 * x

    def stripes(period: float, amount: float) -> np.ndarray:
        n = rng.standard_normal(int(h * 3 / period) + 64)
        n = gaussian_filter(n, 1.2)
        return np.interp(yw / period + 32, np.arange(n.size), n) * amount

    t = stripes(48, 0.5) + stripes(15, 0.4) + stripes(4.5, 0.28) + stripes(1.6, 0.12)
    # Pores: short dark streaks along the grain.
    pores = gaussian_filter(rng.standard_normal((h, w)), (0.5, 9))
    t += np.clip(pores * 7, -1.6, 0) * 0.22
    t = (t - t.mean()) / (t.std() * 3.2) + 0.5
    rgb = _palette(np.clip(t, 0, 1))
    # A little chatoyance: the finish catches light along a broad band.
    sheen = np.exp(-(((x - w * 0.35) / (w * 0.5)) ** 2)) * 10
    rgb = np.clip(rgb + sheen[..., None], 0, 255)
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


# --- helpers ----------------------------------------------------------------------------------


def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius, fill=255)
    return m


def shade(im: Image.Image, mask: Image.Image, amount: float, colour=(0, 0, 0)) -> Image.Image:
    """Darken (or lighten, with a light colour) im where mask is set."""
    layer = Image.new("RGB", im.size, colour)
    return Image.composite(layer, im, mask.point(lambda v: int(v * amount)))


def drop_shadow(canvas: Image.Image, alpha: Image.Image, at: tuple[int, int], blur: int, offset: tuple[int, int], strength: float) -> None:
    pad = blur * 3
    a = Image.new("L", (alpha.width + 2 * pad, alpha.height + 2 * pad), 0)
    a.paste(alpha, (pad, pad))
    a = a.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * strength))
    dark = Image.new("RGB", a.size, (40, 28, 18))
    canvas.paste(dark, (at[0] - pad + offset[0], at[1] - pad + offset[1]), a)


def place(canvas: Image.Image, im: Image.Image, mask: Image.Image, centre: tuple[int, int], angle: float, shadow=(26, (10, 22), 0.55)) -> None:
    rgba = im.convert("RGBA")
    rgba.putalpha(mask)
    rot = rgba.rotate(angle, resample=Image.BICUBIC, expand=True)
    at = (centre[0] - rot.width // 2, centre[1] - rot.height // 2)
    alpha = rot.getchannel("A")
    drop_shadow(canvas, alpha, at, shadow[0], shadow[1], shadow[2])
    drop_shadow(canvas, alpha, at, 4, (1, 3), 0.35)  # contact shadow
    canvas.paste(rot, at, rot)


def engrave(wood: Image.Image, ink: Image.Image, at: tuple[int, int]) -> Image.Image:
    """Laser engraving: burnt, slightly soft, a hair of highlight on the lower edge."""
    mask = Image.new("L", wood.size, 0)
    mask.paste(ink, at)
    soft = mask.filter(ImageFilter.GaussianBlur(1.2))
    out = shade(wood, soft, 0.82, (22, 12, 6))
    rim = ImageChops.subtract(mask.filter(ImageFilter.GaussianBlur(2)), mask)
    rim = ImageChops.offset(rim, 0, 2)
    return shade(out, rim, 0.25, (190, 150, 110))


# --- box --------------------------------------------------------------------------------------

MM = 8  # px per mm in the scenes
CARD = (105 * MM, 74 * MM)
WALL = 7 * MM
GAP = 1 * MM
OUTER = (CARD[0] + 2 * (WALL + GAP), CARD[1] + 2 * (WALL + GAP))
CORNER = 3 * MM


def card_face(im: Image.Image) -> tuple[Image.Image, Image.Image]:
    face = im.resize(CARD, Image.LANCZOS)
    return face, rounded_mask(CARD, 2 * MM)


def lid(seed: int) -> Image.Image:
    wood = walnut(*OUTER, seed=seed)
    # The edges catch the light: a soft bevel.
    edge = Image.new("L", OUTER, 0)
    ImageDraw.Draw(edge).rounded_rectangle((0, 0, OUTER[0] - 1, OUTER[1] - 1), CORNER, outline=255, width=MM)
    edge = edge.filter(ImageFilter.GaussianBlur(MM * 0.8))
    wood = shade(wood, edge, 0.22, (210, 170, 130))
    logo = Image.open(LOGO).convert("RGBA")
    lw = int(OUTER[0] * 0.36)
    logo = logo.resize((lw, int(logo.height * lw / logo.width)), Image.LANCZOS)
    ink = logo.getchannel("A")
    wood = engrave(wood, ink, ((OUTER[0] - lw) // 2, int(OUTER[1] * 0.25)))
    font = ImageFont.truetype(SANS, int(3.6 * MM), index=2)  # Demi Bold
    text = "A1.1  VOCAB  ·  100  CARDS"
    tm = Image.new("L", OUTER, 0)
    d = ImageDraw.Draw(tm)
    track = 0.9 * MM
    tw = sum(d.textlength(c, font=font) + track for c in text) - track
    x0 = (OUTER[0] - tw) / 2
    for c in text:
        d.text((x0, OUTER[1] * 0.74), c, font=font, fill=255)
        x0 += d.textlength(c, font=font) + track
    return engrave(wood, tm.crop((0, 0) + OUTER), (0, 0))


def open_box(top_card: Image.Image, seed: int) -> Image.Image:
    wood = walnut(*OUTER, seed=seed)
    box = wood.copy()
    inner = (WALL, WALL, OUTER[0] - WALL, OUTER[1] - WALL)
    # The well: dark, the stack of cards seen from above sits a few mm down.
    well = Image.new("RGB", (inner[2] - inner[0], inner[3] - inner[1]), (30, 18, 11))
    face, mask = card_face(top_card)
    well.paste(face, (GAP, GAP), mask)
    # Inner walls throw a shadow on the card from the top-left light.
    sh = Image.new("L", well.size, 0)
    ImageDraw.Draw(sh).rectangle((0, 0, well.width, 3 * MM), fill=255)
    ImageDraw.Draw(sh).rectangle((0, 0, 3 * MM, well.height), fill=255)
    sh = sh.filter(ImageFilter.GaussianBlur(2.2 * MM))
    well = shade(well, sh, 0.6)
    lit = Image.new("L", well.size, 0)
    ImageDraw.Draw(lit).rectangle((0, well.height - 2 * MM, well.width, well.height), fill=255)
    ImageDraw.Draw(lit).rectangle((well.width - 2 * MM, 0, well.width, well.height), fill=255)
    well = shade(well, lit.filter(ImageFilter.GaussianBlur(1.5 * MM)), 0.12, (255, 240, 220))
    box.paste(well, inner[:2])
    # Rim highlight and an outer bevel.
    edge = Image.new("L", OUTER, 0)
    ImageDraw.Draw(edge).rounded_rectangle((0, 0, OUTER[0] - 1, OUTER[1] - 1), CORNER, outline=255, width=int(MM * 0.8))
    ImageDraw.Draw(edge).rectangle(inner, outline=255, width=int(MM * 0.5))
    box = shade(box, edge.filter(ImageFilter.GaussianBlur(MM * 0.6)), 0.18, (215, 175, 135))
    return box


def linen(w: int, h: int) -> Image.Image:
    rng = np.random.default_rng(7)
    base = np.array((236, 230, 220), dtype=float)
    weave = gaussian_filter(rng.standard_normal((h, w)), (0.6, 0.6)) * 2.2
    weave += gaussian_filter(rng.standard_normal((h, w)), (0.4, 12)) * 2.5
    weave += gaussian_filter(rng.standard_normal((h, w)), (12, 0.4)) * 2.5
    y, x = np.mgrid[0:h, 0:w].astype(float)
    vignette = ((x / w - 0.45) ** 2 + (y / h - 0.4) ** 2) * -38
    rgb = base + (weave + vignette)[..., None]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


# --- main -------------------------------------------------------------------------------------


def main(pdf: Path) -> None:
    (OUT / "cards").mkdir(parents=True, exist_ok=True)
    cards, guide_page = find_pages(pdf)
    print("pages:", cards, "guide:", guide_page)
    title = (0, 1)
    pages = sorted({p for pair in cards.values() for p in pair} | set(title) | {guide_page})
    with tempfile.TemporaryDirectory() as tmp:
        render_pages(pdf, pages, Path(tmp))
        faces = {p: trim_bleed(Image.open(Path(tmp) / f"p{p}.png")) for p in pages}

    keep = {f"{n}-{side}.jpg" for n in cards for side in ("front", "back")} | {"guide.jpg"}
    for old in (OUT / "cards").glob("*.jpg"):
        if old.name not in keep:
            old.unlink()
    for name, (front, back) in cards.items():
        for side, p in (("front", front), ("back", back)):
            im = faces[p]
            im.resize((1000, round(1000 * im.height / im.width)), Image.LANCZOS).save(
                OUT / "cards" / f"{name}-{side}.jpg", quality=84, optimize=True, progressive=True
            )
    guide = faces[guide_page]
    guide.resize((1000, round(1000 * guide.height / guide.width)), Image.LANCZOS).save(
        OUT / "cards" / "guide.jpg", quality=84, optimize=True, progressive=True
    )

    # The flat lay.
    W, H = 2400, 1760
    scene = linen(W, H)
    full = Image.new("L", OUTER, 0)
    ImageDraw.Draw(full).rounded_rectangle((0, 0, OUTER[0] - 1, OUTER[1] - 1), CORNER, fill=255)
    place(scene, lid(seed=11), full, (1700, 520), 8, shadow=(30, (14, 28), 0.5))
    place(scene, open_box(faces[title[0]], seed=4), full, (800, 640), -5, shadow=(34, (16, 34), 0.6))
    for name, side, centre, angle in (
        # Side 1 (English) has its photo on the left, side 0 (Italian) on the right.
        ("cat", 1, (980, 1390), -9),
        ("dog", 1, (1560, 1290), 5),
        ("coffee", 0, (1900, 1420), -3),
    ):
        face, mask = card_face(faces[cards[name][side]])
        place(scene, face, mask, centre, angle, shadow=(16, (6, 14), 0.45))
    scene.resize((1800, 1320), Image.LANCZOS).save(OUT / "box-open.jpg", quality=84, optimize=True, progressive=True)

    # The closed box, on transparency.
    pad = 90
    closed = Image.new("RGBA", (OUTER[0] + 2 * pad, OUTER[1] + 2 * pad), (0, 0, 0, 0))
    shadow = Image.new("L", closed.size, 0)
    shadow.paste(full, (pad + 10, pad + 26))
    shadow = shadow.filter(ImageFilter.GaussianBlur(28)).point(lambda v: int(v * 0.5))
    closed.paste(Image.new("RGBA", closed.size, (40, 28, 18, 255)), (0, 0), shadow)
    top = lid(seed=11).convert("RGBA")
    top.putalpha(full)
    closed.alpha_composite(top, (pad, pad))
    closed.resize((closed.width * 3 // 4, closed.height * 3 // 4), Image.LANCZOS).save(OUT / "box-closed.png", optimize=True)
    print("wrote", OUT)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).expanduser())
