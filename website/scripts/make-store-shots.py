#!/usr/bin/env python3
"""Compose store-style screenshots (as for Talivo and Mesozoica): a dark patchwork
background in the app's colours, the app mark, a two-line serif headline, and the real
phone screenshot in a rounded phone shape with a Dynamic Island.

Usage (from website/):
    python3 scripts/make-store-shots.py cycletravels ~/Downloads
    python3 scripts/make-store-shots.py talivo ../../talivo/marketing/app-store/source
Needs Pillow. Output: public/work/<app>/NN-<name>.jpg, 800x1738. An app with a "framed" folder
also gets each shot at twice that size there (from the full phone capture), which
scripts/store_screenshots.py prefers: the store sizes are larger than the website's.
"""
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "public" / "work"
FONT = "/System/Library/Fonts/NewYork.ttf"  # Apple's serif; close to the Talivo headline face
W, H = 800, 1738
PHONE = (77, 295, 645, 1398)  # x, y, w, h: same geometry as the Talivo/Mesozoica shots
RADIUS = 74

APPS = {
    "talivo": {
        # walnut and gold; the sources are the App Store captures in talivo/marketing/app-store/source
        "logo": "/Users/desiredewaele/git/talivo/app/assets/images/app_logo_mark_transparant.png",
        "logo_mode": "color",
        "framed": "/Users/desiredewaele/git/talivo/marketing/app-store/framed",
        "ground": "#1e130c",
        "vignette": "#120b06",
        "blocks": [
            (0, 0, W, 780, "#4a2f1c"),
            (0, 0, 165, 780, "#3a2415"),
            (0, 780, W, H, "#1e130c"),
            (575, 780, W, 1260, "#5c3c1d"),
            (0, 1200, 290, H, "#2a1a10"),
        ],
        "shots": [
            ("01-card-napoleon.png", "01-card-napoleon", "Culture on every card"),
            ("02-card-cat.png", "02-card-cat", "Every word, seen and heard"),
            ("03-cards-grid.png", "03-cards-grid", "Your whole deck at a glance"),
            ("04-symbols.png", "04-symbols", "Read any script, sign by sign"),
            ("05-learn-bins.png", "05-learn-bins", "Master vocabulary that sticks"),
            ("06-course-path.png", "06-course-path", "Grammar from the foundations up"),
            ("07-profile.png", "07-profile", "Track progress. Earn your trophies."),
        ],
    },
    "cycletravels": {
        "logo": "/Users/desiredewaele/git/cycle_travels/frontend/assets/images/logo_transparent.png",
        # patchwork blocks: (x0, y0, x1, y1, colour)
        "blocks": [
            (0, 0, W, 780, "#3a5a4a"),
            (0, 0, 165, 780, "#24443c"),
            (0, 780, W, H, "#16231e"),
            (575, 780, W, 1260, "#2b3f35"),
            (0, 1200, 290, H, "#1d3029"),
        ],
        "shots": [
            ("IMG_6488.PNG", "01-map", "All your rides on one map"),
            ("IMG_6492.PNG", "02-ride", "Relive every ride"),
            ("IMG_6489.PNG", "03-trip", "Every trip, summed up"),
            ("IMG_6493.PNG", "04-travels", "Journeys worth remembering"),
            ("IMG_6494.PNG", "05-rides", "Every ride, synced and sorted"),
        ],
    },
    "encyclopia": {
        "logo": "/Users/desiredewaele/git/encyclopia/flutter/assets/branding/splash_mark_dark.png",
        "logo_mode": "color",
        "blocks": [
            (0, 0, W, 780, "#2b394c"),
            (0, 0, 165, 780, "#22303f"),
            (0, 780, W, H, "#141a23"),
            (575, 780, W, 1260, "#23362f"),
            (0, 1200, 290, H, "#1b2431"),
        ],
        "shots": [
            ("IMG_6503.PNG", "01-universe", "Every topic on one living map"),
            ("IMG_6504.PNG", "02-lesson", "Learn one idea at a time"),
            ("IMG_6505.PNG", "03-check", "Quick checks that make it stick"),
            ("IMG_6495.PNG", "04-explore", "From dinosaurs to diapers"),
            ("IMG_6497.PNG", "05-learn", "Lessons on what matters to you"),
            ("IMG_6498.PNG", "06-feedback", "Know right away why it's right"),
            ("IMG_6496.PNG", "07-review", "Remember it for good"),
            ("IMG_6502.PNG", "08-profile", "See what you are learning about"),
        ],
    },
}


def font(size):
    f = ImageFont.truetype(FONT, size)
    try:
        f.set_variation_by_axes([30, 600, 0])  # optical size (text cut), weight semibold, grade
    except Exception:
        pass
    return f


def wrap(draw, text, fnt, max_w):
    """Two balanced lines (as on the Talivo/Mesozoica shots): pick the split whose
    longer line is shortest."""
    words = text.split()
    if len(words) < 2:
        return [text]
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        widest = max(draw.textlength(a, font=fnt), draw.textlength(b, font=fnt))
        if best is None or widest < best[0]:
            best = (widest, [a, b])
    return best[1]


def white_mark(path, size):
    logo = Image.open(path).convert("RGBA")
    logo.thumbnail((size, size), Image.LANCZOS)
    r, g, b, a = logo.split()
    # dark line art -> white, keep transparency
    lum = Image.merge("RGB", (r, g, b)).convert("L")
    alpha = ImageChops.multiply(a, ImageChops.invert(lum).point(lambda v: min(255, v * 2)))
    white = Image.new("RGBA", logo.size, (243, 239, 230, 0))
    white.putalpha(alpha)
    return white


def compose(cfg, src, title, scale=1):
    """The shot at 800 wide, or [scale] times that (the same layout, sharper)."""
    def k(v):
        return round(v * scale)

    W, H = k(globals()["W"]), k(globals()["H"])
    canvas = Image.new("RGB", (W, H), cfg.get("ground", "#16231e"))
    d = ImageDraw.Draw(canvas)
    for x0, y0, x1, y1, c in cfg["blocks"]:
        d.rectangle((k(x0), k(y0), k(x1), k(y1)), fill=c)
    # soft vignette so the blocks read as one surface
    shade = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shade).rectangle((0, 0, W, H), fill=0)
    grad = Image.linear_gradient("L").resize((W, H)).point(lambda v: int(v * 0.35))
    canvas = Image.composite(Image.new("RGB", (W, H), cfg.get("vignette", "#0d1512")), canvas, grad)

    if cfg.get("logo_mode") == "color":
        mark = Image.open(cfg["logo"]).convert("RGBA")
        mark = mark.crop(mark.getbbox())
        mark.thumbnail((k(54), k(54)), Image.LANCZOS)
    else:
        mark = white_mark(cfg["logo"], k(54))
    # Same vertical rhythm as the Talivo/Mesozoica shots: mark ~58-108, headline ink
    # ~145-250, phone from 295 (about 45px clear above the phone).
    canvas.paste(mark, ((W - mark.width) // 2, k(56)), mark)

    d = ImageDraw.Draw(canvas)
    fnt = font(k(54))
    lines = wrap(d, title, fnt, k(640))
    y = k(132)
    for line in lines:
        tw = d.textlength(line, font=fnt)
        d.text(((W - tw) / 2, y), line, font=fnt, fill="#f3efe6")
        y += k(62)

    x, y0, pw, ph = (k(v) for v in PHONE)
    radius = k(RADIUS)
    # shadow
    sh = Image.new("L", (W, H), 0)
    ImageDraw.Draw(sh).rounded_rectangle((x + k(6), y0 + k(18), x + pw - k(6), y0 + ph + k(10)), radius, fill=150)
    sh = sh.filter(ImageFilter.GaussianBlur(k(26)))
    canvas = Image.composite(Image.new("RGB", (W, H), "#050807"), canvas, sh)

    shot = Image.open(src).convert("RGB").resize((pw, ph), Image.LANCZOS)
    # anti-aliased rounded corners: draw the mask at 4x and scale down
    big = Image.new("L", (pw * 4, ph * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle((0, 0, pw * 4 - 1, ph * 4 - 1), radius * 4, fill=255)
    mask = big.resize((pw, ph), Image.LANCZOS)
    canvas.paste(shot, (x, y0), mask)

    d = ImageDraw.Draw(canvas)
    island_w, island_h = k(200), k(58)
    ix = x + (pw - island_w) // 2
    d.rounded_rectangle((ix, y0 + k(18), ix + island_w, y0 + k(18) + island_h), island_h // 2, fill="#000000")
    return canvas


def main():
    app = sys.argv[1]
    src_dir = Path(sys.argv[2]).expanduser()
    cfg = APPS[app]
    out = OUT / app
    out.mkdir(parents=True, exist_ok=True)
    for fname, name, title in cfg["shots"]:
        img = compose(cfg, src_dir / fname, title)
        path = out / f"{name}.jpg"
        img.save(path, "JPEG", quality=86, optimize=True, progressive=True)
        print("wrote", path.relative_to(OUT.parent.parent))
        if cfg.get("framed"):
            framed = Path(cfg["framed"])
            framed.mkdir(parents=True, exist_ok=True)
            compose(cfg, src_dir / fname, title, scale=2).save(framed / f"{name}.jpg", "JPEG", quality=92, optimize=True)
            print("wrote", framed / f"{name}.jpg")


if __name__ == "__main__":
    main()
