#!/usr/bin/env python3
"""Make the homepage card picture of each web app (light and dark).

Each picture is built from the app's real page: two blocks of it are shot (a large one, shown in
a browser window, and a small one floating in front of it) and set on a stage in the app's tint,
like the phones on the mobile app cards.

Needs Playwright with Chrome, and the site running (npm run dev, port 4321):
    python3 scripts/make-webapp-thumbs.py [base_url] [slug ...]
Writes public/work/web-apps/<slug>-light.jpg and -dark.jpg. The private apps (Accounting, Code,
Ride Map) and App Monitoring are shot on production, in their signed-out demo.
"""
import asyncio
import base64
import sys
from urllib.parse import urlsplit, urlunsplit
from pathlib import Path

from playwright.async_api import async_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith("http") else "http://localhost:4321"
ONLY = {a for a in sys.argv[1:] if not a.startswith("http")}
OUT = Path(__file__).resolve().parent.parent / "public" / "work" / "web-apps"
PRIVATE = "https://private.learnfromdata.ai"

# A block is a dict: sel (CSS selector), or text (the element holding it) and up (parents higher),
# or clip (x, y, width, height); then w and h keep only its top-left part, dx and dy shift it.
P = f"{PRIVATE}"
APPS = {
    "budget": ("/artifacts/budget/embed/index.html", 1000, "#c0563f",
               dict(sel=".charts"), dict(sel="#kpis", w=362)),
    "neural-net": ("/artifacts/neural-net/embed/index.html", 1000, "#4a63c9",
                   dict(text="Hidden layers", up=1), dict(sel=".outbox", h=380)),
    "llm": ("/artifacts/llm/embed/index.html", 1000, "#3d4fd1",
            dict(text="What could come next", up=1), dict(text="The model writes", up=1, h=300)),
    "israel-palestine": ("/artifacts/israel-palestine/embed/index.html", 1000, "#2f7d63",
                         dict(sel=".landgrid"), dict(text="74,790", up=1)),
    "dino-tree": ("/artifacts/dino-tree/embed/index.html#view=fan", 1100, "#5f9e6e",
                  dict(sel="#fan svg"), dict(sel=".river", dx=40, w=420)),
    "pregnancy": ("/artifacts/pregnancy/embed/index.html#w24", 1100, "#d47a8c",
                  dict(sel="#art", dy=70), dict(sel=".facts", w=405)),
    "architecture": ("/artifacts/architecture/embed/index.html", 1300, "#c9962f",
                     dict(sel=".sys"), dict(text="What do people", up=3, w=420)),
    "health": ("/artifacts/health/embed/index.html", 1000, "#d0574b",
               dict(sel="#grid", h=560), dict(sel="#kpis", w=458)),
    "dog-breeds": ("/artifacts/dog-breeds/embed/index.html?sample=Golden%20Retriever", 1000, "#b8862f",
                   dict(sel=".cls", w=560), dict(sel=".res", h=330), "#top10 li"),
    "usage": ("https://learnfromdata.ai/monitoring/app/?embed=1&view=hosting", 1200, "#c9962f",
              dict(sel="#railway", h=640), dict(url="https://learnfromdata.ai/monitoring/app/?embed=1&view=status", sel="main", dx=20, dy=40, w=520, h=330)),
    "accounting": (f"{P}/accounting/app/?embed=1#pnl", 1200, "#b07d2b",
                   dict(text="Year by year", up=1, w=760, h=520), dict(text="Profit before tax", up=2, w=430), "text=Other income"),
    "code": (f"{P}/code/app/?embed=1", 1200, "#6f95c4",
             dict(sel="#code", w=620, h=560), dict(sel=".charts .panel:nth-child(2)")),
    "rides": (f"{P}/rides/app/?embed=1", 1300, "#a77bc2",
              dict(clip=(380, 330, 920, 640)), dict(sel="#panel", h=380)),
}

PAD = 18
W, H = 1200, 900  # cards run from about 1.15 to 1.6 wide per high: what matters stays in x 90–1110, y 80–820


async def elements(root, b):
    if "sel" in b:
        return await root.locator(b["sel"]).all()
    el = root.get_by_text(b["text"], exact=False).first
    up = b.get("up", 0)
    return [(await el.evaluate_handle(f"(e) => {{ for (let i = 0; i < {up}; i++) e = e.parentElement; return e; }}")).as_element()]


async def grab(page, root, b):
    """Shoot a block: (png, width, height in CSS pixels)."""
    full = False
    if "clip" in b:
        x, y, w, h = b["clip"]
        clip = {"x": x, "y": y, "width": w, "height": h}
    else:
        els = await elements(root, b)
        vh = page.viewport_size["height"]
        boxes = [x for x in [await e.bounding_box() for e in els] if x and x["width"] > 0]
        left = max(0, min(x["x"] for x in boxes) - PAD) + b.get("dx", 0)
        top = min(x["y"] for x in boxes) - PAD + b.get("dy", 0)
        right = max(x["x"] + x["width"] for x in boxes) + PAD
        bottom = max(x["y"] + x["height"] for x in boxes) + PAD
        clip = {"x": left, "y": top, "width": min(right - left, b.get("w", 1e9)), "height": min(bottom - top, b.get("h", 1e9))}
        # On screen as it is (pinned blocks stay where they are): shoot the screen; else the page.
        if top < 0 or top + clip["height"] > vh:
            full = True
            clip["y"] += await page.evaluate("scrollY")
            clip["y"] = max(0, clip["y"])
    return await page.screenshot(full_page=full, clip=clip), clip["width"], clip["height"]


def themed(url, theme):
    if not url.startswith("http"):
        url = BASE + url
    parts = urlsplit(url)
    return urlunsplit(parts._replace(query="&".join(q for q in (parts.query, f"theme={theme}") if q)))


async def shoot(browser, slug, theme):
    url, width, tint, big, small, *wait = APPS[slug]
    ctx = await browser.new_context(viewport={"width": width, "height": 1400}, device_scale_factor=2, color_scheme=theme)
    await ctx.add_init_script(f"try{{localStorage.setItem('lfd-theme','{theme}')}}catch(e){{}};document.cookie='lfd-theme={theme}; path=/'")
    page = await ctx.new_page()
    shots, loaded, root = [], None, None
    for block in (big, small):
        if block.get("url", url) != loaded:
            loaded = block.get("url", url)
            await page.goto(themed(loaded, theme), wait_until="networkidle", timeout=90_000)
            # Private apps draw inside an embedded frame: find blocks there.
            root = next((f for f in page.frames if "embed=1" in f.url and f != page.main_frame), page.main_frame)
            await root.add_style_tag(content=".nav,.tl-ctl,#sources,.fanhint{visibility:hidden!important}")
            if wait:
                await root.locator(wait[0]).first.wait_for(timeout=120_000)
            await page.wait_for_timeout(4000)
            if root != page.main_frame:  # a bar pinned inside the frame would cover the blocks
                await root.evaluate("""() => { for (const e of document.querySelectorAll('body *')) {
                    if (['sticky', 'fixed'].includes(getComputedStyle(e).position)) e.style.position = 'static'; } }""")
        shots.append(await grab(page, root, block))
    bg = await root.evaluate("getComputedStyle(document.body).backgroundColor")
    await ctx.close()
    return shots, bg, tint


def stage(shots, bg, tint, theme):
    big, small = (base64.b64encode(s[0]).decode() for s in shots)
    # the small block at about its size on the page, so its text reads
    k = min(1.2, 430 / shots[1][1], 350 / shots[1][2])
    cw, ch = round(shots[1][1] * k), round(shots[1][2] * k)
    # the large block fills the window's width, unless that would hide more than a quarter of it
    bw = round(shots[0][1] * min(800 / shots[0][1], 572 / (0.72 * shots[0][2])))
    dark = theme == "dark"
    back = (
        f"radial-gradient(120% 90% at 78% 8%, color-mix(in srgb, {tint} 55%, #17130f) 0%, color-mix(in srgb, {tint} 18%, #110e0b) 55%, #0d0b09 100%)"
        if dark
        else f"radial-gradient(120% 90% at 78% 8%, color-mix(in srgb, {tint} 42%, #fff8ec) 0%, color-mix(in srgb, {tint} 16%, #f6efe3) 58%, color-mix(in srgb, {tint} 8%, #efe6d8) 100%)"
    )
    chrome = "#26211c" if dark else "#fbf8f2"
    dot = "rgba(255,255,255,.16)" if dark else "rgba(0,0,0,.13)"
    edge = "rgba(255,255,255,.10)" if dark else "rgba(0,0,0,.08)"
    return f"""<!doctype html><html><head><style>
html,body{{margin:0;width:{W}px;height:{H}px;overflow:hidden}}
body{{background:{back};position:relative}}
body::after{{content:"";position:absolute;inset:0;background:radial-gradient(70% 60% at 30% 100%, color-mix(in srgb,{tint} 30%, transparent), transparent 70%);opacity:{.5 if dark else .35}}}
.scene{{position:absolute;inset:0;perspective:2400px;z-index:1}}
.win{{position:absolute;left:118px;top:128px;width:800px;height:610px;border-radius:18px;overflow:hidden;
 background:{bg};box-shadow:0 2px 0 {edge} inset,0 40px 80px -20px rgba(0,0,0,{.7 if dark else .28}),0 12px 28px rgba(0,0,0,{.4 if dark else .12});
 outline:1px solid {edge};transform:rotateY(9deg) rotateX(4deg) rotateZ(-1.5deg);transform-origin:70% 50%}}
.bar{{height:38px;background:{chrome};display:flex;align-items:center;gap:9px;padding:0 18px;border-bottom:1px solid {edge}}}
.bar i{{width:12px;height:12px;border-radius:50%;background:{dot}}}
.bar b{{margin-left:20px;height:18px;width:300px;border-radius:9px;background:{dot};opacity:.6}}
.win .img{{position:absolute;top:38px;left:0;right:0;bottom:0;background:url(data:image/png;base64,{big}) center top/{bw}px auto no-repeat}}
.chip{{position:absolute;right:112px;bottom:112px;width:{cw}px;height:{ch}px;border-radius:16px;overflow:hidden;background:{bg};
 box-shadow:0 34px 70px -14px rgba(0,0,0,{.75 if dark else .32}),0 8px 20px rgba(0,0,0,{.45 if dark else .14});outline:1px solid {edge};
 transform:rotateZ(2deg) translateZ(80px)}}
.chip img{{display:block;width:100%;height:100%}}
</style></head><body><div class="scene">
<div class="win"><div class="bar"><i></i><i></i><i></i><b></b></div><div class="img"></div></div>
<div class="chip"><img src="data:image/png;base64,{small}"></div>
</div></body></html>"""


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        for slug in APPS:
            if ONLY and slug not in ONLY:
                continue
            for theme in ("light", "dark"):
                shots, bg, tint = await shoot(browser, slug, theme)
                page = await browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
                await page.set_content(stage(shots, bg, tint, theme), wait_until="load")
                path = OUT / f"{slug}-{theme}.jpg"
                await page.screenshot(path=str(path), type="jpeg", quality=84)
                await page.close()
                print("wrote", path.relative_to(OUT.parent.parent.parent))
        await browser.close()


asyncio.run(main())
