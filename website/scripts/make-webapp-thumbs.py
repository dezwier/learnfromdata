#!/usr/bin/env python3
"""Make the homepage card picture of each web app (one, dark, for both site themes).

A picture is the app's own visuals, lifted off its page with nothing around them (a painting, a
photo, a map, a network) and laid out as one image: no screens, no buttons.

Needs Playwright with Chrome and the site running (npm run dev, port 4321):
    python3 scripts/make-webapp-thumbs.py [base_url] [slug ...]
Writes public/work/web-apps/<slug>.jpg. The private apps (Accounting, Code,
Ride Map) and App Monitoring are taken from production, in their signed-out demo.
"""
import asyncio
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from playwright.async_api import async_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith("http") else "http://localhost:4321"
ONLY = {a for a in sys.argv[1:] if not a.startswith("http")}
OUT = Path(__file__).resolve().parent.parent / "public" / "work" / "web-apps"
PRIVATE_THUMBS = Path(__file__).resolve().parents[2] / "private" / "auth" / "thumbs"
FETCHED = {}
W, H = 1200, 900  # cards run from about 1.15 to 1.6 wide per high: what matters stays in x 90–1110, y 80–820


def themed(url, theme):
    if not url.startswith("http"):
        url = BASE + url
    parts = urlsplit(url)
    return urlunsplit(parts._replace(query="&".join(q for q in (parts.query, f"theme={theme}") if q)))


class Page:
    """One app page, loaded in a theme, to lift visuals off."""

    def __init__(self, browser, url, width, theme, wait=None):
        self.browser, self.url, self.width, self.theme, self.wait = browser, url, width, theme, wait

    async def __aenter__(self):
        self.ctx = await self.browser.new_context(viewport={"width": self.width, "height": 1100}, device_scale_factor=2, color_scheme=self.theme)
        await self.ctx.add_init_script(f"try{{localStorage.setItem('lfd-theme','{self.theme}')}}catch(e){{}};document.cookie='lfd-theme={self.theme}; path=/'")
        self.page = await self.ctx.new_page()
        await self.page.goto(themed(self.url, self.theme), wait_until="networkidle", timeout=90_000)
        # Private apps draw inside an embedded frame: lift from there.
        self.root = next((f for f in self.page.frames if "embed=1" in f.url and f != self.page.main_frame), self.page.main_frame)
        if self.wait:
            await self.root.locator(self.wait).first.wait_for(timeout=120_000)
        await self.page.wait_for_timeout(4000)
        return self

    async def __aexit__(self, *exc):
        await self.ctx.close()

    async def lift(self, selector, nth=0, keep_bg=False, hide="", css=""):
        """The element alone, everything else on the page hidden, as a PNG data URL."""
        el = self.root.locator(selector).nth(nth)
        await el.scroll_into_view_if_needed()
        await el.evaluate("e => e.setAttribute('data-lift', '')")
        style = await self.root.add_style_tag(content=(
            "body *{visibility:hidden!important} [data-lift],[data-lift] *{visibility:visible!important}"
            + ("" if keep_bg else " html,body{background:transparent!important}")
            + (f" {hide}{{visibility:hidden!important}}" if hide else "") + " " + css
        ))
        await self.page.wait_for_timeout(600)
        box = await el.bounding_box()
        png = await self.page.screenshot(clip=box, omit_background=not keep_bg)
        await el.evaluate("e => e.removeAttribute('data-lift')")
        await style.evaluate("s => s.remove()")
        return "data:image/png;base64," + base64.b64encode(png).decode()

    async def fetch(self, path):
        """A file on the site, as a data URL; kept once fetched (the Mesozoica API limits requests)."""
        if path not in FETCHED:
            for attempt in range(6):
                try:
                    with urllib.request.urlopen(urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"})) as r:
                        FETCHED[path] = f"data:{r.headers.get_content_type()};base64," + base64.b64encode(r.read()).decode()
                        break
                except urllib.error.HTTPError as e:
                    if e.code != 429 or attempt == 5:
                        raise
                    await asyncio.sleep(10 * (attempt + 1))
        return FETCHED[path]

    async def eval(self, js):
        return await self.root.evaluate(js)


# ---------------------------------------------------------------- stage

def stage(theme, tint, body):
    dark = theme == "dark"
    back = (
        f"radial-gradient(110% 90% at 70% 12%, color-mix(in srgb, {tint} 48%, #15110d) 0%, color-mix(in srgb, {tint} 16%, #100d0a) 58%, #0b0908 100%)"
        if dark
        else f"radial-gradient(110% 90% at 70% 12%, color-mix(in srgb, {tint} 38%, #fffaf1) 0%, color-mix(in srgb, {tint} 17%, #f6efe3) 60%, color-mix(in srgb, {tint} 10%, #ece3d4) 100%)"
    )
    shade = ".55" if dark else ".22"
    return f"""<!doctype html><html><head><style>
html,body{{margin:0;width:{W}px;height:{H}px;overflow:hidden}}
body{{background:{back};position:relative;font-family:"Instrument Serif",Georgia,serif;color:{'#efe6d6' if dark else '#2a2118'}}}
body::after{{content:"";position:absolute;inset:0;pointer-events:none;background:radial-gradient(120% 100% at 50% 40%, transparent 55%, rgba(0,0,0,{'.45' if dark else '.10'}) 100%)}}
.abs{{position:absolute}}
.shadow{{filter:drop-shadow(0 30px 40px rgba(0,0,0,{shade})) drop-shadow(0 6px 10px rgba(0,0,0,{shade}))}}
.print{{position:absolute;border-radius:14px;overflow:hidden;box-shadow:0 36px 70px -18px rgba(0,0,0,{'.8' if dark else '.38'}),0 8px 18px rgba(0,0,0,{'.5' if dark else '.16'})}}
.print img{{display:block;width:100%;height:100%;object-fit:cover}}
.cap{{font-size:32px;letter-spacing:.01em;opacity:.8}}
</style></head><body>{body}</body></html>"""


# ---------------------------------------------------------------- apps

async def dino_tree(browser, theme):
    async with Page(browser, "/artifacts/dino-tree/embed/index.html#view=fan", 1100, theme) as p:
        fan = await p.lift("#fan svg")
        imgs = [await p.fetch(f"/dino-tree/img/960/Original/{n}.webp") for n in ("Albertosaurus", "Brachiosaurus", "Stegosaurus")]
    body = f"""
<img class="abs" src="{fan}" style="left:50%;top:50%;width:1500px;transform:translate(-50%,-46%);opacity:{.22 if theme == 'dark' else .3}">
<div class="print" style="left:120px;top:250px;width:330px;height:440px;transform:rotate(-9deg)"><img src="{imgs[0]}"></div>
<div class="print" style="right:120px;top:250px;width:330px;height:440px;transform:rotate(8deg)"><img src="{imgs[2]}"></div>
<div class="print" style="left:50%;top:110px;width:420px;height:560px;transform:translateX(-50%) rotate(-1deg)"><img src="{imgs[1]}"></div>
"""
    return stage(theme, "#5f9e6e", body)


async def dog_breeds(browser, theme):
    dogs = []
    for breed in ("Pembroke", "Golden Retriever", "Siberian Husky"):
        async with Page(browser, f"/artifacts/dog-breeds/embed/index.html?sample={breed.replace(' ', '%20')}", 1100, theme, wait="#top10 li") as p:
            name, pct = await p.eval("""(() => { const li = document.querySelector('#top10 li');
                const t = li.innerText.split('\\n').map(s => s.trim()).filter(Boolean);
                return [t.find(s => /[a-z]/i.test(s) && !/%/.test(s)), t.find(s => /%/.test(s))]; })()""")
            # the sample's own photo (sharp, whole); the lifted one only where the heatmap lies over it
            index = await p.eval(f"fetch('model/breeds.json').then(r => r.json()).then(b => (Array.isArray(b) ? b : b.breeds).map(x => x.name ?? x).indexOf({breed!r}))")
            own = await p.fetch(f"/artifacts/dog-breeds/embed/model/samples/{index:03d}.jpg")
            dogs.append((own if breed != "Golden Retriever" else await p.lift("#photo"), await p.lift("#overlay"), name, pct))
    dark = theme == "dark"
    pill = "rgba(20,16,12,.82)" if dark else "rgba(255,251,244,.93)"
    track = "rgba(255,255,255,.14)" if dark else "rgba(0,0,0,.09)"

    def card(d, style, heatmap):
        photo, heat, name, pct = d
        width = pct.replace("%", "").strip()
        return f"""<div class="print" style="{style}">
  <img src="{photo}" style="position:absolute;inset:0;object-position:center 30%">{f'<img src="{heat}" style="position:absolute;inset:0;opacity:.85">' if heatmap else ''}
  <div class="abs" style="left:16px;right:16px;bottom:16px;padding:12px 16px 13px;border-radius:12px;background:{pill}">
    <div style="font:600 21px/1.1 Outfit,system-ui,sans-serif;display:flex;justify-content:space-between;gap:12px"><span>{name}</span><span style="color:#c9962f">{pct}</span></div>
    <div style="margin-top:9px;height:6px;border-radius:3px;background:{track}"><div style="height:100%;width:{width}%;border-radius:3px;background:#c9962f"></div></div>
  </div></div>"""

    body = (
        card(dogs[0], "left:70px;top:300px;width:300px;height:400px;transform:rotate(-7deg)", False)
        + card(dogs[2], "right:70px;top:300px;width:300px;height:400px;transform:rotate(6deg)", False)
        + card(dogs[1], "left:50%;top:200px;width:540px;height:420px;transform:translateX(-50%) rotate(-1deg)", True)
    )
    return stage(theme, "#b8862f", body)


async def budget(browser, theme):
    async with Page(browser, "/artifacts/budget/embed/index.html", 1100, theme) as p:
        await p.eval("""(() => { const el = document.querySelectorAll('.js-plotly-plot')[1];
            Plotly.restyle(el, {showscale: false});
            return Plotly.relayout(el, {paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
                'geo.bgcolor': 'rgba(0,0,0,0)', 'geo.showocean': false, 'geo.showland': false, 'geo.showlakes': false,
                'geo.showcountries': false, 'geo.showcoastlines': false, 'geo.showframe': false, 'geo.showsubunits': false}); })()""")
        await p.page.wait_for_timeout(1500)
        europe = await p.lift(".js-plotly-plot", 1)
    body = f"""
<div class="abs" style="left:50%;top:50%;transform:translate(-50%,-50%) perspective(1600px) rotateX(28deg) rotateZ(-6deg)">
  <img class="shadow" src="{europe}" style="width:1080px;display:block">
</div>
"""
    return stage(theme, "#c0563f", body)


async def israel_palestine(browser, theme):
    async with Page(browser, "/artifacts/israel-palestine/embed/index.html", 1100, theme) as p:
        maps = [await p.lift(f"#m{i}") for i in range(3)]
    body = "".join(
        f"""<div class="abs" style="left:{150 + i * 310}px;top:70px;width:280px;text-align:center">
  <img class="shadow" src="{m}" style="height:690px;display:block;margin:0 auto">
  <div class="cap" style="margin-top:14px">{c}</div></div>"""
        for i, (m, c) in enumerate(zip(maps, ["1947", "1949", "Today"]))
    )
    return stage(theme, "#2f7d63", body)


async def neural_net(browser, theme):
    async with Page(browser, "/artifacts/neural-net/embed/index.html", 1100, theme) as p:
        await p.page.wait_for_timeout(8000)  # let it learn a while
        plane = await p.lift("#map", keep_bg=True)
        net = await p.lift("#net", hide="#net button, #net .layers", css="#net, #net *{color:transparent!important}")
    body = f"""
<div class="print" style="right:110px;top:150px;width:560px;height:560px;border-radius:20px;transform:perspective(1400px) rotateY(-14deg) rotateX(6deg)"><img src="{plane}"></div>
<img class="abs shadow" src="{net}" style="left:60px;top:250px;width:560px">
"""
    return stage(theme, "#4a63c9", body)


async def pregnancy(browser, theme):
    async with Page(browser, "/artifacts/pregnancy/embed/index.html", 1100, theme) as p:
        art = await p.lift("#heroart")
    return stage(theme, "#d47a8c", f"""<img class="abs shadow" src="{art}" style="left:50%;top:50%;width:760px;transform:translate(-50%,-50%)">""")


async def brain(browser, theme):
    async with Page(browser, "/artifacts/brain/embed/index.html", 1300, theme, wait="#stage.ready") as p:
        await p.root.evaluate("() => { window.__brain.flyTo('home', 0); window.__brain.zoom(0.8) }")
        art = await p.lift("#stage canvas", css=".stage-col{position:fixed!important;inset:0!important;height:auto!important;padding:0!important}")
    return stage(theme, "#6f7fd0", f"""<img class="abs shadow" src="{art}" style="left:50%;top:50%;width:1180px;transform:translate(-50%,-52%)">""")


async def llm(browser, theme):
    async with Page(browser, "/artifacts/llm/embed/index.html", 1100, theme) as p:
        arcs = await p.lift(".sent")
        emap = await p.lift("#emap")
    body = f"""
<img class="abs shadow" src="{emap}" style="left:50%;top:300px;width:620px;transform:translateX(-50%)">
<img class="abs shadow" src="{arcs}" style="left:50%;top:120px;width:1040px;transform:translateX(-50%)">
"""
    return stage(theme, "#3d4fd1", body)


async def health(browser, theme):
    async with Page(browser, "/artifacts/health/embed/index.html", 1100, theme) as p:
        plots = [await p.lift(".plot", n) for n in range(4)]
    body = f"""
<img class="abs shadow" src="{plots[0]}" style="left:90px;top:110px;width:1020px">
<img class="abs shadow" src="{plots[2]}" style="left:90px;top:520px;width:500px">
<img class="abs shadow" src="{plots[3]}" style="left:610px;top:520px;width:500px">
"""
    return stage(theme, "#d0574b", body)


async def architecture(browser, theme):
    async with Page(browser, "/artifacts/architecture/embed/index.html", 1300, theme) as p:
        sys_ = await p.lift(".sys")
    return stage(theme, "#c9962f", f"""<img class="abs shadow" src="{sys_}" style="left:50%;top:50%;width:1040px;transform:translate(-50%,-50%)">""")


async def usage(browser, theme):
    async with Page(browser, "https://learnfromdata.ai/monitoring/app/?embed=1&view=hosting", 1200, theme, wait="#c-CPU_USAGE") as p:
        cpu = await p.lift("#c-CPU_USAGE")
        mem = await p.lift("#c-MEMORY_USAGE_GB")
    body = f"""
<img class="abs shadow" src="{cpu}" style="left:60px;top:90px;width:900px">
<img class="abs shadow" src="{mem}" style="right:60px;top:470px;width:720px">
"""
    return stage(theme, "#c9962f", body)


async def code(browser, theme):
    async with Page(browser, "https://private.learnfromdata.ai/code/app/?embed=1", 1200, theme, wait="#c-code-total") as p:
        total = await p.lift("#c-code-total")
        change = await p.lift("#c-code-change")
    body = f"""
<img class="abs shadow" src="{total}" style="left:80px;top:120px;width:800px">
<img class="abs shadow" src="{change}" style="right:80px;top:470px;width:600px">
"""
    return stage(theme, "#6f95c4", body)


async def rides(browser, theme):
    async with Page(browser, "https://private.learnfromdata.ai/rides/app/?embed=1", 1300, theme, wait="#map canvas") as p:
        await p.root.get_by_role("button", name="Colour").click()
        await p.page.wait_for_timeout(5000)
        world = await p.lift("#map", keep_bg=True, hide=".mapboxgl-control-container")
    body = f"""<div class="print" style="inset:0;border-radius:0"><img src="{world}" style="object-position:58% 40%;transform:scale(1.25);filter:saturate(.6) brightness(.97) contrast(.95)"></div>"""
    return stage(theme, "#a77bc2", body)


async def accounting(browser, theme):
    async with Page(browser, "https://private.learnfromdata.ai/accounting/app/?embed=1#pnl", 1200, theme, wait="text=Other income") as p:
        tiles = [await p.lift(".tiles .tile", n) for n in (0, 1, 4)]
        # Income and costs per year, from the Year by year table
        years = await p.eval("""(() => {
            const rows = [...document.querySelectorAll('tr')];
            const num = s => Number(s.replace(/[^0-9,-]/g, '').replace(/\\./g, '').replace(',', '.'));
            const pick = label => { const r = rows.find(r => r.innerText.trim().startsWith(label)); return r ? [...r.querySelectorAll('td')].map(td => num(td.innerText)).filter(n => !isNaN(n) && n) : []; };
            return { income: pick('Total income'), costs: pick('Total expenses') }; })()""")
    inc = list(reversed(years["income"][:6])) or [1]
    cost = list(reversed(years["costs"][:6])) or [0] * len(inc)
    top = max(inc + cost)
    bars = "".join(
        f"""<div style="display:flex;gap:10px;align-items:flex-end;height:100%">
  <div style="width:46px;height:{i / top * 100:.1f}%;border-radius:8px 8px 3px 3px;background:linear-gradient(#6fcf97,#2f8a5a)"></div>
  <div style="width:46px;height:{c / top * 100:.1f}%;border-radius:8px 8px 3px 3px;background:linear-gradient(#f08a7a,#b8473a)"></div></div>"""
        for i, c in zip(inc, cost)
    )
    body = f"""
<div class="abs" style="left:90px;right:90px;top:110px;height:560px;display:flex;justify-content:space-between;align-items:flex-end;opacity:.9">{bars}</div>
<img class="abs shadow" src="{tiles[0]}" style="left:120px;top:560px;width:330px">
<img class="abs shadow" src="{tiles[1]}" style="left:450px;top:610px;width:330px">
<img class="abs shadow" src="{tiles[2]}" style="right:110px;top:560px;width:330px">
"""
    return stage(theme, "#b07d2b", body)


async def admin(browser, theme):
    """Admin is never shown signed out: its picture is the users of each app over the last year,
    as shapes only (no counts or axes), from scripts/.admin-users.json (gitignored; Admin's
    users/over-time, read while signed in). It goes to the login service's thumbs, for admins."""
    data = json.loads((Path(__file__).parent / ".admin-users.json").read_text())
    colours = {a["slug"]: a["color"] for a in json.loads((Path(__file__).parents[2] / "apps.json").read_text())["apps"]}
    order = sorted((k for k in data if not k.startswith("_")), key=lambda k: data[k][-1])
    top = max(max(data[k]) for k in order)
    x0, x1, y0, y1 = 110, 980, 780, 130
    paths = []
    for k in order:
        v = data[k]
        pts = [(x0 + (x1 - x0) * i / (len(v) - 1), y0 - (y0 - y1) * n / top) for i, n in enumerate(v)]
        line = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        c = colours.get(k, "#c9962f")
        paths.append(f"""<linearGradient id="g-{k}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{c}" stop-opacity=".45"/><stop offset="1" stop-color="{c}" stop-opacity="0"/></linearGradient>
<path d="{line} L{x1} {y0} L{x0} {y0}Z" fill="url(#g-{k})"/>
<path d="{line}" fill="none" stroke="{c}" stroke-width="6" stroke-linejoin="round" stroke-linecap="round" style="filter:drop-shadow(0 0 14px {c})"/>""")
    logos = []
    ends = sorted(((data[k][-1], k) for k in order), reverse=True)
    last_y = -1e9
    for n, k in ends:
        y = y0 - (y0 - y1) * n / top
        y = max(y, last_y + 74)  # keep the marks apart where the lines end close together
        last_y = y
        logo = Path(__file__).parents[1] / "public" / "work" / "logos" / f"{k}-mark.png"
        logos.append(f"""<img class="abs shadow" src="data:image/png;base64,{base64.b64encode(logo.read_bytes()).decode()}" style="left:{x1 + 26}px;top:{y - 32:.0f}px;width:64px;height:64px;border-radius:16px">""")
    body = f"""<svg class="abs" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
{''.join(f'<line x1="{x0}" x2="{x1}" y1="{y}" y2="{y}" stroke="rgba(255,255,255,.06)" stroke-width="2"/>' for y in range(y1, y0 + 1, 130))}
{''.join(paths)}</svg>{''.join(logos)}"""
    return stage(theme, "#1f8f8f", body)


APPS = {
    "dino-tree": dino_tree,
    "dog-breeds": dog_breeds,
    "budget": budget,
    "israel-palestine": israel_palestine,
    "neural-net": neural_net,
    "pregnancy": pregnancy,
    "brain": brain,
    "llm": llm,
    "health": health,
    "architecture": architecture,
    "usage": usage,
    "code": code,
    "rides": rides,
    "accounting": accounting,
    "admin": admin,
}


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome")
        for slug, make in APPS.items():
            if ONLY and slug not in ONLY:
                continue
            if slug == "admin" and not (Path(__file__).parent / ".admin-users.json").exists():
                print("skipped admin: no scripts/.admin-users.json")
                continue
            for theme in ("dark",):  # one dark picture, shown in both site themes
                html = await make(browser, theme)
                page = await browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
                await page.set_content(html, wait_until="load")
                await page.wait_for_timeout(300)
                # Admin's picture is served by the login service, to admins only (never public).
                path = (PRIVATE_THUMBS if slug == "admin" else OUT) / f"{slug}.jpg"
                await page.screenshot(path=str(path), type="jpeg", quality=86)
                await page.close()
                print("wrote", path)
        await browser.close()


asyncio.run(main())
