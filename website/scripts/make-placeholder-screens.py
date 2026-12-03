#!/usr/bin/env python3
"""Draw placeholder app screens (SVG) for apps that have no real screenshots yet.

Writes into public/work/<app>/. Screens use each app's own palette and real feature
names; text that would be user data is drawn as neutral skeleton bars.
Run: python3 scripts/make-placeholder-screens.py   (from website/)
Replace the files with real screenshots when they exist (same names, or update
src/lib/apps.ts).
"""
from pathlib import Path
import math

OUT = Path(__file__).resolve().parent.parent / "public" / "work"
W, H = 390, 844
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif"


def svg(w, h, body, bg):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}"><rect width="{w}" height="{h}" fill="{bg}"/>{body}</svg>\n')


def status_bar(ink):
    return (f'<text x="28" y="34" font-size="15" font-weight="600" fill="{ink}">9:41</text>'
            f'<g fill="{ink}"><rect x="318" y="24" width="4" height="8" rx="1"/><rect x="324" y="21" width="4" height="11" rx="1"/>'
            f'<rect x="330" y="18" width="4" height="14" rx="1"/><rect x="342" y="20" width="22" height="12" rx="3" fill="none" stroke="{ink}" stroke-width="1.5"/>'
            f'<rect x="344.5" y="22.5" width="15" height="7" rx="1.5"/></g>')


def bar(x, y, w, h=8, fill="#000", op=0.12, r=4):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" opacity="{op}"/>'


def tabbar(items, active, ink, acc, bg, line):
    n = len(items)
    out = f'<rect x="0" y="{H-84}" width="{W}" height="84" fill="{bg}"/><line x1="0" y1="{H-84}" x2="{W}" y2="{H-84}" stroke="{line}"/>'
    for i, label in enumerate(items):
        cx = W / n * (i + .5)
        c = acc if i == active else ink
        op = 1 if i == active else .45
        out += (f'<g opacity="{op}"><circle cx="{cx}" cy="{H-58}" r="9" fill="none" stroke="{c}" stroke-width="2"/>'
                f'<text x="{cx}" y="{H-34}" font-size="11" text-anchor="middle" fill="{c}" font-weight="{600 if i == active else 500}">{label}</text></g>')
    return out + f'<rect x="{W/2-67}" y="{H-12}" width="134" height="5" rx="2.5" fill="{ink}" opacity=".85"/>'


# ---------------------------------------------------------------- CycleTravels
def cycle_route():
    g, page, ink = "#5E8B73", "#EEEEEE", "#1d2521"
    b = ""
    # map
    b += '<defs><clipPath id="m"><rect x="0" y="0" width="390" height="560"/></clipPath></defs><g clip-path="url(#m)">'
    b += '<rect width="390" height="560" fill="#e9ede5"/>'
    b += '<path d="M-10 80 C60 70 90 120 70 170 C55 210 95 250 80 300 C70 340 20 360 -10 380 Z" fill="#cfe0e6"/>'
    b += '<path d="M260 -10 C250 40 300 70 330 60 C360 50 380 80 400 70 L400 -10 Z" fill="#cfe0e6"/>'
    b += '<path d="M300 420 C330 400 360 430 400 410 L400 560 L250 560 C260 500 280 440 300 420 Z" fill="#cfe0e6"/>'
    for x0, y0, x1, y1, cx, cy in [(-20, 250, 420, 210, 200, 300), (40, -20, 120, 580, 160, 280), (180, -20, 360, 580, 230, 300),
                                   (-20, 460, 420, 380, 180, 480), (300, -20, 260, 580, 340, 260)]:
        b += f'<path d="M{x0} {y0} Q{cx} {cy} {x1} {y1}" stroke="#fff" stroke-width="5" fill="none"/>'
    for (x, y, w, h) in [(120, 90, 46, 30), (210, 330, 60, 40), (90, 420, 50, 34), (300, 160, 40, 28)]:
        b += f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#dfe6d9"/>'
    route = "M78 470 C110 430 100 380 140 350 S210 330 220 280 S200 210 250 190 S330 170 318 140"
    b += f'<path d="{route}" stroke="#fff" stroke-width="11" fill="none" stroke-linecap="round"/>'
    b += f'<path d="{route}" stroke="{g}" stroke-width="6" fill="none" stroke-linecap="round"/>'
    b += f'<circle cx="78" cy="470" r="9" fill="#fff" stroke="{g}" stroke-width="4"/>'
    b += f'<path d="M318 140 m0 -24 a12 12 0 0 1 12 12 c0 10 -12 22 -12 22 s-12 -12 -12 -22 a12 12 0 0 1 12 -12z" fill="{ink}"/><circle cx="318" cy="128" r="4.5" fill="#fff"/>'
    b += '</g>'
    b += '<rect width="390" height="48" fill="#e9ede5" opacity=".85"/>' + status_bar(ink)
    # search pill
    b += '<rect x="20" y="58" width="350" height="48" rx="24" fill="#fff" filter="drop-shadow(0 4px 10px rgba(0,0,0,.12))"/>'
    b += f'<circle cx="44" cy="82" r="6" fill="none" stroke="{g}" stroke-width="3"/>'
    b += f'<text x="60" y="87" font-size="15" font-weight="600" fill="{ink}">Ghent → Copenhagen</text>'
    # sheet
    b += '<rect x="0" y="520" width="390" height="250" rx="26" fill="#fff"/><rect x="175" y="530" width="40" height="5" rx="2.5" fill="#d4d8d2"/>'
    b += f'<text x="24" y="570" font-size="20" font-weight="700" fill="{ink}">North Sea route</text>'
    for i, (v, l) in enumerate([("1,140", "km"), ("9", "stages"), ("4,820", "m climb")]):
        x = 24 + i * 118
        b += f'<text x="{x}" y="604" font-size="18" font-weight="700" fill="{g}">{v}</text><text x="{x}" y="622" font-size="12" fill="#6b746f">{l}</text>'
    pts = [(24 + i * 342 / 40, 700 - 26 * (0.5 + 0.5 * math.sin(i / 4.2) * math.cos(i / 9.0)) - 10 * math.sin(i / 1.7) ** 2) for i in range(41)]
    d = "M24 712 " + " ".join(f"L{x:.1f} {y:.1f}" for x, y in pts) + " L366 712 Z"
    b += f'<path d="{d}" fill="{g}" opacity=".18"/><path d="M' + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + f'" stroke="{g}" stroke-width="2" fill="none"/>'
    b += f'<rect x="24" y="722" width="342" height="0" />'
    b += tabbar(["Map", "Routes", "Journeys", "Profile"], 0, ink, g, "#fff", "#e3e6e1")
    return svg(W, H, b, page)


def cycle_journey():
    g, page, ink = "#5E8B73", "#EEEEEE", "#1d2521"
    b = '<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#bcd6d0"/><stop offset="1" stop-color="#f3e7cf"/></linearGradient></defs>'
    b += '<rect width="390" height="300" fill="url(#sky)"/><circle cx="290" cy="120" r="34" fill="#f8d9a0"/>'
    b += '<path d="M0 210 C80 190 160 205 230 195 S350 185 390 200 L390 300 L0 300 Z" fill="#8fb3ad"/>'
    b += '<path d="M0 240 C90 225 170 250 260 235 S360 230 390 240 L390 300 L0 300 Z" fill="#e8d9b5"/>'
    b += f'<path d="M30 300 C120 262 230 280 390 250" stroke="{g}" stroke-width="5" fill="none" stroke-dasharray="2 10" stroke-linecap="round"/>'
    b += status_bar(ink)
    b += '<rect x="0" y="276" width="390" height="568" rx="26" fill="#EEEEEE"/>'
    b += f'<text x="24" y="320" font-size="24" font-weight="700" fill="{ink}">North Sea Loop</text>'
    b += f'<text x="24" y="344" font-size="13" fill="#6b746f">Journey · 9 stages · started in spring</text>'
    b += f'<circle cx="338" cy="322" r="24" fill="none" stroke="#dfe3dd" stroke-width="6"/>'
    b += f'<path d="M338 298 A24 24 0 0 1 359.6 332.4" fill="none" stroke="{g}" stroke-width="6" stroke-linecap="round"/>'
    b += f'<text x="338" y="327" font-size="12" font-weight="700" text-anchor="middle" fill="{ink}">3/9</text>'
    stages = [("Ghent → Bruges", "52 km", True), ("Bruges → Vlissingen", "68 km", True), ("Vlissingen → Rotterdam", "84 km", True),
              ("Rotterdam → Haarlem", "77 km", False), ("Haarlem → Den Helder", "81 km", False)]
    for i, (name, km, done) in enumerate(stages):
        y = 372 + i * 76
        b += f'<rect x="16" y="{y}" width="358" height="64" rx="16" fill="#fff"/>'
        b += f'<circle cx="46" cy="{y+32}" r="14" fill="{g if done else "#fff"}" stroke="{g}" stroke-width="2"/>'
        if done:
            b += f'<path d="M40 {y+32} l4 4 l8 -8" stroke="#fff" stroke-width="2.5" fill="none" stroke-linecap="round"/>'
        b += f'<text x="72" y="{y+28}" font-size="15" font-weight="600" fill="{ink}">{name}</text>'
        b += f'<text x="72" y="{y+47}" font-size="12" fill="#6b746f">Day {i+1} · {km}</text>'
        sp = " ".join(f"L{300 + k*6} {y+36 - 10*math.sin((k+i)*0.9)*0.8:.1f}" for k in range(11))
        b += f'<path d="M300 {y+36} {sp}" stroke="{g}" stroke-width="2" fill="none" opacity="{1 if done else .35}"/>'
    b += tabbar(["Map", "Routes", "Journeys", "Profile"], 2, ink, g, "#fff", "#e3e6e1")
    return svg(W, H, b, page)


# ---------------------------------------------------------------- learnfromai
HEX = {"green": "#9BC08F", "blue": "#9FB7D3", "deep": "#86A9CB", "grey": "#D2D5DB", "sand": "#E2E0DA"}


def hexagon(cx, cy, r, fill, stroke=None, sw=0):
    pts = " ".join(f"{cx + r*math.cos(math.radians(60*k-30)):.1f},{cy + r*math.sin(math.radians(60*k-30)):.1f}" for k in range(6))
    s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    return f'<polygon points="{pts}" fill="{fill}"{s} stroke-linejoin="round"/>'


def lfai_graph():
    paper, ink = "#F4F1EA", "#1C2430"
    b = status_bar(ink)
    b += f'<text x="24" y="86" font-size="26" font-weight="700" fill="{ink}">Universe</text>'
    b += f'<rect x="24" y="102" width="342" height="40" rx="12" fill="#fff" stroke="#e4dfd4"/><text x="44" y="127" font-size="14" fill="#8a8f98">Search topics…</text>'
    nodes = {
        "Linear algebra": (90, 210, "grey"), "Probability": (300, 200, "sand"), "Tokenization": (70, 330, "grey"),
        "Embeddings": (175, 270, "green"), "Dot product": (300, 300, "sand"), "Softmax": (110, 420, "green"),
        "Attention": (230, 400, "blue"), "Positional encoding": (330, 470, "grey"), "Multi-head": (170, 520, "deep"),
        "Transformers": (275, 580, "deep"),
    }
    edges = [("Linear algebra", "Embeddings"), ("Probability", "Softmax"), ("Tokenization", "Embeddings"), ("Linear algebra", "Dot product"),
             ("Dot product", "Attention"), ("Embeddings", "Softmax"), ("Softmax", "Attention"), ("Attention", "Multi-head"),
             ("Positional encoding", "Transformers"), ("Multi-head", "Transformers"), ("Probability", "Dot product")]
    path = ["Embeddings", "Softmax", "Attention", "Multi-head", "Transformers"]
    for a, c in edges:
        (x1, y1, _), (x2, y2, _) = nodes[a], nodes[c]
        on = a in path and c in path and abs(path.index(a) - path.index(c)) == 1
        b += f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{ink if on else "#c9c4b8"}" stroke-width="{3 if on else 1.5}" opacity="{.85 if on else 1}"/>'
    for name, (x, y, col) in nodes.items():
        on = name in path
        b += hexagon(x + 2, y + 3, 30, "#000", None) .replace('fill="#000"', 'fill="#000" opacity=".06"')
        b += hexagon(x, y, 30, HEX[col], ink if on else None, 2.5 if on else 0)
        if name in ("Attention",):
            b += f'<circle cx="{x}" cy="{y}" r="40" fill="none" stroke="{ink}" stroke-width="1.5" stroke-dasharray="3 4"/>'
        ly = y + (60 if name == "Attention" else 48)
        b += f'<text x="{x}" y="{ly}" font-size="12" font-weight="{600 if on else 500}" text-anchor="middle" fill="{ink}" fill-opacity="{1 if on else .6}" paint-order="stroke" stroke="#F4F1EA" stroke-width="4">{name}</text>'
    b += f'<rect x="16" y="650" width="358" height="104" rx="20" fill="#fff" stroke="#e4dfd4"/>'
    b += f'<text x="34" y="682" font-size="13" fill="#7A8088">Path to</text><text x="34" y="704" font-size="17" font-weight="700" fill="{ink}">Transformers</text><text x="34" y="722" font-size="12" fill="#7A8088">5 steps · 2 done</text>'
    for i in range(5):
        b += f'<circle cx="{40 + i*18}" cy="740" r="5" fill="{ink if i < 2 else "#d6d2c8"}"/>'
    b += f'<rect x="222" y="702" width="136" height="38" rx="19" fill="{ink}"/><text x="290" y="726" font-size="13" font-weight="600" text-anchor="middle" fill="{paper}">Continue</text>'
    b += tabbar(["Explore", "Path", "Review", "Me"], 0, ink, ink, paper, "#e4dfd4")
    return svg(W, H, b, paper)


def lfai_tile():
    paper, ink, muted = "#F4F1EA", "#1C2430", "#7A8088"
    b = status_bar(ink)
    b += f'<text x="24" y="80" font-size="13" fill="{muted}">Step 3 of 5 · Path to Transformers</text>'
    b += hexagon(42, 118, 18, HEX["blue"]) + f'<text x="70" y="127" font-size="28" font-weight="700" fill="{ink}">Attention</text>'
    lines = ["Each token asks a question: its query.", "It compares that query with every", "other token's key, and mixes their", "values by how well they match."]
    for i, t in enumerate(lines):
        b += f'<text x="24" y="{176 + i*24}" font-size="16" fill="{ink}">{t}</text>'
    # QKV diagram
    b += f'<rect x="16" y="282" width="358" height="200" rx="20" fill="#fff" stroke="#e4dfd4"/>'
    for r, (lbl, col) in enumerate([("Q", HEX["green"]), ("K", HEX["blue"]), ("V", HEX["deep"])]):
        y = 312 + r * 44
        b += f'<text x="36" y="{y+20}" font-size="15" font-weight="700" fill="{ink}">{lbl}</text>'
        for k in range(6):
            b += f'<rect x="{62 + k*30}" y="{y}" width="24" height="28" rx="6" fill="{col}" opacity="{0.45 + 0.09*((k*7+r*3) % 6)}"/>'
    w = [0.08, 0.14, 0.46, 0.18, 0.09, 0.05]
    b += f'<text x="262" y="318" font-size="12" fill="{muted}">softmax(q·k)</text>'
    for k, v in enumerate(w):
        b += f'<rect x="262" y="{330 + k*22}" width="{v*190:.1f}" height="14" rx="4" fill="{ink}" opacity="{.25 + v}"/>'
    b += f'<text x="36" y="466" font-size="12" fill="{muted}">Worked example: “The bank of the river”</text>'
    # check
    b += f'<text x="24" y="526" font-size="13" font-weight="700" fill="{muted}" letter-spacing="1">CHECK</text>'
    b += f'<text x="24" y="554" font-size="17" font-weight="600" fill="{ink}">What does softmax over q·k produce?</text>'
    for i, (opt, sel) in enumerate([("Attention weights", True), ("New token embeddings", False), ("Positional encodings", False)]):
        y = 574 + i * 56
        b += f'<rect x="16" y="{y}" width="358" height="46" rx="14" fill="{"#e6efe2" if sel else "#fff"}" stroke="{"#7fa972" if sel else "#e4dfd4"}" stroke-width="{2 if sel else 1}"/>'
        b += f'<text x="36" y="{y+29}" font-size="15" fill="{ink}" font-weight="{600 if sel else 400}">{opt}</text>'
        if sel:
            b += f'<circle cx="348" cy="{y+23}" r="10" fill="#7fa972"/><path d="M343 {y+23} l3.5 3.5 l7 -7" stroke="#fff" stroke-width="2.2" fill="none" stroke-linecap="round"/>'
    b += f'<rect x="16" y="752" width="358" height="48" rx="24" fill="{ink}"/><text x="195" y="782" font-size="15" font-weight="600" text-anchor="middle" fill="{paper}">Next: Multi-head</text>'
    return svg(W, H, b, paper)


# ---------------------------------------------------------------- Accounting (web)
def browser(body, title, active_tab):
    BW, BH = 1280, 800
    bg, card, fg, muted, line, acc = "#f6f6f3", "#ffffff", "#1c1c1a", "#6e6d68", "#e6e5e0", "#2f6f5e"
    b = f'<rect width="{BW}" height="44" fill="#e9e8e3"/>'
    for i, c in enumerate(["#e0605a", "#e3b341", "#5cb85c"]):
        b += f'<circle cx="{22 + i*20}" cy="22" r="6" fill="{c}" opacity=".85"/>'
    b += f'<rect x="300" y="10" width="680" height="24" rx="8" fill="#fff"/><text x="640" y="27" font-size="13" text-anchor="middle" fill="{muted}">localhost · Accounting</text>'
    b += f'<rect x="0" y="44" width="{BW}" height="70" fill="{card}"/><line x1="0" y1="114" x2="{BW}" y2="114" stroke="{line}"/>'
    b += f'<rect x="40" y="64" width="30" height="30" rx="8" fill="{acc}"/><rect x="47" y="82" width="4" height="7" rx="1" fill="#fff"/><rect x="54" y="76" width="4" height="13" rx="1" fill="#fff"/><rect x="61" y="71" width="4" height="18" rx="1" fill="#fff"/>'
    b += f'<text x="84" y="86" font-size="19" font-weight="700" fill="{fg}">Accounting</text>'
    tabs = ["Income &amp; expenses", "Bank", "Invoices", "Checks"]
    x = 300
    for i, t in enumerate(tabs):
        w = 34 + len(t.replace("&amp;", "&")) * 8.2
        if i == active_tab:
            b += f'<rect x="{x}" y="64" width="{w}" height="32" rx="16" fill="#dcebe5"/>'
        b += f'<text x="{x + w/2}" y="85" font-size="14" text-anchor="middle" font-weight="{600 if i == active_tab else 500}" fill="{acc if i == active_tab else muted}">{t}</text>'
        if t == "Checks":
            b += f'<circle cx="{x + w - 4}" cy="66" r="9" fill="#9a6a00"/><text x="{x + w - 4}" y="70" font-size="11" text-anchor="middle" fill="#fff" font-weight="700">4</text>'
        x += w + 10
    b += f'<rect x="1120" y="64" width="120" height="32" rx="8" fill="{card}" stroke="{line}"/><text x="1150" y="85" font-size="14" fill="{fg}">2026</text><path d="M1212 77 l5 5 l5 -5" stroke="{muted}" stroke-width="1.6" fill="none"/>'
    b += f'<text x="40" y="164" font-size="26" font-weight="700" fill="{fg}">{title}</text>'
    return svg(BW, BH, b + body, bg)


def acc_overview():
    card, fg, muted, line, acc, barc = "#ffffff", "#1c1c1a", "#6e6d68", "#e6e5e0", "#2f6f5e", "#3f8a76"
    b = ""
    for i, (lbl, col) in enumerate([("Income", acc), ("Expenses", "#8b8a84"), ("Result", acc)]):
        x = 40 + i * 300
        b += f'<rect x="{x}" y="190" width="280" height="104" rx="14" fill="{card}" stroke="{line}"/>'
        b += f'<text x="{x+22}" y="222" font-size="14" fill="{muted}">{lbl}</text>' + bar(x + 22, 240, 150, 26, col, .22, 6) + bar(x + 22, 276, 80, 8, "#000", .08)
    b += f'<rect x="960" y="190" width="280" height="104" rx="14" fill="#dcebe5"/><text x="982" y="222" font-size="14" fill="{acc}" font-weight="600">Upload receipt</text>' + bar(982, 244, 200, 8, acc, .25) + bar(982, 262, 150, 8, acc, .18)
    # chart
    b += f'<rect x="40" y="316" width="760" height="444" rx="14" fill="{card}" stroke="{line}"/>'
    b += f'<text x="64" y="352" font-size="16" font-weight="600" fill="{fg}">Per month</text>'
    for k in range(5):
        y = 400 + k * 78
        b += f'<line x1="64" y1="{y}" x2="776" y2="{y}" stroke="{line}"/>'
    for m in range(12):
        x = 84 + m * 58
        hi = 120 + 140 * (0.5 + 0.5 * math.sin(m * 0.8 + 1)) * (0.7 + 0.3 * math.cos(m * 1.7))
        he = 90 + 90 * (0.5 + 0.5 * math.cos(m * 0.6))
        b += f'<rect x="{x}" y="{712 - hi:.0f}" width="20" height="{hi:.0f}" rx="4" fill="{barc}"/>'
        b += f'<rect x="{x+22}" y="{712 - he:.0f}" width="20" height="{he:.0f}" rx="4" fill="#c9c8c2"/>'
        b += f'<text x="{x+21}" y="738" font-size="12" text-anchor="middle" fill="{muted}">{"JFMAMJJASOND"[m]}</text>'
    # categories
    b += f'<rect x="820" y="316" width="420" height="444" rx="14" fill="{card}" stroke="{line}"/>'
    b += f'<text x="844" y="352" font-size="16" font-weight="600" fill="{fg}">Expenses by category</text>'
    cats = ["Director pay", "Company car", "Taxes", "Rent", "Software", "Insurance", "Travel"]
    for i, c in enumerate(cats):
        y = 384 + i * 52
        b += f'<path d="M846 {y+2} l5 5 l-5 5" stroke="{muted}" stroke-width="1.6" fill="none"/><text x="862" y="{y+12}" font-size="14" fill="{fg}">{c}</text>'
        b += bar(1030, y + 2, 180 * (0.9 - i * 0.11), 12, barc, .55, 6)
        b += f'<line x1="844" y1="{y+30}" x2="1216" y2="{y+30}" stroke="{line}"/>'
    return browser(b, "Income &amp; expenses", 0)


def acc_checks():
    card, fg, muted, line = "#ffffff", "#1c1c1a", "#6e6d68", "#e6e5e0"
    kinds = {"warn": ("#9a6a00", "#f6ecd2", "Needs action"), "neg": ("#b3402e", "#f6e1dc", "Looks wrong"), "ok": ("#2f6f5e", "#dcebe5", "OK")}
    items = [("Standing order missing a month", "warn"), ("Bank lines not linked to an invoice", "warn"),
             ("Possible duplicate purchase invoice", "neg"), ("Supplier invoice open for more than 60 days", "warn"),
             ("Credit note not offset", "ok"), ("Withholding tax balance", "ok")]
    b = f'<text x="40" y="196" font-size="15" fill="{muted}">Things that look wrong or need action this year.</text>'
    for i, (t, k) in enumerate(items):
        y = 222 + i * 92
        col, soft, lab = kinds[k]
        b += f'<rect x="40" y="{y}" width="1200" height="78" rx="14" fill="{card}" stroke="{line}"/>'
        b += f'<rect x="40" y="{y}" width="6" height="78" rx="3" fill="{col}"/>'
        b += f'<text x="72" y="{y+32}" font-size="17" font-weight="600" fill="{fg}">{t}</text>'
        b += bar(72, y + 48, 420 - i * 30, 9, "#000", .08) + bar(520 - i * 30, y + 48, 120, 9, "#000", .06)
        b += f'<rect x="1080" y="{y+24}" width="136" height="30" rx="15" fill="{soft}"/><text x="1148" y="{y+44}" font-size="13" font-weight="600" text-anchor="middle" fill="{col}">{lab}</text>'
    return browser(b, "Checks", 3)


def main():
    files = {
        "cycletravels/01-route.svg": cycle_route(), "cycletravels/02-journey.svg": cycle_journey(),
        "learnfromai/01-universe.svg": lfai_graph(), "learnfromai/02-lesson.svg": lfai_tile(),
        "accounting/01-overview.svg": acc_overview(), "accounting/02-checks.svg": acc_checks(),
    }
    for name, content in files.items():
        p = OUT / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        print("wrote", p.relative_to(OUT.parent.parent))


if __name__ == "__main__":
    main()
