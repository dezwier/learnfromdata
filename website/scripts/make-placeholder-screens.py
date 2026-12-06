#!/usr/bin/env python3
"""Draw placeholder app screens (SVG) for apps that have no real screenshots yet.

Writes into public/work/<app>/. Screens use each app's own palette and real feature
names; text that would be user data is drawn as neutral skeleton bars.
Run: python3 scripts/make-placeholder-screens.py   (from website/)
Replace the files with real screenshots when they exist (see make-store-shots.py and
update src/lib/apps.ts). Only the accounting app still uses placeholders.
"""
from pathlib import Path
import math

OUT = Path(__file__).resolve().parent.parent / "public" / "work"
W, H = 390, 844
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif"


def svg(w, h, body, bg):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}"><rect width="{w}" height="{h}" fill="{bg}"/>{body}</svg>\n')


def bar(x, y, w, h=8, fill="#000", op=0.12, r=4):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" opacity="{op}"/>'


# ---------------------------------------------------------------- Encyclopia (formerly learnfromai)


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
        "accounting/01-overview.svg": acc_overview(), "accounting/02-checks.svg": acc_checks(),
    }
    for name, content in files.items():
        p = OUT / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        print("wrote", p.relative_to(OUT.parent.parent))


if __name__ == "__main__":
    main()
