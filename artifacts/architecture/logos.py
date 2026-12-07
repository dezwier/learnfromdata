#!/usr/bin/env python3
"""Fill in the brand logos (the LOGOS block) in index.html from Simple Icons (CC0).

    npm pack simple-icons && tar xzf simple-icons-*.tgz
    python3 logos.py package

Takes every vendor slug used in index.html (["Name", "slug", ...]); a slug Simple Icons
doesn't have is reported, and the page shows the vendor's initials instead.
"""
import json
import re
import sys
from pathlib import Path

pkg = Path(sys.argv[1])
page = Path(__file__).with_name("index.html")
html = page.read_text()
slugs = sorted(set(re.findall(r'\["[^"]+",\s*"([a-z0-9]+)"', html)))
# Flow steps look the same (["from", "to", ...]): leave out the block ids.
slugs = [s for s in slugs if s not in set(re.findall(r'id:"([a-z0-9]+)"', html))]
hexes = {i["slug"]: i["hex"] for i in json.loads((pkg / "data/simple-icons.json").read_text()) if "slug" in i}
logos, missing = {}, []
for slug in slugs:
    svg = pkg / "icons" / f"{slug}.svg"
    if not svg.exists():
        missing.append(slug)
        continue
    logos[slug] = [hexes.get(slug, "000000"), re.search(r' d="([^"]+)"', svg.read_text()).group(1)]
block = "const LOGOS = " + json.dumps(logos, separators=(",", ":")) + ";"
html, n = re.subn(r"(// LOGOS:start[^\n]*\n).*?(\n// LOGOS:end)", lambda m: m.group(1) + block + m.group(2), html, flags=re.S)
assert n == 1, "LOGOS markers not found"
page.write_text(html)
print(f"{len(logos)} logos" + (f"; not in Simple Icons: {', '.join(missing)}" if missing else ""))
