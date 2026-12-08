#!/usr/bin/env python3
"""The studio's apps live in one file, apps.json at the repo root. Some services build from their
own folder only (Railway root directories, the website's Docker stages), so they read a copy,
studio-apps.json, next to their code. This script writes those copies.

    python3 scripts/sync_apps.py           write every copy
    python3 scripts/sync_apps.py --check   fail when a copy differs, or when an app with an admin
                                           has no route in website/nginx.conf or no gateway key in
                                           website/start.sh (CI: .github/workflows/apps-list.yml)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "apps.json"
COPIES = [
    "website/src/lib/studio-apps.json",
    "private/admin/src/studio-apps.json",
    "private/platform/app/studio-apps.json",
    "private/code/app/studio-apps.json",
]
REQUIRED = {"slug", "name", "kind", "color", "github", "railway_project", "api", "llm_usage", "gated",
            "gcp_projects", "r2_bucket", "admin", "backend_dir", "flutter_dir"}


def load() -> dict:
    data = json.loads(SOURCE.read_text())
    slugs = [a["slug"] for a in data["apps"]]
    problems = [f"duplicate slug {s}" for s in set(slugs) if slugs.count(s) > 1]
    for app in data["apps"]:
        missing = REQUIRED - app.keys()
        extra = app.keys() - REQUIRED
        if missing or extra:
            problems.append(f"{app.get('slug')}: missing {sorted(missing)}, unknown {sorted(extra)}")
        if app.get("kind") not in ("studio", "app"):
            problems.append(f"{app.get('slug')}: kind is studio or app")
    if problems:
        sys.exit("apps.json: " + "; ".join(problems))
    return data


def rendered(data: dict) -> str:
    copy = {"_about": "A copy of apps.json at the repo root, written by scripts/sync_apps.py. Edit that one.",
            "apps": data["apps"]}
    return json.dumps(copy, indent=2, ensure_ascii=False) + "\n"


def gateway_problems(data: dict) -> list[str]:
    nginx = (ROOT / "website/nginx.conf").read_text()
    start = (ROOT / "website/start.sh").read_text()
    out = []
    for app in data["apps"]:
        if not app["admin"]:
            continue
        slug = app["slug"]
        if not re.search(rf"location ~ \^/admin/{slug}/", nginx):
            out.append(f"website/nginx.conf has no /admin/{slug}/ route (shared/admin/SPEC.md, Adding an app)")
        if f"{slug.upper()}_ADMIN_GATEWAY_KEY" not in start:
            out.append(f"website/start.sh has no {slug.upper()}_ADMIN_GATEWAY_KEY")
    return out


def main() -> None:
    check = "--check" in sys.argv[1:]
    data = load()
    text = rendered(data)
    stale = []
    for rel in COPIES:
        path = ROOT / rel
        if path.exists() and path.read_text() == text:
            continue
        if check:
            stale.append(rel)
        else:
            path.write_text(text)
            print(f"sync_apps: wrote {rel}")
    if check:
        problems = [f"{rel} differs from apps.json: run python3 scripts/sync_apps.py" for rel in stale]
        problems += gateway_problems(data)
        if problems:
            sys.exit("\n".join(problems))
        print(f"sync_apps: {len(data['apps'])} apps, {len(COPIES)} copies in step")


if __name__ == "__main__":
    main()
