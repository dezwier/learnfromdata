"""The studio's apps and their GitHub repos, in the order the site lists them: the repo's
apps.json (copied next to this file as studio-apps.json by scripts/sync_apps.py), the same list
App Monitoring reads."""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class App:
    slug: str
    name: str
    color: str
    github: str  # owner/repo


APPS = [App(a["slug"], a["name"], a["color"], a["github"])
        for a in json.loads(Path(__file__).with_name("studio-apps.json").read_text())["apps"]]
