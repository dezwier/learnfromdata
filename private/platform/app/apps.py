"""Which Railway project makes up each app: one project per app, named after it. The list is
the repo's apps.json (copied next to this file as studio-apps.json by scripts/sync_apps.py).

learnfromdata.ai's project holds the website and the private services; its AI use is the
private accounting app's, over Railway's private network.
"""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class App:
    slug: str
    name: str
    project_id: str
    color: str  # chart line/bar colour, readable on the site's light and dark backgrounds
    api: str | None = None  # public API base; serves /api/v1/internal/llm-usage (shared lfd-llm)
    gcp_projects: tuple[str, ...] = ()  # Google Cloud projects whose cost is this app's (app/gcp.py)
    gated: bool = False  # a private service: the request also carries X-Private-Gate
    r2_bucket: str | None = None  # Cloudflare R2 media bucket (shared/media/SPEC.md), app/cloudflare.py
    github: str | None = None  # owner/repo (app/status.py)
    flutter_dir: str | None = None  # the mobile app's folder in the repo (None: no mobile app)
    backend_dir: str | None = None  # the API's folder in the repo
    base_api: str | None = None  # public API base, whether or not it records AI use (app/status.py)


def _load() -> list[App]:
    """The apps from studio-apps.json, a copy of the repo's apps.json (scripts/sync_apps.py)."""
    raw = json.loads((Path(__file__).with_name("studio-apps.json")).read_text())["apps"]
    return [App(a["slug"], a["name"], a["railway_project"], a["color"], a["api"] if a["llm_usage"] else None,
                tuple(a["gcp_projects"]), a["gated"], a["r2_bucket"], a["github"], a["flutter_dir"],
                a["backend_dir"], a["api"]) for a in raw]


APPS = _load()
BY_SLUG = {a.slug: a for a in APPS}
LEARNFROMDATA_PROJECT = BY_SLUG["learnfromdata"].project_id
TALIVO_PROJECT = BY_SLUG["talivo"].project_id
PROJECTS = sorted({a.project_id for a in APPS})


def app_for(project_id: str, service_name: str) -> App | None:
    """The app a service belongs to (None: a project that is not one of the apps)."""
    for app in APPS:
        if app.project_id == project_id:
            return app
    return None
