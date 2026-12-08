"""Which Railway project makes up each app: one project per app, named after it.

learnfromdata.ai's project holds the website, the private services and admin-web (Talivo's
admin, built from the Talivo repo but served only behind the site's login).
"""
from dataclasses import dataclass

LEARNFROMDATA_PROJECT = "45caa4b3-ef57-49a1-9ffa-fbcde5f6cb9d"
TALIVO_PROJECT = "5c0c57fd-3d88-4614-976e-9081d3026e4a"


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


# learnfromdata.ai's own AI use: the private accounting app, over Railway's private network.
ACCOUNTING_API = "http://private-accounting.railway.internal:8080"


APPS = [
    App("learnfromdata", "learnfromdata.ai", LEARNFROMDATA_PROJECT, "#c9962f", ACCOUNTING_API,
        gcp_projects=("learnfromdata",), gated=True),
    App("talivo", "Talivo", TALIVO_PROJECT, "#d0574b", "https://archipelago-production.up.railway.app",
        ("talivo-367f8",), r2_bucket="talivo-media"),
    App("mesozoica", "Mesozoica", "5d3b1c93-dc81-496e-96cb-dac829f0c673", "#5f9e6e",
        "https://mesozoica-production.up.railway.app", ("mesozoica-f7ea0",), r2_bucket="mesozoica-media"),
    App("encyclopia", "Encyclopia", "1e9dd5da-db31-413a-a5d6-6924ce1d04f7", "#6f95c4",
        "https://api-production-b1075.up.railway.app", ("learnfromai",), r2_bucket="encyclopia-media"),
    App("cycletravels", "Cycle Travels", "e6aae756-95ae-41c3-a72c-5f282b1c41b9", "#a77bc2",
        gcp_projects=("cycletravels-lfd",), r2_bucket="cycletravels-media"),
]
BY_SLUG = {a.slug: a for a in APPS}
PROJECTS = sorted({a.project_id for a in APPS})


def app_for(project_id: str, service_name: str) -> App | None:
    """The app a service belongs to (None: a project that is not one of the apps)."""
    for app in APPS:
        if app.project_id == project_id:
            return app
    return None
