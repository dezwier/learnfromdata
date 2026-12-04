"""Which Railway project (and, in the shared project, which services) make up each app.

reliable-spontaneity holds both learnfromdata.ai (the website and the private services) and
Talivo; every other project is one app. A service added later lands in its project's app, or,
in the shared project, in Talivo unless it is the website or a private-* service.
"""
from dataclasses import dataclass

SHARED_PROJECT = "5c0c57fd-3d88-4614-976e-9081d3026e4a"  # reliable-spontaneity


@dataclass(frozen=True)
class App:
    slug: str
    name: str
    project_id: str
    color: str  # chart line/bar colour, readable on the site's light and dark backgrounds


APPS = [
    App("learnfromdata", "learnfromdata.ai", SHARED_PROJECT, "#c9962f"),
    App("talivo", "Talivo", SHARED_PROJECT, "#d0574b"),
    App("mesozoica", "Mesozoica", "5d3b1c93-dc81-496e-96cb-dac829f0c673", "#5f9e6e"),
    App("encyclopia", "Encyclopia", "1e9dd5da-db31-413a-a5d6-6924ce1d04f7", "#6f95c4"),
    App("cycletravels", "Cycle Travels", "e6aae756-95ae-41c3-a72c-5f282b1c41b9", "#a77bc2"),
]
BY_SLUG = {a.slug: a for a in APPS}
PROJECTS = sorted({a.project_id for a in APPS})


def is_learnfromdata_service(name: str) -> bool:
    return name == "learnfromdata-web" or name.startswith("private-")


def app_for(project_id: str, service_name: str) -> App | None:
    """The app a service belongs to (None: a project that is not one of the apps)."""
    if project_id == SHARED_PROJECT:
        return BY_SLUG["learnfromdata" if is_learnfromdata_service(service_name) else "talivo"]
    for app in APPS:
        if app.project_id == project_id:
            return app
    return None
