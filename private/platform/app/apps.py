"""Which Railway project makes up each app: one project per app.

learnfromdata.ai (the website, the private services and admin-web) moved out of Talivo's project
(reliable-spontaneity) into its own. Until the old copies there are deleted, the website and
private-* services left in Talivo's project still count as learnfromdata.ai.
"""
from dataclasses import dataclass

LEARNFROMDATA_PROJECT = "45caa4b3-ef57-49a1-9ffa-fbcde5f6cb9d"  # learnfromdata
TALIVO_PROJECT = "5c0c57fd-3d88-4614-976e-9081d3026e4a"  # reliable-spontaneity


@dataclass(frozen=True)
class App:
    slug: str
    name: str
    project_id: str
    color: str  # chart line/bar colour, readable on the site's light and dark backgrounds


APPS = [
    App("learnfromdata", "learnfromdata.ai", LEARNFROMDATA_PROJECT, "#c9962f"),
    App("talivo", "Talivo", TALIVO_PROJECT, "#d0574b"),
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
    if project_id == TALIVO_PROJECT and is_learnfromdata_service(service_name):  # old copies, until deleted
        return BY_SLUG["learnfromdata"]
    for app in APPS:
        if app.project_id == project_id:
            return app
    return None
