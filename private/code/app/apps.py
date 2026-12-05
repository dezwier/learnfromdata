"""The studio's apps and their GitHub repos, in the order the site lists them.
Names and colours match private/platform/app/apps.py (Usage), so both read the same."""
from dataclasses import dataclass


@dataclass(frozen=True)
class App:
    slug: str
    name: str
    color: str
    github: str  # owner/repo


APPS = [
    App("learnfromdata", "learnfromdata.ai", "#c9962f", "dezwier/learnfromdata"),
    App("talivo", "Talivo", "#d0574b", "dezwier/talivo"),
    App("mesozoica", "Mesozoica", "#5f9e6e", "dezwier/mesozoica"),
    App("encyclopia", "Encyclopia", "#6f95c4", "dezwier/encyclopia"),
    App("cycletravels", "Cycle Travels", "#a77bc2", "dezwier/cycletravels"),
]
