"""What a transaction is for: a category, from rules on who the money went to (or came from) and
the message with it. Your own choices come first: a category set for a counterparty on the page is
kept as a rule (`store.rules`) and wins over the built-in ones below.

Money moved between your own accounts is neither income nor spending: `TRANSFER`, left out of the
totals.
"""

from __future__ import annotations

import re
import unicodedata

TRANSFER = "Own transfers"
OTHER_IN = "Other income"
OTHER_OUT = "Other spending"

# Spending: (category, words). A word matches at a word start in the counterparty's name or the
# message, case and accents ignored. The first category with a match wins, so the narrow ones
# come first.
OUT_RULES: list[tuple[str, list[str]]] = [
    ("Cash", ["geldopname", "retrait", "cash withdrawal", "atm ", "bancontact cash"]),
    ("Bank fees", ["beheerskosten", "aanrekening kosten", "frais de gestion", "bankkosten", "kbc-plus", "kbc plus",
                   "rekeningkosten", "kosten kaart", "kredietkaart bijdrage"]),
    ("Taxes", ["fod financien", "spf finances", "belastingdienst", "vlabel", "belasting", "impot", "fiscaal",
               "onroerende voorheffing", "verkeersbelasting", "gemeentebelasting"]),
    ("Subscriptions", ["netflix", "spotify", "disney", "apple.com", "itunes", "icloud", "google one",
                       "youtube", "microsoft", "adobe", "audible", "openai", "chatgpt", "anthropic", "claude.ai",
                       "dropbox", "github", "patreon", "streamz", "hbo", "videoland", "deezer"]),
    ("Groceries", ["colruyt", "delhaize", "aldi", "lidl", "carrefour", "albert heijn", "okay ", "spar ",
                   "bio-planet", "bioplanet", "jumbo", "intermarche", "match ", "cora ", "proxy delhaize",
                   "ad delhaize", "louis delhaize", "e5 ", "comarkt", "renmans", "slagerij", "bakkerij",
                   "boulangerie", "boucherie", "crf ", "markt"]),
    ("Eating out", ["restaurant", "resto", "brasserie", "bistro", "cafe", "café", "bar ", "pizza", "sushi",
                    "mcdonald", "burger king", "quick ", "deliveroo", "uber eats", "ubereats", "takeaway",
                    "just eat", "starbucks", "panos", "exki", "le pain quotidien", "frituur", "friterie",
                    "kfc", "domino"]),
    ("Transport", ["nmbs", "sncb", "de lijn", "stib", "mivb", " tec ", "uber", "bolt ", "q8", "texaco", "esso",
                   "shell", "lukoil", "dats 24", "dats24", "gabriels", "octa+", "maes ", "totalenergies station",
                   "parking", "interparking", "indigo", "be-mobile", "4411", "poppy", "cambio", "blue-bike",
                   "ryanair", "brussels airlines", "klm", "lufthansa", "transavia", "eurostar", "thalys",
                   "flixbus", "tesla supercharger", "allego", "ionity", "shell recharge", "viapass", "telepeage",
                   "garage", "autokeuring", "carglass", "d'ieteren", "vab", "touring"]),
    ("Utilities", ["engie", "electrabel", "luminus", "eneco", "mega ", "bolt energie", "octa+ energie",
                   "totalenergies power", "fluvius", "water-link", "watergroep", "farys", "pidpa", "aquafin",
                   "vivaqua", "swde", "proximus", "telenet", "orange belgium", "base ", "mobile vikings",
                   "scarlet", "voo", "edpnet", "hey!", "digi "]),
    ("Housing", ["huur", "loyer", "rent ", "hypotheek", "hypothecaire", "woonkrediet", "credit logement",
                 "syndic", "immo", "notaris", "notaire"]),
    ("Insurance", ["verzekering", "assurance", "insurance", "ag insurance", "ethias", "axa", "p&v", "baloise",
                   "allianz", "dkv", "vivium", "argenta assur", "federale verzekering", "kbc verzekeringen"]),
    ("Health", ["apotheek", "pharmacie", "pharmacy", "ziekenhuis", "hopital", "hôpital", "uz ", "az ",
                "dokter", "huisarts", "tandarts", "dentist", "kinesitherapie", "kine ", "opticien", "optiek",
                "mutualiteit", "mutualite", "ziekenfonds", "cm ", "solidaris", "helan", "partena", "lmn",
                "hospitalisatie"]),
    ("Shopping", ["amazon", "bol.com", "zalando", "coolblue", "ikea", "hema", "action", "zara", "h&m",
                  "decathlon", "mediamarkt", "media markt", "fnac ", "vanden borre", "kruidvat", "di ",
                  "primark", "c&a", "jbc", "ici paris", "planet parfum", "brico", "gamma", "hubo", "aveve",
                  "torfs", "schoenen", "veritas", "standaard boekhandel", "club ", "aliexpress", "temu",
                  "shein", "apple store", "krefel", "x2o", "kwantum", "casa ", "maisons du monde", "etsy",
                  "vinted", "2dehands", "paypal"]),
    ("Leisure", ["kinepolis", "cinema", "bioscoop", "ticketmaster", "proximus go for music", "fnac spectacles",
                 "sportoase", "basic-fit", "basic fit", "jims", "fitness", "zwembad", "piscine", "museum",
                 "musee", "booking.com", "airbnb", "hotel", "camping", "steam", "playstation", "nintendo",
                 "xbox", "bol.com cadeau"]),
    ("Children", ["kinderopvang", "creche", "crèche", "school", "ecole", "école", "speelplein", "jeugdbeweging",
                  "chiro", "scouts", "kdv", "onthaalouder", "kinderdagverblijf"]),
    ("Gifts & donations", ["gift", "donatie", "don ", "11.11.11", "artsen zonder grenzen", "unicef",
                           "rode kruis", "croix-rouge", "kom op tegen kanker", "natuurpunt", "greenpeace",
                           "amnesty", "wwf"]),
]

IN_RULES: list[tuple[str, list[str]]] = [
    ("Salary", ["loon", "salaris", "salaire", "wedde", "payroll", "bezoldiging", "remuneration", "rémunération",
                "vakantiegeld", "pecule", "pécule", "eindejaarspremie", "13de maand"]),
    ("Child benefit", ["groeipakket", "kidslife", "fons ", "infino", "myfamily", "parentia", "kinderbijslag",
                       "allocations familiales"]),
    ("Refunds", ["terugbetaling", "remboursement", "refund", "teruggave", "restitution", "mutualiteit",
                 "ziekenfonds", "solidaris", "helan", "partena", "cm "]),
    ("Taxes", ["fod financien", "spf finances", "belastingdienst", "belasting", "impot"]),
    ("Interest", ["interest", "intrest", "rente ", "getrouwheidspremie", "basisrente", "prime de fidelite"]),
    ("Investments", ["dividend", "coupon", "bolero", "degiro", "saxo", "keytrade", "meesman", "aandelen"]),
]


def fold(text: str) -> str:
    """Lower case, accents dropped, runs of spaces as one, with a space at both ends."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " " + re.sub(r"\s+", " ", text).strip() + " "


_COMPILED: dict[int, list[tuple[str, re.Pattern]]] = {}


def _compiled(rules: list[tuple[str, list[str]]]) -> list[tuple[str, re.Pattern]]:
    key = id(rules)
    if key not in _COMPILED:
        out = []
        for category, words in rules:
            # A word starts after a non-letter. It ends anywhere ("colruyt" in "colruytgent"), except
            # short ones and those written with a space after ("spar ", "voo "): those end there too.
            parts = [r"(?<![a-z0-9])" + re.escape(fold(w).strip())
                     + (r"(?![a-z0-9])" if w.endswith(" ") or len(w.strip()) < 5 else "")
                     for w in words]
            out.append((category, re.compile("|".join(parts))))
        _COMPILED[key] = out
    return _COMPILED[key]


def counterparty_key(name: str, iban: str = "") -> str:
    """How a counterparty is recognised for your own rules: its name, else its account number."""
    name = fold(name).strip()
    return name or (iban or "").replace(" ", "").upper()


def categorize(amount: float, counterparty: str, text: str, counterparty_iban: str = "",
               own_ibans: frozenset[str] | set[str] = frozenset(), mine: dict[str, str] | None = None) -> str:
    """The category of one transaction. `mine`: your own rules, counterparty key -> category."""
    iban = (counterparty_iban or "").replace(" ", "").upper()
    if iban and iban in own_ibans:
        return TRANSFER
    if mine:
        key = counterparty_key(counterparty, iban)
        if key in mine:
            return mine[key]
    haystack = fold(f"{counterparty} {text}")
    for category, pattern in _compiled(IN_RULES if amount > 0 else OUT_RULES):
        if pattern.search(haystack):
            return category
    return OTHER_IN if amount > 0 else OTHER_OUT


def all_categories() -> dict[str, list[str]]:
    """Every built-in category, for the picker on the page."""
    return {
        "income": [c for c, _ in IN_RULES] + [OTHER_IN],
        "spending": [c for c, _ in OUT_RULES] + [OTHER_OUT],
        "both": [TRANSFER],
    }
