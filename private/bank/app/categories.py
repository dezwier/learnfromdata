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
# Stocks: money to your broker is spending, money back from it is income, both under Stocks
# (first in both lists, so a broker's name wins over any other word in the message).
BROKERS = ["bolero", "degiro", "saxo bank", "keytrade", "meesman", "trade republic", "lynx ", "rebel ",
           "medirect", "easyvest"]
# What your company pays you, from its account to yours: income on your side, a cost on its side,
# though both accounts are yours (see `categorize`). Other moves between them (expenses paid back)
# stay transfers.
PAID_TO_YOU = [("Salary", re.compile(r"(?<![a-z])(loon|salaris|salaire|wedde|bezoldiging|remuneration)(?![a-z])")),
               ("Rent", re.compile(r"(?<![a-z])(huur|loyer)(?![a-z])")),
               ("Dividends", re.compile(r"(?<![a-z])(dividend|dividende|vvpr)"))]
# Categories without words of their own, to choose on the page.
OTHER_OWN = "Other own accounts"
# Money between you and your company's account that isn't pay: its current account with you.
CURRENT_ACCOUNT = "Rekening courant"
# Big one-offs, left out of income and spending when the page shows day-to-day life.
BIG_EVENTS = ("Dividends", "Stocks", CURRENT_ACCOUNT)
# What you plan (the Planned mode): the big, regular amounts.
PLAN = {"in": ["Salary", "Rent", "Dividends"],
        "out": ["Mortgage", "Bunq", "Credit card", "Syndicus", "Recurring", "Life"]}
# Lines that stand for several categories (spending): in the plan and on the page.
RECURRING = "Recurring"
PLAN_GROUPS = {RECURRING: ["Utilities", "Subscriptions", "Insurance"]}
# Life: every other expense, the ones that don't come back each month (not a category of its own:
# in the plan it stands for the rest of your spending, without the big one-offs).
LIFE = "Life"
EXTRA_IN = ["Business income", "Bunq", CURRENT_ACCOUNT, OTHER_OWN]
EXTRA_OUT = ["Bunq", "Salary", "Dividends", CURRENT_ACCOUNT, OTHER_OWN]
# Money to and from a bunq account (yours, or one you share): its own category, before any other
# rule, your own name included.
BUNQ = re.compile(r"(?<![a-z])bunq(?![a-z])")
# A loan repayment goes to your own name but is a cost (see `categorize`).
LOAN = re.compile(r"krediet|lening|hypothe|credit|pret ")

OUT_RULES: list[tuple[str, list[str]]] = [
    ("Stocks", BROKERS + ["aandelen", "beleggingsrekening", "effectenrekening"]),
    ("Cash", ["geldopname", "geldopneming", "retrait", "cash withdrawal", "atm ", "bancontact cash"]),
    ("Bank fees", ["beheerskosten", "aanrekening kosten", "frais de gestion", "bankkosten", "kbc-plus", "kbc plus",
                   "rekeningkosten", "kosten kaart", "kredietkaart bijdrage"]),
    ("Credit card", ["kredietkaart afrekening", "afrekening kredietkaart", "decompte carte de credit",
                     "mastercard silver afrekening", "mastercard gold afrekening", "mastercard afrekening",
                     "visa afrekening", "visa classic afrekening"]),
    ("Taxes", ["fod financien", "spf finances", "belastingdienst", "vlabel", "belasting", "impot", "fiscaal",
               "onroerende voorheffing", "verkeersbelasting", "gemeentebelasting", "compte citoyen", "myminfin",
               "bedrijfsvoorheffing", "btw-", "btw ", "tva ", "xerius", "liantis", "acerta", "ucm ", "securex",
               "sociale bijdrage", "rsvz", "inasti", "perception et recouvrement", "inningscentrum",
               "roerende voorheffing"]),
    ("Subscriptions", ["netflix", "spotify", "disney", "apple.com", "itunes", "icloud", "google one",
                       "youtube", "microsoft", "adobe", "audible", "openai", "chatgpt", "anthropic", "claude.ai",
                       "dropbox", "github", "patreon", "streamz", "hbo", "videoland", "deezer", "cursor", "notion", "figma",
                       "linkedin", "railway", "vercel", "google workspace", "canva", "midjourney"]),
    ("Groceries", ["colruyt", "delhaize", "aldi", "lidl", "carrefour", "albert heijn", "okay ", "spar ",
                   "bio-planet", "bioplanet", "jumbo", "intermarche", "match ", "cora ", "proxy delhaize",
                   "ad delhaize", "louis delhaize", "e5 ", "comarkt", "renmans", "slagerij", "bakkerij",
                   "boulangerie", "boucherie", "crf ", "markt", "ah ", "coop", "migros", "albert ", "billa", "rewe",
                   "edeka", "conad", "esselunga", "auchan", "monoprix", "franprix", "maxima", "rimi ", "iki ",
                   "mercadona", "tesco", "kaufland", "penny ", "netto "]),
    ("Eating out", ["restaurant", "resto", "brasserie", "bistro", "cafe", "café", "bar ", "pizza", "sushi",
                    "mcdonald", "burger king", "quick ", "deliveroo", "uber eats", "ubereats", "takeaway",
                    "just eat", "starbucks", "panos", "exki", "le pain quotidien", "frituur", "friterie",
                    "kfc", "domino", "ristorante", "trattoria", "osteria", "pizzeria", "gasthaus", "taverne",
                    "pub ", "coffee", "koffie", "kavine", "restoranas", "karcema", "bakery", "lunch", "eetcafe", "friet", "prosciutteria", "gelato"]),
    ("Transport", ["nmbs", "sncb", "de lijn", "stib", "mivb", " tec ", "uber", "bolt ", "q8", "texaco", "esso",
                   "shell", "lukoil", "dats 24", "dats24", "gabriels", "octa+", "maes ", "totalenergies station",
                   "parking", "interparking", "indigo", "be-mobile", "4411", "poppy", "cambio", "blue-bike",
                   "ryanair", "brussels airlines", "klm", "lufthansa", "transavia", "eurostar", "thalys",
                   "flixbus", "tesla supercharger", "allego", "ionity", "shell recharge", "viapass", "telepeage",
                   "garage", "autokeuring", "carglass", "d'ieteren", "vab", "touring", "tesla", "supercharger",
                   "charging", "laadpaal", "leasing", "autostrad", "direz", "sanef", "aprr", "vinci autoroute",
                   "peage", "toll ", "aspit", "banden", "dott ", "lime ", "felyx", "unipark", "parkeren", "q-park", "easypark"]),
    ("Utilities", ["engie", "electrabel", "luminus", "eneco", "mega ", "bolt energie", "octa+ energie",
                   "totalenergies power", "fluvius", "water-link", "watergroep", "farys", "pidpa", "aquafin",
                   "vivaqua", "swde", "proximus", "telenet", "orange belgium", "base ", "mobile vikings",
                   "scarlet", "voo", "edpnet", "hey!", "digi "]),
    ("Mortgage", ["hypotheek", "hypothecaire", "woonkrediet", "woningkrediet", "woonlening", "credit logement",
                  "credit hypothecaire", "notaris", "notaire"]),
    ("Syndicus", ["syndic", "vme ", "acp ", "mede-eigendom", "copropriete"]),
    ("Rent", ["huur", "loyer", "rent ", "immo"]),
    ("Insurance", ["verzekering", "assurance", "insurance", "ag insurance", "ethias", "axa", "p&v", "baloise",
                   "allianz", "dkv", "vivium", "argenta assur", "federale verzekering", "kbc verzekeringen"]),
    ("Health", ["apotheek", "pharmacie", "pharmacy", "ziekenhuis", "hopital", "hôpital", "uz ", "az ",
                "dokter", "huisarts", "tandarts", "dentist", "kinesitherapie", "kine ", "opticien", "optiek",
                "mutualiteit", "mutualite", "ziekenfonds", "cm ", "solidaris", "helan", "partena", "lmn",
                "hospitalisatie", "farmaline", "newpharma", "medi-market"]),
    ("Shopping", ["amazon", "bol.com", "zalando", "coolblue", "ikea", "hema", "action", "zara", "h&m",
                  "decathlon", "mediamarkt", "media markt", "fnac ", "vanden borre", "kruidvat", "di ",
                  "primark", "c&a", "jbc", "ici paris", "planet parfum", "brico", "gamma", "hubo", "aveve",
                  "torfs", "schoenen", "veritas", "standaard boekhandel", "club ", "aliexpress", "temu",
                  "shein", "apple store", "krefel", "x2o", "kwantum", "casa ", "maisons du monde", "etsy",
                  "vinted", "2dehands", "paypal", "cos ", "uniqlo", "tuincentrum", "eurotuin", "buttinette",
                  "onlyprint", "copy", "drukkerij", "bloemen", "fleur"]),
    ("Leisure", ["kinepolis", "cinema", "bioscoop", "ticketmaster", "proximus go for music", "fnac spectacles",
                 "sportoase", "basic-fit", "basic fit", "jims", "fitness", "zwembad", "piscine", "museum",
                 "musee", "booking.com", "airbnb", "hotel", "camping", "steam", "playstation", "nintendo",
                 "xbox", "bol.com cadeau", "loterij", "nationaleloterij", "lotto", "resort", "ski", "swim", "theater", "concert"]),
    ("Children", ["kinderopvang", "creche", "crèche", "school", "ecole", "école", "speelplein", "jeugdbeweging",
                  "chiro", "scouts", "kdv", "onthaalouder", "kinderdagverblijf"]),
    ("Gifts & donations", ["gift", "donatie", "don ", "11.11.11", "artsen zonder grenzen", "unicef",
                           "rode kruis", "croix-rouge", "kom op tegen kanker", "natuurpunt", "greenpeace",
                           "amnesty", "wwf"]),
]

IN_RULES: list[tuple[str, list[str]]] = [
    ("Stocks", BROKERS + ["aandelen", "coupon", "beleggingsrekening", "effectenrekening"]),
    ("Salary", ["loon", "salaris", "salaire", "wedde", "payroll", "bezoldiging", "remuneration", "rémunération",
                "vakantiegeld", "pecule", "pécule", "eindejaarspremie", "13de maand"]),
    ("Child benefit", ["groeipakket", "kidslife", "fons ", "infino", "myfamily", "parentia", "kinderbijslag",
                       "allocations familiales"]),
    ("Refunds", ["terugbetaling", "remboursement", "refund", "teruggave", "restitution", "mutualiteit",
                 "ziekenfonds", "solidaris", "helan", "partena", "cm ", "verzekering", "paypal"]),
    ("Taxes", ["fod financien", "spf finances", "belastingdienst", "belasting", "impot"]),
    ("Dividends", ["dividend", "vvpr"]),
    ("Rent", ["huur", "loyer"]),
    ("Syndicus", ["syndic", "vme ", "acp "]),
    ("Interest", ["interest", "intrest", "rente ", "getrouwheidspremie", "basisrente", "prime de fidelite"]),
]


def fold(text: str) -> str:
    """Lower case, accents dropped, runs of spaces as one, with a space at both ends."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower().replace("?", " ")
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


_CARD = re.compile(r"\s+(?:Betaling met|Paiement avec|Payment with)\b.*$", re.I | re.S)
# The place after the shop's name: country + postcode ("BE9000 GENT", "NL1013CR Amsterdam",
# "LTLT-03231 Vilnius", "LTUNKNOWN ...").
_PLACE = re.compile(r"\s+[A-Z]{2}(?:[A-Z]{2}-?)?(?:\d[\dA-Z-]*|UNKNOWN)(?:\s.*)?$", re.S)


def merchant(text: str) -> str:
    """Who a card payment or cash withdrawal was with, from its message, when the bank gives no name:
    "AH 3024 BE9000 GENT Betaling met Apple Pay via ..." -> "AH 3024"."""
    text = (text or "").strip()
    if re.match(r"(geldopneming|geldopname|retrait)\b", text, re.I):
        return "Cash withdrawal"
    if not _CARD.search(text):
        return ""
    shop = _PLACE.sub("", _CARD.sub("", text)).strip()
    shop = re.sub(r"^[A-Z]{2,4}\*\s*", "", shop)  # payment processor prefix: "CCV*DE PAPEGAAI"
    return shop.replace("?", " ").strip()


def _name_tokens(name: str) -> tuple[str, ...]:
    return tuple(sorted(re.findall(r"[a-z0-9]+", fold(name))))


_COMPANY = re.compile(r"\b(comm\.?\s?v|bvba|bv|nv|srl|sprl|sa|vof|cv|scrl|asbl|vzw)\.?$", re.I)


def is_business(a: dict) -> bool:
    """A company's account: KBC calls the product "Business ...", or the holder is a company
    ("... COMMV", "... BV"). It starts left out of "All accounts", which is about your own money."""
    return bool(re.search(r"business|zakelijk|professional", a.get("product") or "", re.I)
                or _COMPANY.search((a.get("name") or "").strip()))


def own_markers(accounts: list[dict], view: list[dict] | None = None) -> set[str]:
    """What marks money as moved between your own accounts: their account numbers, and the names on
    them (also as "J. PEETERS" for "PEETERS JOSE"), for your accounts that aren't linked here.
    `view`: the accounts on screen (marked "@" + number). Money between two of them is moved
    money; to or from any other account of yours it counts, as OTHER_OWN (see `categorize`)."""
    out: set[str] = {"@" + a["iban"].replace(" ", "").upper() for a in (view or []) if a.get("iban")}
    out |= {"$" + a["iban"].replace(" ", "").upper() for a in accounts if a.get("iban") and is_business(a)}
    for a in accounts:
        if a.get("iban"):
            out.add(a["iban"].replace(" ", "").upper())
        tokens = list(_name_tokens(a.get("name") or ""))
        if len(tokens) < 2:
            continue
        out.add("~" + " ".join(tokens))
        for i, first in enumerate(tokens):  # each word in turn as the first name, as an initial
            rest = tokens[:i] + tokens[i + 1:] + [first[0]]
            out.add("~" + " ".join(sorted(rest)))
    return out


def counterparty_key(name: str, iban: str = "") -> str:
    """How a counterparty is recognised for your own rules: its name, else its account number."""
    name = fold(name).strip()
    return name or (iban or "").replace(" ", "").upper()


def categorize(amount: float, counterparty: str, text: str, counterparty_iban: str = "",
               own_ibans: frozenset[str] | set[str] = frozenset(), mine: dict[str, str] | None = None) -> str:
    """The category of one transaction. `mine`: your own rules, counterparty key -> category."""
    iban = (counterparty_iban or "").replace(" ", "").upper()
    if iban[4:8] == "BUNQ" or BUNQ.search(fold(f"{counterparty} {text}")):
        return "Bunq"
    own = (bool(iban) and iban in own_ibans) or (
        bool(counterparty) and "~" + " ".join(_name_tokens(counterparty)) in own_ibans and not LOAN.search(fold(text)))
    if own:
        message = fold(text)
        for category, pattern in PAID_TO_YOU:
            if pattern.search(message):
                return category
        if any(m.startswith("@") for m in own_ibans) and "@" + iban not in own_ibans:
            if "$" + iban in own_ibans:
                return CURRENT_ACCOUNT  # to or from your company: its current account with you
            return OTHER_OWN  # the other account isn't in this view: the money leaves or enters it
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
        "income": [c for c, _ in IN_RULES] + EXTRA_IN + [OTHER_IN],
        "spending": [c for c, _ in OUT_RULES] + EXTRA_OUT + [OTHER_OUT],
        "both": [TRANSFER],
    }


def group(amount: float, category: str) -> str:
    """The line spending is shown on, the same as in the plan: Recurring for utilities,
    subscriptions and insurance; the plan's own lines, the big one-offs and moved money as they
    are; Life for everything else. Income keeps its category."""
    if amount >= 0 or category in (TRANSFER, OTHER_OWN) or category in BIG_EVENTS:
        return category
    for name, members in PLAN_GROUPS.items():
        if category in members:
            return name
    return category if category in PLAN["out"] else LIFE
