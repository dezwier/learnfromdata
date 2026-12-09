"""Pure reporting functions over the neutral shapes of ledger.py (any platform).

Assumes a Belgian (MAR/PCMN) chart of accounts:
  55xxxx  bank accounts
  400000  customers, 440000 suppliers
  48x "RC ..."  rekening courant (current account with the director)
  499700 / 499900  Vraagposten / Rekening onbekend: holding accounts for unmatched items
  6       costs, 7 income; 69 and 79 are profit appropriation (dividends,
          carried-over profit) and are neither costs nor income
  67 / 77 corporate tax (vennootschapsbelasting) and its regularisations: kept
          apart from the costs, as the tax on the profit before tax
"""

from __future__ import annotations

import hashlib
import html
import re
from collections import defaultdict
from datetime import date

UNMATCHED_ACCOUNTS = {"499700", "499900"}
INVOICE_ACCOUNTS = {"400000", "440000"}

# Expense categories by account prefix (longest prefix wins).
EXPENSE_CATEGORIES = {
    "60": "Purchases",
    "610": "Rent & leasing",
    "611": "Office & supplies",
    "612": "Utilities & maintenance",
    "613": "Insurance",
    "614": "Transport & travel",
    "615": "Accountant & advisors",
    "616": "Telecom, subscriptions & hospitality",
    "617": "Temporary staff",
    "618": "Director pay",
    "62": "Salaries",
    "63": "Depreciation",
    "64": "Other operating costs",
    "65": "Interest & bank costs",
    "66": "Exceptional costs",
}
CAR_PATTERN = re.compile(r"bedrijfswagen|wagen|tesla|auto|brandstof|opladen", re.I)


def is_bank(code: str) -> bool:
    return code.startswith("55")


def is_rekening_courant(code: str, description: str) -> bool:
    return code.startswith("48") and bool(re.search(r"\bRC\b|rekening[- ]courant", description, re.I))


def clean_name(name: str) -> str:
    """Drop template placeholders such as 'Rente lening aan {0}'."""
    return re.sub(r"\s*\{\d+\}", "", name).strip()


def short_description(text: str) -> str:
    """Make a bank statement line readable: drop the transaction-type prefix and amount echo.

    'Binnenlandse overschrijvingen - SEPA credit transfers : Overschrijving te uwen gunste
     | Netto bedrag: 306,060 : BTW - TERUGBETALING | ...' -> 'Overschrijving te uwen gunste · BTW - TERUGBETALING · ...'
    """
    text = re.sub(r"\s+", " ", html.unescape(text)).strip()
    parts = []
    for i, part in enumerate(text.split("|")):
        part = part.strip()
        if i == 0 and " : " in part:
            part = part.split(" : ", 1)[1]
        part = re.sub(r"^Netto bedrag: [\d.,]+\s*:?\s*", "", part).strip()
        part = _shorter(part)
        if part:
            parts.append(part)
    return " · ".join(parts)


def _shorter(part: str) -> str:
    """Bank boilerplate that says nothing: card details, customer references."""
    # Card payments: the bank cuts the line off before the shop's name, so card scheme and day are
    # all there is ("Debet ATM/POS - Gemaskeerde PAN ...: 5559... - Kaartschema: TINA - ... Datum
    # verrichting: 02-12-26 - Uur ...").
    if part.startswith("Debet ATM/POS"):
        scheme = re.search(r"Kaartschema: ([^-]+?) -", part)
        day = re.search(r"Datum verrichting: ([\d-]+)", part)
        return " ".join(x.group(1).strip() for x in (scheme, day) if x)
    if part.startswith("Klantreferentie:"):
        return ""
    part = part.replace("Betaling met debetkaart binnen eurozone", "Betaling met debetkaart")
    return re.sub(r"^Overschrijving of storting met een gestructureerde mededeling: ", "Mededeling ", part)


def expense_category(code: str, name: str) -> str:
    # 6149~: an account a Dutch chart mapping marks as company car (chartmap.py).
    if CAR_PATTERN.search(name) or code.startswith("6149~"):
        return "Company car"
    for length in (3, 2):
        if code[:length] in EXPENSE_CATEGORIES:
            return EXPENSE_CATEGORIES[code[:length]]
    return "Other costs"


# -- income & expenses -----------------------------------------------------
def _pl_total(rows: list[dict], code_key: str) -> float:
    return sum(
        r["amount"] for r in rows if r[code_key][:1] in ("6", "7") and not r[code_key].startswith(("69", "79"))
    )


def first_year_is_extended(first_balances: list[dict], second_balances: list[dict], second_lines: list[dict]) -> bool:
    """True when the first financial year continues into the next calendar year.

    Then the year-end P&L balance of the second year equals the first year's
    balance plus the second year's own bookings.
    """
    first = _pl_total(first_balances, "code")
    second = _pl_total(second_balances, "code")
    own = _pl_total(second_lines, "account")
    return abs(first) >= 0.01 and abs(second - own - first) < 0.01 and abs(second - own) >= 0.01


def profit_appropriation(years: list[int], accounts: dict[str, dict], result: dict[int, float]) -> dict:
    """What happened to the profit, per year:

        brought forward + result - distributions (dividends, reserves) = carried forward

    Bookkeeping platforms book "brought forward" (790) only when a year is closed, so for an open
    year it is taken from the previous year's carried-forward amount. 693 (profit to
    carry forward) is the outcome itself, not a distribution, so it is left out.
    """
    asc = sorted(years)
    distributions = [
        {"code": a["code"], "name": a["name"], "years": {y: round(a["years"].get(y, 0.0), 2) for y in years}}
        for code, a in sorted(accounts.items())
        if code.startswith("69") and not code.startswith("693")
    ]
    brought, carried = {}, {}
    for y in asc:
        booked = sum(a["years"].get(y, 0.0) for code, a in accounts.items() if code.startswith("79"))
        brought[y] = round(booked if booked else carried.get(y - 1, 0.0), 2)
        out = sum(d["years"][y] for d in distributions)
        carried[y] = round(brought[y] + result[y] - out, 2)
    return {
        "broughtForward": {y: brought[y] for y in years},
        "distributions": distributions,
        "carriedForward": {y: carried[y] for y in years},
    }


def income_and_expenses(balances_by_year: dict[int, list[dict]]) -> dict:
    """Income per account and expenses per category, with one column per year.

    `balances_by_year` maps year -> balance rows at the end of that year (income and
    cost accounts count from the start of that year).
    """
    years = sorted(balances_by_year, reverse=True)
    income: dict[str, dict] = {}
    categories: dict[str, dict] = {}
    taxes: dict[str, dict] = {}
    appropriation: dict[str, dict] = {}
    for year, rows in balances_by_year.items():
        for row in rows:
            code, name = row["code"], clean_name(row["name"])
            value = row["amount"]
            if not value:
                continue
            if code.startswith(("69", "79")):
                # Profit appropriation: kept apart from the result. 79 is credit (profit
                # brought in), 69 debit (dividends, profit carried forward): both shown positive.
                acc = appropriation.setdefault(code, {"code": code, "name": name, "years": defaultdict(float)})
                acc["years"][year] += -value if code.startswith("79") else value
                continue
            if code.startswith(("67", "77")):
                # Corporate tax (67) less tax refunds and regularisations (77, credit).
                acc = taxes.setdefault(code, {"code": code, "name": name, "years": defaultdict(float)})
                acc["years"][year] += value
                continue
            if code.startswith("7"):
                acc = income.setdefault(code, {"code": code, "name": name, "years": defaultdict(float)})
                acc["years"][year] += -value
            elif code.startswith("6"):
                cat = categories.setdefault(
                    expense_category(code, name), {"years": defaultdict(float), "accounts": {}}
                )
                cat["years"][year] += value
                acc = cat["accounts"].setdefault(code, {"code": code, "name": name, "years": defaultdict(float)})
                acc["years"][year] += value

    def by_year(values: dict) -> dict[int, float]:
        return {y: round(values.get(y, 0.0), 2) for y in years}

    def order(items: list[dict]) -> list[dict]:
        latest = years[0] if years else None
        return sorted(items, key=lambda r: -abs(r["years"].get(latest, 0)) if latest else 0)

    income_rows = order([{**a, "years": by_year(a["years"])} for a in income.values()])
    expense_rows = order(
        [
            {
                "category": name,
                "years": by_year(cat["years"]),
                "accounts": order([{**a, "years": by_year(a["years"])} for a in cat["accounts"].values()]),
            }
            for name, cat in categories.items()
        ]
    )
    # Revenue (70) on its own; everything else (benefits in kind, interest, misc.) as "Other income".
    income_groups = []
    for label, accounts in (
        ("Revenue", [r for r in income_rows if r["code"].startswith("70")]),
        ("Other income", [r for r in income_rows if not r["code"].startswith("70")]),
    ):
        if accounts:
            total = {y: round(sum(a["years"][y] for a in accounts), 2) for y in years}
            income_groups.append({"category": label, "years": total, "accounts": accounts})
    income_total = {y: round(sum(r["years"][y] for r in income_rows), 2) for y in years}
    expense_total = {y: round(sum(r["years"][y] for r in expense_rows), 2) for y in years}
    tax_accounts = order([{**a, "years": by_year(a["years"])} for a in taxes.values()])
    tax_total = {y: round(sum(a["years"][y] for a in tax_accounts), 2) for y in years}
    before_tax = {y: round(income_total[y] - expense_total[y], 2) for y in years}
    result = {y: round(before_tax[y] - tax_total[y], 2) for y in years}
    return {
        "years": years,
        "income": income_rows,
        "incomeGroups": income_groups,
        "expenses": expense_rows,
        "tax": {"category": "Corporate tax", "years": tax_total, "accounts": tax_accounts},
        "appropriation": profit_appropriation(years, appropriation, result),
        "totals": {
            "income": income_total,
            "expenses": expense_total,
            "beforeTax": before_tax,
            "tax": tax_total,
            "result": result,
        },
    }


# -- bank ------------------------------------------------------------------
def bank_lines(lines: list[dict], names: dict[str, str]) -> list[dict]:
    """Classify each bank line by its counter-booking.

    A bank line and its counter-entry belong to one booking (`entry`); platforms without a
    booking id (Yuki) give lines that share date and description instead.
    """
    def key(line: dict) -> tuple:
        return ("entry", line["entry"]) if line.get("entry") else (line["date"], line["description"])

    contra: dict[tuple, list[dict]] = defaultdict(list)
    for line in lines:
        if not is_bank(line["account"]):
            contra[key(line)].append(line)

    out = []
    for line in lines:
        code = line["account"]
        if not is_bank(code):
            continue
        counter = contra.get(key(line), [])
        codes = sorted({c["account"] for c in counter})
        if not codes:
            status = "unknown"
        elif set(codes) & UNMATCHED_ACCOUNTS:
            status = "unmatched"
        elif set(codes) & INVOICE_ACCOUNTS:
            status = "invoice"
        else:
            status = "booked"
        contact = next((c["contact"] for c in counter if c.get("contact")), "") or line.get("contact", "")
        contact = html.unescape(contact or "")
        out.append(
            {
                "date": line["date"],
                "amount": round(line["amount"], 2),
                "description": line["description"],
                "summary": short_description(line["description"]),
                "contact": contact,
                "status": status,
                "bookedTo": [{"code": c, "name": clean_name(names.get(c, ""))} for c in codes],
            }
        )
    out.sort(key=lambda r: r["date"], reverse=True)
    # A stable id per line (the AI's suggestions refer to it); equal lines get a counter.
    seen: dict[str, int] = defaultdict(int)
    for row in out:
        base = f"{row['date']}|{row['amount']}|{row['description']}"
        seen[base] += 1
        row["id"] = hashlib.sha1(f"{base}|{seen[base]}".encode()).hexdigest()[:12]
    return out


def _doc_ref(row: dict) -> dict:
    """What the page needs to show an invoice in its drawer."""
    return {k: row.get(k) for k in ("file", "kind", "contact", "reference", "date", "amount")}


def link_invoices(bank_rows: list[dict], invoice_rows: list[dict]) -> None:
    """Give bank lines paid against an invoice that invoice (`invoice`), when one fits.

    Payments don't carry the invoice's document (Yuki leaves it empty), so the invoice is the one
    of the same customer or supplier for the same amount, dated on or before the payment: the
    latest such one. Each invoice is used once; split or combined payments get none.
    """
    used: set[str] = set()
    rows = [r for r in invoice_rows if r.get("file") and r.get("contact")]
    lines = sorted((b for b in bank_rows if b["status"] == "invoice" and b.get("contact")), key=lambda b: b["date"])

    def fits(r: dict, line: dict) -> bool:
        return r["id"] not in used and r["date"] <= line["date"] and abs(abs(r["amount"]) - abs(line["amount"])) < 0.005

    # The same name first; then names that only share their first word ("Xerius Sociaal ..." and
    # "XERIUS ONDERLINGE ..."), within LINK_DAYS.
    for same in (_same_contact, _same_first_word):
        for line in lines:
            if "invoice" in line:
                continue
            candidates = [r for r in rows if fits(r, line) and same(r["contact"], line["contact"])
                          and (same is _same_contact or _days(r["date"], line["date"]) <= LINK_DAYS)]
            if candidates:
                best = max(candidates, key=lambda r: r["date"])
                used.add(best["id"])
                line["invoice"] = _doc_ref(best)


LINK_DAYS = 120


def _days(a: str, b: str) -> int:
    return abs((date.fromisoformat(b) - date.fromisoformat(a)).days)


def _same_contact(a: str, b: str) -> bool:
    return a.strip().lower() == b.strip().lower()


def _same_first_word(a: str, b: str) -> bool:
    wa, wb = (re.findall(r"[a-z0-9]+", x.lower()) for x in (a, b))
    return bool(wa and wb) and wa[0] == wb[0] and len(wa[0]) >= 4


def key_balances(balances: list[dict]) -> dict:
    """Bank and rekening-courant balances from balance rows."""
    bank, rc = [], []
    for row in balances:
        code, desc = row["code"], row["name"]
        item = {"code": code, "name": desc, "amount": round(row["amount"], 2)}
        if is_bank(code):
            bank.append(item)
        elif is_rekening_courant(code, desc):
            rc.append(item)
    return {"bank": bank, "rekeningCourant": rc}


# -- invoices --------------------------------------------------------------
def invoices(
    documents: list[dict], open_items: list[dict], booked_document_ids: set[str], today: date
) -> list[dict]:
    """Sales and purchase invoices with a payment status.

    - open:     still in the platform's outstanding items (overdue when past due date)
    - paid:     booked and no longer outstanding
    - pending:  uploaded but not booked yet
    """
    open_by_doc = {o["document"]: o for o in open_items if o.get("document")}
    out = []
    for doc in documents:
        amount = round(doc["amount"], 2)
        item = open_by_doc.get(doc["id"])
        due = (item or {}).get("due", "")
        if item:
            open_amount = round(item["open"], 2)
            if due and due < today.isoformat():
                status = "overdue"
            elif open_amount and abs(open_amount) < abs(amount):
                status = "partial"
            else:
                status = "open"
        elif doc["id"] in booked_document_ids:
            status, open_amount = "paid", 0.0
        else:
            status, open_amount = "pending", amount
        out.append(
            {
                "id": doc["id"],
                "kind": doc["kind"],
                "date": doc["date"],
                "contact": html.unescape(doc.get("contact") or (item or {}).get("contact", "")),
                "description": html.unescape((item or {}).get("description") or doc.get("subject", "")),
                "reference": doc.get("reference") or (item or {}).get("reference", ""),
                "amount": amount,
                "open": open_amount,
                "dueDate": due,
                "status": status,
                "file": doc.get("file") or "",
                **({"foreign": doc["foreign"]} if doc.get("foreign") else {}),
            }
        )
    out.sort(key=lambda r: r["date"], reverse=True)
    return out


# -- rekening courant ------------------------------------------------------
def _norm(text: str) -> str:
    return re.sub(r"[^a-z]", "", html.unescape(text).lower())


def rekening_courant(
    accounts: list[dict], opening: dict[str, float], lines: list[dict], bank: list[dict]
) -> dict:
    """Opening balance, bookings and closing balance of the RC account(s).

    Amounts are shown from the director's side: positive = the company owes you.
    The books store that as a credit (negative) balance, so signs are flipped.
    `bank` are classified bank lines; unmatched ones mentioning the director's
    surname are returned as likely RC movements that still need booking.
    """
    codes = {a["code"] for a in accounts}
    rows = []
    for line in sorted(lines, key=lambda l: l["date"]):
        if line["account"] not in codes:
            continue
        amount = -round(line["amount"], 2)
        rows.append(
            {
                "date": line["date"],
                "amount": amount,
                "direction": "to_company" if amount > 0 else "to_you",
                "description": short_description(line["description"]),
            }
        )
    opening_total = -round(sum(opening.get(c, 0.0) for c in codes), 2)
    closing_total = -round(sum(a["amount"] for a in accounts), 2)

    # Surname = last word of the RC account name, e.g. "RC Desiré De Waele" -> "waele".
    surnames = {_norm(a["name"].split()[-1]) for a in accounts if a["name"].split()}
    surnames.discard("")
    suggestions = [
        {"date": b["date"], "amount": b["amount"], "description": b["summary"]}
        for b in bank
        if b["status"] == "unmatched" and any(s in _norm(b["description"]) for s in surnames)
    ]
    return {
        "accounts": accounts,
        "opening": opening_total,
        "lines": rows,
        "closing": closing_total,
        "movements": round(sum(r["amount"] for r in rows), 2),
        "suggestions": suggestions,
    }
