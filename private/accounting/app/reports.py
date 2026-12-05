"""Pure reporting functions over Yuki data.

Assumes a Belgian (MAR/PCMN) chart of accounts:
  55xxxx  bank accounts
  400000  customers, 440000 suppliers
  48x "RC ..."  rekening courant (current account with the director)
  499700 / 499900  Vraagposten / Rekening onbekend: Yuki's holding accounts for unmatched items
  6       costs, 7 income; 69 and 79 are profit appropriation (dividends,
          carried-over profit) and are neither costs nor income
  67 / 77 corporate tax (vennootschapsbelasting) and its regularisations: kept
          apart from the costs, as the tax on the profit before tax
"""

from __future__ import annotations

import html
import re
from collections import defaultdict
from datetime import date

from .yuki import to_float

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
    """Drop Yuki template placeholders such as 'Rente lening aan {0}'."""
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
        if part:
            parts.append(part)
    return " · ".join(parts)


def expense_category(code: str, name: str) -> str:
    if CAR_PATTERN.search(name):
        return "Company car"
    for length in (3, 2):
        if code[:length] in EXPENSE_CATEGORIES:
            return EXPENSE_CATEGORIES[code[:length]]
    return "Other costs"


def _amount(row: dict, *keys: str) -> float:
    for key in keys:
        if row.get(key) not in (None, ""):
            return to_float(row[key]) or 0.0
    return 0.0


# -- income & expenses -----------------------------------------------------
def _pl_total(rows: list[dict], code_key: str, amount_key: str) -> float:
    return sum(
        _amount(r, amount_key)
        for r in rows
        if r.get(code_key, "")[:1] in ("6", "7") and not r.get(code_key, "").startswith(("69", "79"))
    )


def first_year_is_extended(first_balances: list[dict], second_balances: list[dict], second_lines: list[dict]) -> bool:
    """True when the first financial year continues into the next calendar year.

    Then the year-end P&L balance of the second year equals the first year's
    balance plus the second year's own bookings.
    """
    first = _pl_total(first_balances, "Code", "Amount")
    second = _pl_total(second_balances, "Code", "Amount")
    own = _pl_total(second_lines, "glAccountCode", "transactionAmount")
    return abs(first) >= 0.01 and abs(second - own - first) < 0.01 and abs(second - own) >= 0.01


def profit_appropriation(years: list[int], accounts: dict[str, dict], result: dict[int, float]) -> dict:
    """What happened to the profit, per year:

        brought forward + result - distributions (dividends, reserves) = carried forward

    Yuki books "brought forward" (790) only when a year is closed, so for an open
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

    `balances_by_year` maps year -> GLAccountBalance rows at the end of that year
    (Yuki returns fiscal-year-to-date amounts for P&L accounts).
    """
    years = sorted(balances_by_year, reverse=True)
    income: dict[str, dict] = {}
    categories: dict[str, dict] = {}
    taxes: dict[str, dict] = {}
    appropriation: dict[str, dict] = {}
    for year, rows in balances_by_year.items():
        for row in rows:
            code, name = row.get("Code", ""), clean_name(row.get("Description", ""))
            value = _amount(row, "Amount")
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

    A bank statement line and its counter-entry share date and description, so
    they are paired on that key.
    """
    contra: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for line in lines:
        if not is_bank(line.get("glAccountCode", "")):
            contra[(line.get("transactionDate", ""), line.get("description", ""))].append(line)

    out = []
    for line in lines:
        code = line.get("glAccountCode", "")
        if not is_bank(code):
            continue
        counter = contra.get((line.get("transactionDate", ""), line.get("description", "")), [])
        codes = sorted({c.get("glAccountCode", "") for c in counter})
        if not codes:
            status = "unknown"
        elif set(codes) & UNMATCHED_ACCOUNTS:
            status = "unmatched"
        elif set(codes) & INVOICE_ACCOUNTS:
            status = "invoice"
        else:
            status = "booked"
        contact = next((c.get("fullName") for c in counter if c.get("fullName")), "") or line.get("fullName", "")
        contact = html.unescape(contact)
        out.append(
            {
                "date": line.get("transactionDate", "")[:10],
                "amount": round(_amount(line, "transactionAmount"), 2),
                "description": line.get("description", ""),
                "summary": short_description(line.get("description", "")),
                "contact": contact,
                "status": status,
                "bookedTo": [{"code": c, "name": clean_name(names.get(c, ""))} for c in codes],
            }
        )
    out.sort(key=lambda r: r["date"], reverse=True)
    return out


def key_balances(balances: list[dict]) -> dict:
    """Bank and rekening-courant balances from a GLAccountBalance result."""
    bank, rc = [], []
    for row in balances:
        code, desc = row.get("Code", ""), row.get("Description", "")
        item = {"code": code, "name": desc, "amount": round(_amount(row, "Amount"), 2)}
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

    - open:     still in Yuki's outstanding items (overdue when past due date)
    - paid:     booked and no longer outstanding
    - pending:  in the archive but not booked by Yuki yet
    """
    open_by_doc = {o.get("DocumentID"): o for o in open_items if o.get("DocumentID")}
    out = []
    for doc in documents:
        type_desc = doc.get("TypeDescription", "")
        kind = "sales" if re.search(r"verkoop|sales|vente", type_desc, re.I) else "purchase"
        amount = round(_amount(doc, "Amount"), 2)
        item = open_by_doc.get(doc.get("ID"))
        due = (item or {}).get("DueDate", "")[:10]
        if item:
            open_amount = round(_amount(item, "OpenAmount"), 2)
            if due and due < today.isoformat():
                status = "overdue"
            elif open_amount and abs(open_amount) < abs(amount):
                status = "partial"
            else:
                status = "open"
        elif doc.get("ID") in booked_document_ids:
            status, open_amount = "paid", 0.0
        else:
            status, open_amount = "pending", amount
        out.append(
            {
                "id": doc.get("ID"),
                "kind": kind,
                "date": doc.get("DocumentDate", "")[:10],
                "contact": html.unescape(doc.get("ContactName", "") or (item or {}).get("Contact", "")),
                "description": html.unescape((item or {}).get("Description") or doc.get("Subject", "")),
                "reference": doc.get("Reference", "") or (item or {}).get("Reference", ""),
                "amount": amount,
                "open": open_amount,
                "dueDate": due,
                "status": status,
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
    Yuki stores that as a credit (negative) balance, so signs are flipped.
    `bank` are classified bank lines; unmatched ones mentioning the director's
    surname are returned as likely RC movements that still need booking.
    """
    codes = {a["code"] for a in accounts}
    rows = []
    for line in sorted(lines, key=lambda l: l.get("transactionDate", "")):
        if line.get("glAccountCode") not in codes:
            continue
        amount = -round(_amount(line, "transactionAmount"), 2)
        rows.append(
            {
                "date": line.get("transactionDate", "")[:10],
                "amount": amount,
                "direction": "to_company" if amount > 0 else "to_you",
                "description": short_description(line.get("description", "")),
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
