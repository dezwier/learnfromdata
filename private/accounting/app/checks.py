"""Automatic bookkeeping checks: things that look wrong or still need action.

Pure functions over data the app already loads (bank lines, invoices and
balances), so they are easy to test. Every check returns the same shape:

    {"id", "level": "action" | "info", "title", "text", "amount", "items": [...]}
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import date, timedelta

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
STANDING_ORDER = "doorlopende opdracht"
OLD_AFTER_DAYS = 60


def _check(cid: str, level: str, title: str, text: str, amount: float | None = None, items=None, mail=None) -> dict:
    return {
        "id": cid,
        "level": level,
        "title": title,
        "text": text,
        "amount": None if amount is None else round(amount, 2),
        "items": items or [],
        # For the mail to the accountant: one line saying what and where in the books, then one bullet
        # per thing to fix. None when there is nothing for the accountant to do.
        "mail": mail,
    }


MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def eur(v: float) -> str:
    """Belgian notation: € 1.234,56 (and -€ 68,40)."""
    s = f"{abs(v):,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return f"{'-' if v < 0 else ''}€ {s}"


def day(d: str) -> str:
    """2026-11-12 -> 12 Nov 2026."""
    try:
        x = date.fromisoformat(d[:10])
    except ValueError:
        return d
    return f"{x.day} {MONTH_ABBR[x.month - 1]} {x.year}"


MAIL_ITEMS = 3  # per point; the rest becomes "and 12 more (€ …)"


def short_day(d: str) -> str:
    """2026-10-16 -> 16/10/26."""
    try:
        x = date.fromisoformat(d[:10])
    except ValueError:
        return d
    return f"{x.day}/{x.month}/{x.year % 100:02d}"


def _ref(r: dict) -> str:
    """'Druk & Zo DZ2026118 (16/10/26, € 214,75)'."""
    name = " ".join(x for x in (r.get("contact") or "", r.get("reference") or "") if x) or "Unknown"
    return f"{name} ({short_day(r['date'])}, {eur(r['amount'])})"


def _mail(line: str, entries: list[tuple[str, float]]) -> dict:
    """A point of the mail: a short line, then a few examples; the rest summed up."""
    shown = [text for text, _ in entries[:MAIL_ITEMS]]
    rest = entries[MAIL_ITEMS:]
    if rest:
        shown.append(f"and {len(rest)} more ({eur(sum(a for _, a in rest))})")
    return {"line": line, "items": shown}


def _month(d: str) -> int:
    return int(d[5:7])


def _item(d: str, text: str, amount: float | None, docs: list[dict] = (), *, copies: bool = False) -> dict:
    item = {"date": d, "text": text, "amount": None if amount is None else round(amount, 2)}
    # The invoices behind the item, to show in the page's drawer: copies of one invoice (a duplicate)
    # side by side to compare, different invoices one after another.
    shown = [{k: r.get(k) for k in ("file", "kind", "contact", "reference", "date", "amount")} for r in docs if r.get("file")]
    if shown:
        item["docs"] = shown
        if copies and len(shown) > 1:
            item["compare"] = True
    return item


# -- standing orders --------------------------------------------------------
def missing_standing_orders(bank_rows: list[dict]) -> list[dict]:
    """Monthly standing orders (e.g. rent) with months missing in between.

    Only gaps between the first and last payment of the year count, so a payment
    that was stopped on purpose (e.g. salary) is not flagged. A one-off payment
    mentioning the same keyword (e.g. "Huur juli, augustus") covers missing
    months when its amount is a multiple of the monthly amount.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in bank_rows:
        parts = [p.strip() for p in row["summary"].split("·")]
        if len(parts) > 1 and parts[0].lower().startswith(STANDING_ORDER) and parts[1]:
            groups[parts[1].upper()].append(row)

    out = []
    for key, rows in sorted(groups.items()):
        monthly = Counter(r["amount"] for r in rows).most_common(1)[0][0]
        if not monthly:
            continue
        paid = {_month(r["date"]) for r in rows}
        gaps = [m for m in range(min(paid), max(paid) + 1) if m not in paid]
        if not gaps:
            continue
        ids = {id(r) for r in rows}
        catch_up = sum(
            r["amount"]
            for r in bank_rows
            if id(r) not in ids and key.lower() in r["summary"].lower() and (r["amount"] > 0) == (monthly > 0)
        )
        covered = min(len(gaps), round(abs(catch_up) / abs(monthly)))
        left = gaps[covered:]
        if not left:
            continue
        names = ", ".join(MONTHS[m - 1] for m in left)
        out.append(
            _check(
                f"standing-{key.lower()}",
                "action",
                f"Monthly “{key.title()}” payment missing for {len(left)} month{'s' * (len(left) > 1)}",
                f"The standing order did not run in {names}, probably because the "
                "account was short of money. Pay the missing months in one transfer that mentions "
                f"“{key.lower()}”, or ask your accountant to book them as a debt.",
                abs(monthly) * len(left),
                [_item(f"{rows[0]['date'][:4]}-{m:02d}-01", f"{key.title()} {MONTHS[m - 1]} not paid", monthly) for m in left],
            )
        )
    return out


# -- bank -------------------------------------------------------------------
MATCH_DAYS = 10


def _document_for(row: dict, invoice_rows: list[dict]) -> dict | None:
    """An unbooked or open document with the same amount, dated close to the bank line."""
    day = date.fromisoformat(row["date"])
    candidates = [
        r
        for r in invoice_rows
        if r["status"] != "paid"
        and abs(abs(r["amount"]) - abs(row["amount"])) < 0.005
        and r["date"]
        and abs((date.fromisoformat(r["date"]) - day).days) <= MATCH_DAYS
    ]
    return min(candidates, key=lambda r: abs((date.fromisoformat(r["date"]) - day).days), default=None)


def unmatched_bank_lines(bank_rows: list[dict], invoice_rows: list[dict] | None = None) -> list[dict]:
    """Bank lines not linked to anything, split by whether a matching document exists."""
    rows = [r for r in bank_rows if r["status"] in ("unmatched", "unknown")]
    if not rows:
        return []
    found, missing = [], []
    for r in rows:
        doc = _document_for(r, invoice_rows or [])
        if doc:
            label = doc["contact"] or doc["reference"] or "a document"
            found.append(_item(r["date"], f"Probably {label} (document of {doc['date']}) · {r['summary']}", r["amount"], [doc]))
        else:
            missing.append(_item(r["date"], r["summary"], r["amount"]) | {"accounts": r.get("bookedTo") or []})
    out = []
    if missing:
        out.append(
            _check(
                "bank-unmatched",
                "action",
                f"{len(missing)} bank line{'s' * (len(missing) > 1)} not linked to anything",
                "Your accountant doesn't know what these payments are for. Upload the receipt or tell them.",
                sum(i["amount"] for i in missing),
                [{k: v for k, v in i.items() if k != "accounts"} for i in missing],
                _mail(
                    "Bank lines on "
                    + (", ".join(sorted({f"{a['code']} {a['name']}".strip() for i in missing for a in i["accounts"]})) or "an unknown account")
                    + ", not linked yet:",
                    [
                        (f"{short_day(i['date'])} {eur(i['amount'])} {i['text'].split(' · ')[-1]}", i["amount"])
                        for i in sorted(missing, key=lambda i: -abs(i["amount"]))
                    ],
                ),
            )
        )
    if found:
        out.append(
            _check(
                "bank-unmatched-has-document",
                "info",
                f"{len(found)} bank line{'s' * (len(found) > 1)} waiting to be linked to a document",
                "A document with the same amount is in your books. Your accountant links them when booking it; "
                "nothing to do unless the match shown is wrong.",
                sum(i["amount"] for i in found),
                found,
            )
        )
    return out


# -- invoices ---------------------------------------------------------------
BOOKED = ("open", "overdue", "partial", "paid")


def _norm_ref(ref: str | None) -> str:
    """Invoice number without spaces, slashes or case: 'IM 2026/03/4159696' == 'IM2026034159696'."""
    return re.sub(r"[^0-9a-z]", "", (ref or "").lower())


def duplicate_invoices(invoice_rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in invoice_rows:
        if r["kind"] == "purchase" and r["contact"] and r["amount"]:
            group = groups[(r["contact"], r["amount"], r["date"])]
            # The same document read twice is not a second upload.
            if r.get("id") and any(o.get("id") == r["id"] for o in group):
                continue
            group.append(r)
    dupes = [rows for rows in groups.values() if len(rows) > 1]
    if not dupes:
        return []
    booked = [rows for rows in dupes if all(r.get("status") in BOOKED for r in rows)]
    entries = [
        (_ref({**rows[0], "reference": " / ".join(dict.fromkeys(r.get("reference") or "" for r in rows)).strip(" /")}),
         rows[0]["amount"])
        for rows in dupes
    ]
    items = []
    for rows in dupes:
        refs = {_norm_ref(r.get("reference")) for r in rows}
        same_ref = len(refs) == 1 and "" not in refs
        notes = [
            "same invoice number" if same_ref else "different invoice numbers",
            "all booked" if rows in booked else "not all booked",
        ]
        ref_text = " / ".join(r.get("reference") or "no reference" for r in rows)
        items.append(_item(rows[0]["date"], f"{rows[0]['contact']} · {len(rows)}× · {', '.join(notes)} · {ref_text}",
                           rows[0]["amount"], rows, copies=True))
    if booked:
        n = len(booked)
        title = f"{n} purchase invoice{'s' * (n > 1)} booked twice"
        text = (
            "Each row is a supplier with more than one booked invoice for the same amount on the same date, so the "
            "cost and the amount owed are counted twice. When the invoice numbers match (spaces and slashes ignored), "
            "ask your accountant to delete one copy and link the payment to the other."
        )
        amount = sum(rows[0]["amount"] * (len(rows) - 1) for rows in booked)
    else:
        title = f"{len(dupes)} purchase invoice{'s' * (len(dupes) > 1)} possibly uploaded twice"
        text = (
            "Each row is a supplier with more than one document for the same amount on the same date, but not all "
            "copies are booked yet. If a copy is a duplicate, ask your accountant to delete it before it gets booked."
        )
        amount = sum(rows[0]["amount"] * (len(rows) - 1) for rows in dupes)
    mail = _mail("In twice, could you remove one copy:", entries)
    return [_check("invoice-duplicates", "action", title, text, amount, items, mail)]


def old_unpaid_invoices(invoice_rows: list[dict], today: date) -> list[dict]:
    """Purchase invoices still open long after their date: usually paid but not linked."""
    cutoff = (today - timedelta(days=OLD_AFTER_DAYS)).isoformat()
    rows = [
        r
        for r in invoice_rows
        if r["kind"] == "purchase" and r["status"] in ("open", "overdue", "partial") and r["open"] > 0 and r["date"] < cutoff
    ]
    if not rows:
        return []
    by_contact: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_contact[r["contact"] or "Unknown supplier"].append(r)
    items = [
        _item(min(r["date"] for r in rs), f"{contact} · {len(rs)} invoice{'s' * (len(rs) > 1)}", sum(r["open"] for r in rs), rs)
        for contact, rs in sorted(by_contact.items(), key=lambda kv: -sum(r["open"] for r in kv[1]))
    ]
    return [
        _check(
            "invoice-old-open",
            "action",
            f"{len(rows)} supplier invoice{'s' * (len(rows) > 1)} still open after {OLD_AFTER_DAYS} days",
            "These are usually paid already (privately, by card or direct debit) but not linked to the payment. "
            "Check how each was paid and tell your accountant. Invoices in a foreign currency booked as euro "
            "also end up here.",
            sum(r["open"] for r in rows),
            items,
            _mail(
                f"Still open after {OLD_AFTER_DAYS} days but paid, could you link the payments:",
                [(_ref({**r, "amount": r["open"]}), r["open"]) for r in sorted(rows, key=lambda r: -r["open"])],
            ),
        )
    ]


def open_credit_notes(invoice_rows: list[dict]) -> list[dict]:
    rows = [r for r in invoice_rows if r["kind"] == "purchase" and r["status"] != "paid" and r["open"] < 0]
    if not rows:
        return []
    return [
        _check(
            "invoice-credit-notes",
            "info",
            f"{len(rows)} credit note{'s' * (len(rows) > 1)} not offset yet",
            "A credit note should be set off against an invoice or a refund. If it stays open, both sides look unpaid.",
            sum(r["open"] for r in rows),
            [_item(r["date"], f"{r['contact']} · {r['description']}", r["open"], [r]) for r in rows],
            _mail("Credit notes to offset:", [(_ref({**r, "amount": r["open"]}), r["open"]) for r in rows]),
        )
    ]


PENDING_MAIL_DAYS = 21


def pending_documents(invoice_rows: list[dict], today: date | None = None) -> list[dict]:
    rows = [r for r in invoice_rows if r["status"] == "pending"]
    if not rows:
        return []
    cutoff = ((today or date.today()) - timedelta(days=PENDING_MAIL_DAYS)).isoformat()
    old = [r for r in rows if r["date"] and r["date"] < cutoff]
    return [
        _check(
            "documents-pending",
            "info",
            f"{len(rows)} document{'s' * (len(rows) > 1)} not booked yet",
            "Uploaded but not processed by your accountant yet. Nothing to do unless this stays for weeks.",
            sum(r["amount"] for r in rows),
            [_item(r["date"], r["contact"] or r["reference"] or "Unknown", r["amount"], [r]) for r in rows],
            _mail(
                f"Not booked after {PENDING_MAIL_DAYS} days:", [(_ref(r), r["amount"]) for r in old]
            ) if old else None,
        )
    ]


# -- balances ---------------------------------------------------------------
# (code prefix, sign that is unusual, level, title, explanation). Amounts:
# debit positive, credit negative.
BALANCE_RULES = [
    ("4999", "any", "action", "Booked to “unknown account”",
     "Amounts your accountant couldn't place yet. They should end up at 0."),
    ("4400", "debit", "action", "Suppliers owe you money",
     "The supplier account is in your favour. Usually a payment was linked to the wrong supplier "
     "or an invoice in a foreign currency was booked as euro."),
    ("4000", "credit", "action", "Customers paid more than invoiced",
     "A customer payment isn't linked to the right sales invoice."),
    ("4550", "credit", "info", "Net salary booked but not paid out",
     "Payslips were booked for this amount but it wasn't transferred to you. "
     "If you don't want this salary, ask to cancel the payslips."),
    ("4550", "debit", "action", "Salary paid without a payslip",
     "The company paid you more net salary than the payslips cover. Ask your accountant to add the "
     "missing payslip, or to treat the difference as a repayment of your current account."),
    ("4530", "credit", "info", "Withholding tax on salary still to pay",
     "Bedrijfsvoorheffing booked on payslips but not paid to the tax office yet."),
    ("4535", "credit", "info", "Dividend tax still to pay",
     "Roerende voorheffing booked but not paid to the tax office yet."),
    ("4700", "credit", "info", "Dividend still to pay to you",
     "Declared dividend that the company hasn't transferred to you yet."),
]


def balance_checks(balances: list[dict], on: date | None = None) -> list[dict]:
    totals: dict[str, float] = defaultdict(float)
    accounts: dict[str, list[str]] = defaultdict(list)
    prefixes = {rule[0] for rule in BALANCE_RULES}  # a prefix may have a rule per side
    for row in balances:
        code = row["code"]
        for prefix in prefixes:
            if code.startswith(prefix):
                totals[prefix] += row["amount"]
                if abs(row["amount"]) >= 0.01:
                    accounts[prefix].append(f"{code} {row['name']}".strip())
    out = []
    for prefix, sign, level, title, text in BALANCE_RULES:
        value = round(totals.get(prefix, 0.0), 2)
        flagged = abs(value) >= 0.01 if sign == "any" else (value >= 0.01 if sign == "debit" else value <= -0.01)
        if flagged:
            cid = f"balance-{prefix}" if sign == "any" else f"balance-{prefix}-{sign}"
            side = "debit" if value > 0 else "credit"
            when = f" on {day(on.isoformat())}" if on else ""
            mail = _mail(
                f"{title}:", [(f"{', '.join(accounts[prefix]) or prefix}: {eur(abs(value))} {side}{when}", abs(value))]
            ) if level == "action" else None
            out.append(_check(cid, level, title, text, abs(value), None, mail))
    return out


# -- all --------------------------------------------------------------------
# A refund usually arrives within three months of the return's due date.
REFUND_AFTER_DAYS = 90


def vat_checks(quarters: list[dict], today: date) -> list[dict]:
    """From app/vat.py's quarters: VAT not paid by its due date, returns not filed in time,
    refunds that are late, and receipts not booked yet that would lower a quarter's VAT."""
    t = today.isoformat()
    out = []
    unpaid = [q for q in quarters if q["amount"] <= -0.01 and not q["settled"] and q["due"] < t]
    if unpaid:
        total = sum(-q["amount"] for q in unpaid)
        out.append(_check(
            "vat-unpaid",
            "action",
            f"VAT not paid: {', '.join(q['label'] for q in unpaid)}",
            "No payment of this VAT shows up in the bank after its due date. Pay it, or if it is paid "
            "already, ask your accountant to link the payment.",
            total,
            [_item(q["due"], f"VAT {q['label']} · due {day(q['due'])}", -q["amount"]) for q in unpaid],
            _mail("VAT I cannot find a payment for, could you check:",
                  [(f"VAT {q['label']}, due {day(q['due'])}", -q["amount"]) for q in unpaid]),
        ))
    unfiled = [q for q in quarters if q["status"] == "to file" and q["due"] < t]
    if unfiled:
        out.append(_check(
            "vat-unfiled",
            "action",
            f"VAT return not booked: {', '.join(q['label'] for q in unfiled)}",
            "The due date has passed, but the books hold no VAT return for this quarter yet. "
            "The figure is an estimate from the bookings.",
            None,
            [_item(q["due"], f"VAT {q['label']} · due {day(q['due'])}", abs(q["amount"])) for q in unfiled],
            _mail("Could you confirm these VAT returns are filed, and book them:",
                  [(f"VAT {q['label']}, due {day(q['due'])}", abs(q["amount"])) for q in unfiled]),
        ))
    late = (today - timedelta(days=REFUND_AFTER_DAYS)).isoformat()
    refunds = [q for q in quarters if q["amount"] >= 0.01 and not q["settled"] and q["status"] == "filed" and q["due"] < late]
    if refunds:
        out.append(_check(
            "vat-refund",
            "info",
            f"VAT refund not received: {', '.join(q['label'] for q in refunds)}",
            f"More than {REFUND_AFTER_DAYS} days after the due date, no refund shows up in the bank.",
            sum(q["amount"] for q in refunds),
            [_item(q["due"], f"VAT {q['label']} · comes back to you", q["amount"]) for q in refunds],
        ))
    lower = [q for q in quarters if q["status"] != "filed" and q["unbooked"]["count"]]
    if lower:
        n = sum(q["unbooked"]["count"] for q in lower)
        out.append(_check(
            "vat-unbooked",
            "info",
            f"{n} receipt{'s' * (n > 1)} not booked yet would lower your VAT",
            "Their VAT is not in the quarter's figure yet. Book them before the return is filed.",
            sum(q["unbooked"]["vat"] for q in lower),
            [_item(q["end"], f"VAT {q['label']} · {q['unbooked']['count']} receipt{'s' * (q['unbooked']['count'] > 1)} "
                   f"({eur(q['unbooked']['total'])})", q["unbooked"]["vat"]) for q in lower],
        ))
    return out


def run_all(
    bank_rows: list[dict],
    invoice_rows: list[dict],
    balances: list[dict],
    today: date,
    on: date | None = None,
    vat_quarters: list[dict] = (),
) -> list[dict]:
    unmatched = unmatched_bank_lines(bank_rows, invoice_rows)
    balances_found = balance_checks(balances, on)
    if unmatched:
        # The "unknown account" balance usually is just these bank lines again.
        bank_total = abs(sum(c["amount"] or 0 for c in unmatched))
        balances_found = [
            c for c in balances_found if not (c["id"] == "balance-4999" and abs(c["amount"] - bank_total) < 0.01)
        ]
    found = (
        missing_standing_orders(bank_rows)
        + unmatched
        + duplicate_invoices(invoice_rows)
        + old_unpaid_invoices(invoice_rows, today)
        + balances_found
        + open_credit_notes(invoice_rows)
        + pending_documents(invoice_rows, today)
        + vat_checks(list(vat_quarters), today)
    )
    return sorted(found, key=lambda c: c["level"] != "action")
