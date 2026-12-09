"""Automatic bookkeeping checks: things that look wrong or still need action.

Pure functions over data the app already loads (bank lines, invoices and
balances), so they are easy to test. Every check returns the same shape:

    {"id", "owner", "kind", "source", "title", "text", "amount", "items": [...],
     "mailLine", "answers", "ai"}

`owner` says who acts, which is how the page groups them:
- "you": only the director can do it (pay, decide, explain). `answers` are the replies the page
  offers ("Paid already", "Ask to book as a debt"); an answered item becomes a point for the
  accountant, under the answer's own `line`.
- "accountant": a booking to fix. Its items are the points of the mail, under `mailLine`.
- "info": good to know, nothing to do.

`kind` is "fix" (the rules are sure) or "question" (AI suspects it: worth asking, may be wrong).
Every item has a `key` that stays the same while the problem lasts, so the page can remember that
it was mailed or answered (app/connections.py); a fixed problem simply stops showing up.
"""

from __future__ import annotations

import hashlib
import html
import re
from collections import Counter, defaultdict
from datetime import date, timedelta

from .reports import short_description

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
STANDING_ORDER = "doorlopende opdracht"
OLD_AFTER_DAYS = 60


OWNERS = ("you", "accountant", "info")


def _check(cid: str, owner: str, title: str, text: str, amount: float | None = None, items=None, *,
           mail_line: str | None = None, answers=(), ai: str | None = None, kind: str = "fix",
           source: str = "rule") -> dict:
    return {
        "id": cid,
        "owner": owner,
        "kind": kind,
        "source": source,
        "title": title,
        "text": text,
        "amount": None if amount is None else round(amount, 2),
        "items": items or [],
        # The heading of this check's points in the mail to the accountant (one bullet per item).
        "mailLine": mail_line,
        "answers": list(answers),
        # Which AI help the page offers on this check: "bank" (what is it?), "duplicates" (same document?).
        "ai": ai,
    }


def answer(aid: str, label: str, line: str, *, note: bool = False) -> dict:
    """A reply to a check for you. `line` heads the answered items in the mail; with `note`,
    the reply is the director's own words (what a bank line is), added after the item."""
    return {"id": aid, "label": label, "line": line, "note": note}


def key(cid: str, *parts) -> str:
    """The same while the problem lasts: built from what identifies it, not from amounts that move."""
    return hashlib.sha1("|".join([cid, *map(str, parts)]).encode()).hexdigest()[:12]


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


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'s' * (n != 1)}"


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


def _month(d: str) -> int:
    return int(d[5:7])


def _item(k: str, d: str, text: str, amount: float | None, docs: list[dict] = (), *, mail: str | None = None,
          copies: bool = False) -> dict:
    item = {"key": k, "date": d, "text": text, "amount": None if amount is None else round(amount, 2), "mail": mail}
    # The invoices behind the item, to show in the page's drawer: copies of one invoice (a duplicate)
    # side by side to compare, different invoices one after another.
    shown = [{k: r.get(k) for k in ("file", "kind", "contact", "reference", "date", "amount")} for r in docs if r.get("file")]
    if shown:
        item["docs"] = shown
        if copies and len(shown) > 1:
            item["compare"] = True
    return item


def _payable(item: dict, r: dict) -> dict:
    """An item about one supplier invoice that is still to pay: the page asks how it was paid."""
    if r.get("id") and r["kind"] == "purchase" and r["amount"] > 0:
        item["invoice"] = {k: r.get(k) for k in ("id", "file", "date", "amount", "open", "status", "contact", "reference")}
    return item


def _doc_key(cid: str, r: dict) -> str:
    return key(cid, r.get("id") or f"{r.get('contact')}|{r.get('reference')}|{r.get('date')}|{r.get('amount')}")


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
    for name, rows in sorted(groups.items()):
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
            if id(r) not in ids and name.lower() in r["summary"].lower() and (r["amount"] > 0) == (monthly > 0)
        )
        covered = min(len(gaps), round(abs(catch_up) / abs(monthly)))
        left = gaps[covered:]
        if not left:
            continue
        names = ", ".join(MONTHS[m - 1] for m in left)
        cid = f"standing-{name.lower()}"
        year = rows[0]["date"][:4]
        out.append(
            _check(
                cid,
                "you",
                f"Monthly “{name.title()}” payment missing for {len(left)} month{'s' * (len(left) > 1)}",
                f"The standing order did not run in {names}, probably because the "
                "account was short of money. Pay the missing months in one transfer that mentions "
                f"“{name.lower()}” (this disappears once the bank shows it), or ask your accountant "
                "to book them as a debt.",
                abs(monthly) * len(left),
                [_item(key(cid, year, m), f"{year}-{m:02d}-01", f"{name.title()} {MONTHS[m - 1]} not paid", monthly,
                       mail=f"{name.title()} {MONTHS[m - 1]} {year} ({eur(abs(monthly))})") for m in left],
                answers=[answer("debt", "Ask to book as a debt",
                                "Standing order months that did not run, could you book them as a debt:")],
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
    found, missing, accounts = [], [], set()
    for r in rows:
        doc = _document_for(r, invoice_rows or [])
        line_id = r.get("id") or f"{r['date']}|{r['amount']}|{r['summary']}"
        if doc:
            label = doc["contact"] or doc["reference"] or "a document"
            item = _item(key("bank-doc", line_id), r["date"],
                         f"Probably {label} (document of {doc['date']}) · {r['summary']}", r["amount"], [doc])
            if r.get("id"):
                item["line"] = f"bank:{r['id']}"
                item["upload"] = r["amount"] < 0
                item["suggested"] = True  # "That's the one" confirms its document
            found.append(item)
        else:
            accounts |= {f"{a['code']} {a['name']}".strip() for a in r.get("bookedTo") or []}
            item = _item(key("bank", line_id), r["date"], r["summary"], r["amount"],
                         mail=f"{short_day(r['date'])} {eur(r['amount'])} {r['summary'].split(' · ')[-1]}")
            if r.get("id"):
                item["bank"] = r["id"]  # what the AI's suggestions refer to
                item["line"] = f"bank:{r['id']}"  # what an invoice uploaded for it is matched to
                item["upload"] = r["amount"] < 0  # money out: an invoice or receipt can explain it
            missing.append(item)
    out = []
    if missing:
        where = ", ".join(sorted(accounts)) or "an unknown account"
        out.append(
            _check(
                "bank-unmatched",
                "you",
                f"{len(missing)} bank line{'s' * (len(missing) > 1)} nobody knows",
                "Your accountant doesn't know what these payments are for. Upload the receipt, or say what "
                "each one is: your answer goes into the mail to your accountant.",
                sum(i["amount"] for i in missing),
                missing,
                answers=[
                    answer("explain", "Say what it is", f"Bank lines on {where}, this is what they are:", note=True),
                    answer("ask", "I don't know either", f"Bank lines on {where} I don't recognise, could you find out what they are:"),
                ],
                ai="bank",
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
    items = []
    for rows in dupes:
        refs = {_norm_ref(r.get("reference")) for r in rows}
        same_ref = len(refs) == 1 and "" not in refs
        notes = [
            "same invoice number" if same_ref else "different invoice numbers",
            "all booked" if rows in booked else "not all booked",
        ]
        ref_text = " / ".join(r.get("reference") or "no reference" for r in rows)
        refs_mail = " / ".join(dict.fromkeys(r.get("reference") or "" for r in rows)).strip(" /")
        group_key = key("dup", *sorted(r.get("id") or f"{r.get('reference')}" for r in rows),
                        rows[0]["contact"], rows[0]["date"], rows[0]["amount"])
        items.append(_item(group_key, rows[0]["date"],
                           f"{rows[0]['contact']} · {len(rows)}× · {', '.join(notes)} · {ref_text}",
                           rows[0]["amount"], rows, copies=True, mail=_ref({**rows[0], "reference": refs_mail})))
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
    return [_check("invoice-duplicates", "accountant", title, text, amount, items,
                   mail_line="In twice, could you remove one copy:", ai="duplicates")]


def _first_word(name: str | None) -> str:
    words = re.findall(r"[a-z0-9]+", (name or "").lower())
    return words[0] if words and len(words[0]) >= 4 else ""


def _same_supplier(a: str | None, b: str | None) -> bool:
    """The same name, or names that share their first word ("Xerius Sociaal Verzekeringsfonds" and
    "Xerius Ondernemingsloket"): one company often invoices under several names."""
    if (a or "").strip().lower() == (b or "").strip().lower() != "":
        return True
    return _first_word(a) != "" and _first_word(a) == _first_word(b)


def credit_note_pairs(invoice_rows: list[dict]) -> list[tuple[dict, dict]]:
    """Open purchase invoices with an open credit note of the same supplier for the same amount:
    the credit note cancels the invoice, but nobody linked them, so both still look open.

    Each document is used once. The same name goes before a shared first word, then the credit
    note dated closest to the invoice.
    """
    invoices = [r for r in invoice_rows if r["kind"] == "purchase" and r["status"] in ("open", "overdue", "partial")
                and r["open"] > 0]
    credits = [r for r in invoice_rows if r["kind"] == "purchase" and r["status"] != "paid" and r["open"] < 0]
    pairs, used = [], set()
    for inv in sorted(invoices, key=lambda r: r["date"]):
        fits = [c for c in credits if id(c) not in used and abs(c["open"] + inv["open"]) < 0.005
                and _same_supplier(inv["contact"], c["contact"])]
        if not fits:
            continue
        same_name = (inv["contact"] or "").strip().lower()
        best = min(fits, key=lambda c: ((c["contact"] or "").strip().lower() != same_name,
                                        abs((date.fromisoformat(c["date"]) - date.fromisoformat(inv["date"])).days)
                                        if c["date"] and inv["date"] else 0))
        used.add(id(best))
        pairs.append((inv, best))
    return pairs


def paired_credit_notes(pairs: list[tuple[dict, dict]]) -> list[dict]:
    if not pairs:
        return []
    n = len(pairs)
    items = [
        _item(key("credit-pair", _doc_key("i", inv), _doc_key("c", cn)), cn["date"],
              f"{cn['contact'] or 'Credit note'} {cn.get('reference') or ''} ({day(cn['date'])}) cancels "
              f"{inv['contact'] or 'invoice'} {inv.get('reference') or ''} ({day(inv['date'])})".replace("  ", " "),
              inv["open"], [inv, cn], mail=f"credit note {_ref({**cn, 'amount': cn['open']})} cancels invoice {_ref({**inv, 'amount': inv['open']})}")
        for inv, cn in pairs
    ]
    return [_check(
        "invoice-credit-pairs",
        "accountant",
        f"{n} credit note{'s' * (n > 1)} cancel{'s' * (n == 1)} an open invoice",
        "A credit note of the same supplier for the same amount cancels each of these invoices, but they "
        "aren't linked, so the invoice looks unpaid and the credit note not offset. Ask your accountant to "
        "link them: both then close.",
        sum(inv["open"] for inv, _ in pairs),
        items,
        mail_line="Credit notes that cancel an invoice, could you link them to each other:",
    )]


def old_unpaid_invoices(invoice_rows: list[dict], today: date, searched: bool = False) -> list[dict]:
    """Purchase invoices still open long after their date: usually paid but not linked.

    With `searched`, the books were already searched for their payment (open_with_payment) and
    none was found: then only the director knows how it was paid.
    """
    cutoff = (today - timedelta(days=OLD_AFTER_DAYS)).isoformat()
    rows = [
        r
        for r in invoice_rows
        if r["kind"] == "purchase" and r["status"] in ("open", "overdue", "partial") and r["open"] > 0 and r["date"] < cutoff
    ]
    if not rows:
        return []
    items = [
        _payable(_item(_doc_key("old-open", r), r["date"], " · ".join(x for x in (r["contact"] or "Unknown supplier", r.get("reference")) if x),
                       r["open"], [r], mail=_ref({**r, "amount": r["open"]})), r)
        for r in sorted(rows, key=lambda r: -r["open"])
    ]
    total = sum(r["open"] for r in rows)
    n = len(rows)
    if searched:
        return [_check(
            "invoice-old-open",
            "you",
            f"{plural(n, 'supplier invoice')} open after {OLD_AFTER_DAYS} days, no payment in the books",
            "No payment of these amounts shows up in the books. Say how you paid each one (a bank payment, "
            "privately, the company cash or credit card): your accountant then books it. If it isn't paid yet, pay it.",
            total,
            items,
            answers=[
                answer("ask", "I don't know", "Invoices I can't find a payment for, could you check:"),
            ],
        )]
    return [
        _check(
            "invoice-old-open",
            "accountant",
            f"{len(rows)} supplier invoice{'s' * (len(rows) > 1)} still open after {OLD_AFTER_DAYS} days",
            "These are usually paid already (privately, by card or direct debit) but not linked to the payment. "
            "Check how each was paid and tell your accountant. Invoices in a foreign currency booked as euro "
            "also end up here.",
            sum(r["open"] for r in rows),
            items,
            mail_line=f"Still open after {OLD_AFTER_DAYS} days but paid, could you link the payments:",
        )
    ]


def open_credit_notes(invoice_rows: list[dict]) -> list[dict]:
    rows = [r for r in invoice_rows if r["kind"] == "purchase" and r["status"] != "paid" and r["open"] < 0]
    if not rows:
        return []
    return [
        _check(
            "invoice-credit-notes",
            "accountant",
            f"{len(rows)} credit note{'s' * (len(rows) > 1)} not offset yet",
            "A credit note should be set off against an invoice or a refund. If it stays open, both sides look unpaid.",
            sum(r["open"] for r in rows),
            [_item(_doc_key("credit", r), r["date"], f"{r['contact']} · {r['description']}", r["open"], [r],
                   mail=_ref({**r, "amount": r["open"]})) for r in rows],
            mail_line="Credit notes to offset:",
        )
    ]


PENDING_MAIL_DAYS = 21


def pending_documents(invoice_rows: list[dict], today: date | None = None) -> list[dict]:
    """Uploaded, not booked: fresh ones are just in the queue; after three weeks, worth a mail."""
    rows = [r for r in invoice_rows if r["status"] == "pending"]
    if not rows:
        return []
    cutoff = ((today or date.today()) - timedelta(days=PENDING_MAIL_DAYS)).isoformat()
    old = [r for r in rows if r["date"] and r["date"] < cutoff]
    new = [r for r in rows if r not in old]

    def items(rs):
        return [_payable(_item(_doc_key("pending", r), r["date"], r["contact"] or r["reference"] or "Unknown", r["amount"], [r],
                      mail=_ref(r)), r) for r in rs]

    out = []
    if old:
        out.append(_check(
            "documents-pending-old",
            "accountant",
            f"{len(old)} document{'s' * (len(old) > 1)} not booked after {PENDING_MAIL_DAYS} days",
            "Uploaded weeks ago but still not processed. Ask your accountant whether something is missing.",
            sum(r["amount"] for r in old),
            items(old),
            mail_line=f"Not booked after {PENDING_MAIL_DAYS} days:",
        ))
    if new:
        out.append(_check(
            "documents-pending",
            "info",
            f"{len(new)} document{'s' * (len(new) > 1)} not booked yet",
            "Uploaded but not processed by your accountant yet. Nothing to do unless this stays for weeks.",
            sum(r["amount"] for r in new),
            items(new),
        ))
    return out


# -- balances ---------------------------------------------------------------
# (code prefix, sign that is unusual, owner, title, explanation, answers). Amounts: debit positive,
# credit negative.
BALANCE_RULES = [
    ("4999", "any", "accountant", "Booked to “unknown account”",
     "Amounts your accountant couldn't place yet. They should end up at 0.", ()),
    ("4400", "debit", "accountant", "Suppliers owe you money",
     "The supplier account is in your favour. Usually a payment was linked to the wrong supplier "
     "or an invoice in a foreign currency was booked as euro.", ()),
    ("4000", "credit", "accountant", "Customers paid more than invoiced",
     "A customer payment isn't linked to the right sales invoice.", ()),
    ("4550", "credit", "you", "Net salary booked but not paid out",
     "Payslips were booked for this amount but it wasn't transferred to you. Pay it out, "
     "or if you don't want this salary, ask your accountant to cancel the payslips.",
     (answer("cancel", "Cancel the payslips", "Net salary I won't take, could you cancel the payslips:"),)),
    ("4550", "debit", "accountant", "Salary paid without a payslip",
     "The company paid you more net salary than the payslips cover. Ask your accountant to add the "
     "missing payslip, or to treat the difference as a repayment of your current account.", ()),
    ("4530", "credit", "info", "Withholding tax on salary still to pay",
     "Bedrijfsvoorheffing booked on payslips but not paid to the tax office yet.", ()),
    ("4535", "credit", "info", "Dividend tax still to pay",
     "Roerende voorheffing booked but not paid to the tax office yet.", ()),
    ("4700", "credit", "info", "Dividend still to pay to you",
     "Declared dividend that the company hasn't transferred to you yet.", ()),
]


def balance_checks(balances: list[dict], on: date | None = None, skip: tuple[str, ...] = ()) -> list[dict]:
    """One point per unusual account total. `skip`: prefixes a line-by-line check explains instead."""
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
    for prefix, sign, owner, title, text, answers in BALANCE_RULES:
        if prefix in skip:
            continue
        value = round(totals.get(prefix, 0.0), 2)
        flagged = abs(value) >= 0.01 if sign == "any" else (value >= 0.01 if sign == "debit" else value <= -0.01)
        if flagged:
            cid = f"balance-{prefix}" if sign == "any" else f"balance-{prefix}-{sign}"
            side = "debit" if value > 0 else "credit"
            when = f" on {day(on.isoformat())}" if on else ""
            where = ", ".join(accounts[prefix]) or prefix
            # One item: the balance. Its key holds the year, not the amount, so a mailed balance stays
            # mailed while it moves.
            item = _item(key(cid, on.year if on else ""), on.isoformat() if on else "", f"{where} · {side}", abs(value),
                         mail=f"{where}: {eur(abs(value))} {side}{when}")
            out.append(_check(cid, owner, title, text, abs(value), [item], mail_line=f"{title}:", answers=answers))
    return out


# -- the books, line by line -----------------------------------------------------------------
# The balance rules above only see a total per account. With the bookings since the company's
# start (`history`), the same problems become concrete: which supplier, which payment, which month.
# A line with a document is an invoice, credit note or payslip; one without is a payment (or a
# manual booking).
PAYMENT_DAYS_BEFORE = 7  # a payment a few days before the invoice date still counts
PAYMENT_DAYS_AFTER = 365
MIN_AMOUNT = 0.5  # rounding left on an account is not worth a mail


def _who(line: dict) -> str:
    return html.unescape((line.get("contact") or "").strip()) or "Unknown"


def _days_between(a: str, b: str) -> int:
    return (date.fromisoformat(b[:10]) - date.fromisoformat(a[:10])).days


def match_payments(lines: list[dict], invoice_rows: list[dict], kind: str) -> tuple[list[tuple[dict, dict]], set[int]]:
    """Open invoices that a payment in the books pays, though nobody linked the two; and every
    payment an invoice took (by `id`), so it isn't counted as a payment without an invoice.

    `lines` are the booking lines on the supplier (44) or customer (40) accounts. Paid invoices take
    their payment first (on or after their date, nearest first), so a monthly payment of the same
    amount is not handed to an older open invoice. A payment of the same supplier name comes before
    one under a name that only shares its first word.
    """
    sign = 1 if kind == "purchase" else -1  # suppliers are paid with debits, customers pay credits
    payments = [l for l in lines if not l.get("document") and l["amount"] * sign > 0]
    is_open = lambda r: r["status"] in ("open", "overdue", "partial")  # noqa: E731
    # Paid invoices claim their payment first; open ones get what is left.
    docs = sorted((r for r in invoice_rows if r["kind"] == kind and r["date"] and r["amount"] > 0),
                  key=lambda r: (is_open(r), r["date"]))
    used: set[int] = set()
    out = []
    for r in docs:
        if r["status"] == "pending":
            continue
        owed = r["open"] if is_open(r) else r["amount"]
        fits = [p for p in payments if id(p) not in used and abs(abs(p["amount"]) - owed) < 0.005
                and -PAYMENT_DAYS_BEFORE <= _days_between(r["date"], p["date"]) <= PAYMENT_DAYS_AFTER
                and _same_supplier(_who(p), r["contact"])]
        if not fits:
            continue
        name = (r["contact"] or "").strip().lower()
        best = min(fits, key=lambda p: (_who(p).lower() != name, abs(_days_between(r["date"], p["date"]))))
        used.add(id(best))
        if is_open(r) and r["open"] > 0:
            out.append((r, best))
    return out, used


def _payment_text(p: dict) -> str:
    return f"{short_day(p['date'])} {eur(abs(p['amount']))}"


def _refunded(lines: list[dict]) -> set[int]:
    """Payments that came back (the same amount from the same name, later): both cancel out."""
    out: set[int] = set()
    by_name: dict[str, list[dict]] = defaultdict(list)
    for l in lines:
        if not l.get("document"):
            by_name[_who(l)].append(l)
    for rows in by_name.values():
        for a in rows:
            if id(a) in out:
                continue
            b = next((b for b in rows if id(b) not in out and b is not a and abs(a["amount"] + b["amount"]) < 0.005
                      and abs(_days_between(a["date"], b["date"])) <= 60), None)
            if b:
                out |= {id(a), id(b)}
    return out


def contact_checks(lines: list[dict], invoice_rows: list[dict], kind: str,
                   matched: list[tuple[dict, dict]], pairs: list[tuple[dict, dict]] = (),
                   taken: set[int] = frozenset()) -> tuple[list[dict], set[int]]:
    """Suppliers (or customers) whose account is on the wrong side, explained one by one:

    1. payments booked under another name of the same company than its invoices (Tesla Polska and
       TESLA POLAND Sp. z o.o.): for the accountant, to link;
    2. a payment for exactly an open invoice of another supplier (paid LRS Insurance, booked on
       Apidura): for the accountant, to move;
    3. what is left: payments with no invoice in the books: for you, to upload the invoice or say
       what it was.

    Also returns the open invoices these points cover (by `id`), for no other check to show.

    Matched payments and credit-note pairs are already explained elsewhere and left out, and so are
    payments an invoice took (`taken`), payments that came back, and payments whose document is
    uploaded but not booked yet (the "documents not booked yet" check has those).
    """
    sign = 1 if kind == "purchase" else -1
    party, parties = ("supplier", "suppliers") if kind == "purchase" else ("customer", "customers")
    explained = {id(p) for _, p in matched} | set(taken) | _refunded(lines)
    explained_docs: set[int] = set()  # open invoices a point here covers
    waiting = [r for r in invoice_rows if r["kind"] == kind and r["status"] == "pending"]
    balance: dict[str, float] = defaultdict(float)
    for l in lines:
        balance[_who(l)] += l["amount"] * sign  # > 0: paid more than invoiced
    # What other checks already explain: a payment for an invoice of another name, a credit note
    # that cancels an invoice of another name.
    for r, p in matched:
        if _who(p).lower() != (r["contact"] or "").strip().lower():
            balance[_who(p)] -= abs(p["amount"])
            balance[html.unescape(r["contact"] or "Unknown")] += r["open"]
    for inv, cn in pairs:
        if (cn["contact"] or "").strip().lower() != (inv["contact"] or "").strip().lower():
            balance[html.unescape(cn["contact"] or "Unknown")] -= abs(cn["open"])
            balance[html.unescape(inv["contact"] or "Unknown")] += inv["open"]
    ahead = {k: v for k, v in balance.items() if v >= MIN_AMOUNT}
    behind = {k: -v for k, v in balance.items() if v <= -MIN_AMOUNT}
    open_docs = [r for r in invoice_rows if r["kind"] == kind and r["status"] in ("open", "overdue", "partial")
                 and r["open"] > 0 and not any(r is m for m, _ in matched) and not any(r is i for i, _ in pairs)]

    twins, moved, missing = [], [], []
    twin_names: set[str] = set()
    # One company under several names: the names its payments sit under, per name its invoices sit under.
    for twin in sorted(behind, key=lambda k: -behind[k]):
        names = [n for n in sorted(ahead, key=lambda k: -ahead[k])
                 if n != twin and ahead[n] >= MIN_AMOUNT and _same_supplier(n, twin)]
        if not names:
            continue
        paid = sum(ahead[n] for n in names)
        named = ", ".join(f"“{n}” ({eur(ahead[n])})" for n in names)
        twins.append(_item(key(f"twin-{kind}", twin.lower(), *sorted(n.lower() for n in names)), "",
                           f"{twin}: {eur(behind[twin])} open · paid under {', '.join(names)}: {eur(paid)}",
                           min(paid, behind[twin]),
                           mail=f"open invoices under “{twin}” ({eur(behind[twin])}), payments under {named}: "
                                f"one {party}, could you link them"))
        for n in names:
            ahead[n] = 0.0
        twin_names.add(twin.lower())
    for name in sorted(ahead, key=lambda k: -ahead[k]):
        if ahead[name] < MIN_AMOUNT:
            continue
        # The payments that make up what is left, newest first.
        pays = sorted((l for l in lines if _who(l) == name and not l.get("document") and l["amount"] * sign > 0
                       and id(l) not in explained), key=lambda l: l["date"], reverse=True)
        left, shown = ahead[name], []
        for p in pays:
            if left < MIN_AMOUNT:
                break
            other = next((r for r in open_docs if abs(r["open"] - abs(p["amount"])) < 0.005
                          and -PAYMENT_DAYS_BEFORE <= _days_between(r["date"], p["date"]) <= PAYMENT_DAYS_AFTER), None)
            if other:
                open_docs.remove(other)
                explained_docs.add(id(other))
                moved.append(_item(_doc_key(f"moved-{kind}", other) + key("p", p["date"], p["amount"]), p["date"],
                                   f"{_payment_text(p)} booked on {name} · pays {other['contact']} "
                                   f"{other.get('reference') or ''} ({day(other['date'])})", abs(p["amount"]), [other],
                                   mail=f"the payment of {_payment_text(p)} booked on “{name}” pays "
                                        f"{_ref({**other, 'amount': other['open']})}: could you move it there"))
            elif any(abs(r["amount"] - abs(p["amount"])) < 0.005 and _same_supplier(r["contact"], name) for r in waiting):
                pass  # its document is uploaded, waiting to be booked
            else:
                shown.append(p)
            left -= abs(p["amount"])
        if shown:
            total = sum(abs(p["amount"]) for p in shown)
            listed = ", ".join(_payment_text(p) for p in shown[:4]) + (f" and {len(shown) - 4} more" if len(shown) > 4 else "")
            item = _item(key(f"no-invoice-{kind}", name.lower(), shown[0]["date"]), shown[0]["date"],
                         f"{name} · {plural(len(shown), 'payment')}: {listed}", total, mail=f"{name}: {listed}")
            if kind == "purchase":
                item["line"], item["upload"] = item["key"], True
            missing.append(item)

    out = []
    if twins:
        out.append(_check(
            f"{kind}-twins", "accountant",
            f"{plural(len(twins), party)} with payments and invoices under two names",
            f"Each row is one {party} known under two names: the payments sit under one, the invoices under the "
            "other, so the invoices look unpaid and the payments look like money owed to you.",
            sum(i["amount"] for i in twins), twins,
            mail_line=f"These {parties} have payments and invoices under different names:",
        ))
    if moved:
        out.append(_check(
            f"{kind}-moved", "accountant",
            f"{plural(len(moved), 'payment')} booked on the wrong {party}",
            f"Each payment has exactly the amount of an open invoice of another {party}, but is booked on a "
            f"{party} it doesn't fit.",
            sum(i["amount"] for i in moved), moved,
            mail_line=f"Payments booked on the wrong {party}:",
        ))
    if missing:
        if kind == "purchase":
            title = f"{plural(len(missing), 'supplier')} paid without an invoice in the books"
            text = ("These payments to suppliers have no invoice or receipt in the books. Upload it, or say what "
                    "it was: your answer goes to your accountant.")
            line = "Payments to suppliers without an invoice, this is what they are:"
            ask = "Payments to suppliers I can't find an invoice for, could you check:"
        else:
            title = f"{plural(len(missing), 'customer')} paid more than invoiced"
            text = ("These customers paid without a sales invoice in the books for it. Say what it was: "
                    "your answer goes to your accountant.")
            line = "Customer payments without an invoice, this is what they are:"
            ask = "Customer payments I can't find an invoice for, could you check:"
        out.append(_check(
            f"{kind}-no-invoice", "you", title, text, sum(i["amount"] for i in missing), missing,
            answers=[answer("explain", "Say what it is", line, note=True), answer("ask", "I don't know either", ask)],
        ))
    # The open invoices these points cover: a payment moved to them, or their name's twin.
    explained_docs |= {id(r) for r in invoice_rows if r["kind"] == kind
                       and html.unescape(r["contact"] or "").strip().lower() in twin_names}
    return out, explained_docs


SALES_LINK_DAYS = 14  # a customer payment usually gets linked within days


def open_with_payment(matched: list[tuple[dict, dict]], today: date, kind: str) -> list[dict]:
    """Open invoices that a payment in the books pays: link them. Supplier invoices after 60 days
    (the accountant may simply not have got to them), customer invoices after two weeks."""
    cutoff = (today - timedelta(days=OLD_AFTER_DAYS if kind == "purchase" else SALES_LINK_DAYS)).isoformat()
    rows = [(r, p) for r, p in matched if r["kind"] == kind and r["date"] < cutoff]
    if not rows:
        return []
    items = []
    for r, p in sorted(rows, key=lambda rp: -rp[0]["open"]):
        under = "" if _who(p).lower() == (r["contact"] or "").strip().lower() else f", booked under {_who(p)}"
        items.append(_item(_doc_key(f"paid-{kind}", r), r["date"],
                           f"{r['contact']} · {r.get('reference') or ''} · paid {_payment_text(p)}{under}",
                           r["open"], [r], mail=f"{_ref({**r, 'amount': r['open']})}: paid {_payment_text(p)}{under}"))
    party = "supplier invoice" if kind == "purchase" else "customer invoice"
    return [_check(
        f"{kind}-paid-not-linked", "accountant",
        f"{plural(len(items), party)} paid but not linked to the payment",
        "Each invoice is still open, but a payment of exactly its amount is in the books. Ask your accountant to "
        "link them.",
        sum(r["open"] for r, _ in rows), items,
        mail_line="Paid, but the payment isn't linked to the invoice:",
    )]


def unknown_account_lines(lines: list[dict], bank_rows: list[dict]) -> list[dict]:
    """Bookings on the unknown account (499) not cleared yet, other than the bank lines that the bank
    check shows already."""
    groups: dict[tuple, dict] = {}
    for l in lines:
        if not l["account"].startswith("499"):
            continue
        k = ("entry", l["entry"]) if l.get("entry") else (l["date"], l["description"])
        g = groups.setdefault(k, {"date": l["date"], "description": l["description"], "amount": 0.0, "account": l["account"]})
        g["amount"] += l["amount"]
    # Only what is left since the account was last at 0 (a year-end transfer clears it).
    ordered = sorted(groups.values(), key=lambda g: g["date"])
    running, since = 0.0, 0
    for n, g in enumerate(ordered):
        running += g["amount"]
        if abs(running) < 0.005:
            since = n + 1
    shown_bank = {(b["date"], round(abs(b["amount"]), 2)) for b in bank_rows if b["status"] in ("unmatched", "unknown")}
    left = [g for g in ordered[since:] if abs(g["amount"]) >= MIN_AMOUNT
            and (g["date"], round(abs(g["amount"]), 2)) not in shown_bank]
    if not left or abs(sum(g["amount"] for g in left)) < MIN_AMOUNT:
        return []
    items = [_item(key("unknown", g["date"], g["description"], round(g["amount"], 2)), g["date"],
                   short_description(g["description"]) or "No description", g["amount"],
                   mail=f"{short_day(g['date'])} {eur(g['amount'])} {short_description(g['description'])}".strip())
             for g in sorted(left, key=lambda g: g["date"], reverse=True)]
    for i in items:
        i["line"], i["upload"] = i["key"], i["amount"] > 0  # a debit: money paid out
    return [_check(
        "unknown-account", "accountant",
        f"{plural(len(items), 'booking')} on the unknown account",
        "Your accountant parked these on the unknown account (499) and hasn't placed them yet. They should end up at 0.",
        sum(g["amount"] for g in left), items,
        mail_line="Still on the unknown account, could you book them:",
    )]


def salary_months(lines: list[dict], year: int) -> list[dict]:
    """Net salary per month of the year: what the payslips book on 455 against what was paid out."""
    booked: dict[str, float] = defaultdict(float)
    paid: dict[str, float] = defaultdict(float)
    before = 0.0
    for l in lines:
        if not l["account"].startswith("4550"):
            continue
        month = l["date"][:7]
        if l["date"][:4] < str(year):
            before += l["amount"]
        elif l.get("document"):
            booked[month] -= l["amount"]  # payslips: credit, minus their reversals
        else:
            paid[month] += l["amount"]
    out_more, out_less = [], []
    for month in sorted(set(booked) | set(paid)):
        b, p = round(booked[month], 2), round(paid[month], 2)
        if abs(b - p) < MIN_AMOUNT:
            continue
        y, m = int(month[:4]), int(month[5:7])
        label = f"{MONTHS[m - 1]} {y}"
        item = _item(key("salary", month), f"{month}-01", f"{label}: payslip {eur(b)}, paid {eur(p)}", abs(p - b),
                     mail=f"{label}: payslip {eur(b)} net, paid {eur(p)}")
        (out_more if p > b else out_less).append(item)
    if abs(before) >= MIN_AMOUNT:
        item = _item(key("salary-before", year), f"{year}-01-01",
                     f"Before {year}: {eur(abs(before))} {'paid more' if before > 0 else 'not paid out'}", abs(before),
                     mail=f"before {year}: {eur(abs(before))} {'paid more than the payslips' if before > 0 else 'booked but not paid out'}")
        (out_more if before > 0 else out_less).append(item)
    found = []
    if out_more:
        found.append(_check(
            "salary-paid-more", "accountant",
            f"Net salary paid without a payslip in {plural(len(out_more), 'month')}",
            "These months the company transferred more net salary than the payslips book. Ask your accountant to "
            "add or correct the payslip, or to treat the difference as a repayment of your current account.",
            sum(i["amount"] for i in out_more), out_more,
            mail_line="Net salary paid that no payslip covers, could you add the payslip or book it on my current account:",
        ))
    if out_less:
        found.append(_check(
            "salary-not-paid", "you",
            f"Net salary booked but not paid out in {plural(len(out_less), 'month')}",
            "The payslips book this net salary, but it wasn't transferred to you. Pay it out, or if you don't "
            "want this salary, ask your accountant to cancel the payslips.",
            sum(i["amount"] for i in out_less), out_less,
            answers=[answer("cancel", "Cancel the payslip", "Net salary I won't take, could you cancel the payslips:")],
        ))
    return found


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
            "you",
            f"VAT not paid: {', '.join(q['label'] for q in unpaid)}",
            "No payment of this VAT shows up in the bank after its due date. Pay it, or if it is paid "
            "already, say so: your accountant then links the payment.",
            total,
            [_item(key("vat-unpaid", q["label"]), q["due"], f"VAT {q['label']} · due {day(q['due'])}", -q["amount"],
                   mail=f"VAT {q['label']}, due {day(q['due'])} ({eur(-q['amount'])})") for q in unpaid],
            answers=[answer("paid", "Paid already", "VAT I paid already, could you link the payment:")],
        ))
    unfiled = [q for q in quarters if q["status"] == "to file" and q["due"] < t]
    if unfiled:
        out.append(_check(
            "vat-unfiled",
            "accountant",
            f"VAT return not booked: {', '.join(q['label'] for q in unfiled)}",
            "The due date has passed, but the books hold no VAT return for this quarter yet. "
            "The figure is an estimate from the bookings.",
            None,
            [_item(key("vat-unfiled", q["label"]), q["due"], f"VAT {q['label']} · due {day(q['due'])}", abs(q["amount"]),
                   mail=f"VAT {q['label']}, due {day(q['due'])} ({eur(abs(q['amount']))})") for q in unfiled],
            mail_line="Could you confirm these VAT returns are filed, and book them:",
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
            [_item(key("vat-refund", q["label"]), q["due"], f"VAT {q['label']} · comes back to you", q["amount"])
             for q in refunds],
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
            [_item(key("vat-unbooked", q["label"]), q["end"], f"VAT {q['label']} · {q['unbooked']['count']} receipt{'s' * (q['unbooked']['count'] > 1)} "
                   f"({eur(q['unbooked']['total'])})", q["unbooked"]["vat"]) for q in lower],
        ))
    return out


def _standing_month(r: dict, standing: list[dict]) -> bool:
    """An open invoice that is a month a standing order missed (the rent's invoice): that check has it."""
    return any(r["date"][:7] == i["date"][:7] and abs(abs(i["amount"]) - r["open"]) < 0.005
               for c in standing for i in c["items"])


# -- payments the director matched -----------------------------------------
def _recount(title: str, old: int, new: int) -> str:
    """ "2 bank lines nobody knows" -> "1 bank line nobody knows", for the checks a match can shrink."""
    for noun in ("bank line", "supplier invoice", "supplier", "booking", "document"):
        was = f"{old} {noun}{'s' * (old != 1)}"
        if title.startswith(was):
            return f"{new} {noun}{'s' * (new != 1)}{title[len(was):]}"
    return title


# Invoices paid without a payment of the company's bank account, as the director said: per way, the
# words in the invoice drawer, the card's title (after the count), its text and the mail's line.
PAID_CARDS = {
    "private": ("you paid it privately", "you paid privately",
                "You paid these yourself. Your accountant books them on your current account (rekening-courant): "
                "the company owes you that money.",
                "I paid these invoices privately, could you book them on my current account:"),
    "cash": ("paid from the company cash", "paid from the company cash",
             "Paid in cash from the company's cash (kas). Your accountant books them on the cash account.",
             "Paid from the company cash, could you book them on the cash account:"),
    "card": ("paid with the company credit card", "paid with the company credit card",
             "Paid with the company credit card. Your accountant links them to the card's monthly statement.",
             "Paid with the company credit card, could you link them to the card statement:"),
}

# Checks about one document that a match explains: it leaves them for the matched point.
DOCUMENT_CHECKS = ("documents-pending", "documents-pending-old", "invoice-old-open", "purchase-paid-not-linked")


def apply_matches(found: list[dict], matches: dict[str, dict]) -> list[dict]:
    """Payments the director matched to their invoice leave their check for one "matched by you"
    check, until the accountant books and links it (then the payment's own check no longer has it
    either). The invoice uploaded here or picked from the books leaves the checks about it alone."""
    if not matches:
        return found
    taken, docs = [], {m["doc"] for m in matches.values() if m.get("doc") and m.get("how") != "currency"}
    out = []
    for c in found:
        keep = []
        for i in c.get("items") or []:
            m = matches.get(i.get("line"))
            if m:
                taken.append((i, m))
            elif not (c["id"] in DOCUMENT_CHECKS and any(d.get("file") in docs for d in i.get("docs") or [])):
                keep.append(i)
        if len(keep) == len(c.get("items") or []):
            out.append(c)
        elif keep:
            amount = round(sum(i["amount"] or 0 for i in keep), 2) if c.get("amount") is not None else None
            out.append({**c, "items": keep, "amount": amount, "title": _recount(c["title"], len(c["items"]), len(keep))})
    # Every link: the payment as a check listed it, else as kept with the link (made from the Invoices
    # page, or for a payment no check lists).
    by_line = {i["line"]: i for i, _ in taken}
    rows = []
    for line, m in matches.items():
        i = by_line.get(line)
        if i:
            text = i["text"].split(" · ", 1)[-1] if i["text"].startswith("Probably ") else i["text"]
            rows.append((line, m, i["date"], i["amount"], text, i.get("mail")))
        elif m.get("payment"):
            p = m["payment"]
            rows.append((line, m, p["date"], p["amount"], p["text"] or "Payment", None))
    if not rows:
        return out
    linked, paid, private, drop, wrong = [], {way: [] for way in PAID_CARDS}, [], [], []
    for line, m, d, amount, statement, mail in sorted(rows, key=lambda r: r[2], reverse=True):
        how = m.get("how") or "upload"
        if how == "currency":  # booked as euro, but in another currency
            cur = statement if statement and statement != "Payment" else "another currency"
            doc = [{"file": m["doc"], "kind": "purchase", "contact": m["fileName"], "reference": f"in {cur}, booked as euro",
                    "date": d, "amount": m["amount"]}] if m.get("doc") else []
            n = f"{(m['amount'] or 0):,.2f}".replace(",", " ").replace(".", ",")
            wrong.append({**_item(key("currency", line), d, f"{m['fileName']} · {n} {cur}", m["amount"], doc,
                                  mail=f"{m['fileName']} ({short_day(d)}): {n} {cur}, booked as {eur(m['amount'] or 0)}"
                                       + (", paid: the difference on my current account" if m.get("status") == "paid" else "")),
                          "line": line, "matched": m})
            continue
        if how == "drop":  # an invoice that doesn't belong in the books
            doc = [{"file": m["doc"], "kind": "purchase", "contact": m["fileName"], "reference": "dropped by you",
                    "date": d, "amount": m["amount"]}] if m.get("doc") else []
            booked = "" if m.get("status", statement) in ("pending", None) else ", booked"
            drop.append({**_item(key("drop", line), d, m["fileName"], m["amount"], doc,
                                 mail=f"{m['fileName']} ({short_day(d)}, {eur(m['amount'] or 0)}{booked})"),
                         "line": line, "matched": m})
            continue
        if how == "nobusiness":  # a bank line that wasn't for the company: no invoice
            private.append({**_item(key("private", line), d, statement, amount, [],
                                    mail=mail or f"{short_day(d)} {eur(amount or 0)} {statement}"),
                            "line": line, "matched": m})
            continue
        if how in PAID_CARDS:  # no payment of the company's bank: the invoice itself is the point
            doc = [{"file": m["doc"], "kind": "purchase", "contact": m["fileName"], "reference": PAID_CARDS[how][0],
                    "date": d, "amount": m["amount"]}] if m.get("doc") else []
            paid[how].append({**_item(key("paid", line), d, m["fileName"], amount, doc,
                                      mail=f"{m['fileName']} ({short_day(d)}, {eur(amount or 0)})"),
                              "line": line, "matched": m})
            continue
        paid_by = f"the payment of {short_day(d)} {eur(abs(amount or 0))} {statement}"
        whose = f"uploaded by you for {paid_by}" if how == "upload" else f"linked by you to {paid_by}"
        doc = [{"file": m["doc"], "kind": "purchase", "contact": m["fileName"], "reference": whose,
                "date": m["date"], "amount": m["amount"]}] if m.get("doc") else []
        payment = mail or f"{short_day(d)} {eur(amount or 0)} {statement}"
        says = {"upload": f"{m['fileName']} (uploaded {short_day(m['date'])})",
                "document": f"{m['fileName']} (in Yuki, not booked yet)",
                "invoice": f"the open invoice {m['fileName']}"}.get(how, m["fileName"])
        linked.append({**_item(key("matched", line), d, f"{statement} → {m['fileName']}", amount, doc,
                               mail=f"{payment}: {says}"),
                       "line": line, "matched": m})
    # The director's own points lead their group (and so the mail): what they said comes first.
    mine = []
    if linked:
        mine.append(_check(
            "matched-by-you", "accountant",
            f"{plural(len(linked), 'payment')} you linked to an invoice",
            "You said which invoice each payment is for. Your accountant still has to book and link them in Yuki; "
            "once Yuki has the link, this point goes away.",
            sum(i["amount"] or 0 for i in linked), linked,
            mail_line="These payments are for these invoices, could you book and link them:",
        ))
    for how, items in paid.items():
        if items:
            _, title, text, mail_line = PAID_CARDS[how]
            mine.append(_check(f"paid-{how}", "accountant", f"{plural(len(items), 'invoice')} {title}", text,
                               sum(i["amount"] or 0 for i in items), items, mail_line=mail_line))
    if drop:
        mine.append(_check(
            "dropped", "accountant", f"{plural(len(drop), 'invoice')} to drop",
            "You said these don't belong in the books: not for the company, a copy or a mistake. Your accountant "
            "removes them (or reverses them, if booked already).",
            sum(i["amount"] or 0 for i in drop), drop,
            mail_line="These invoices don't belong in the books, could you remove them:",
        ))
    if wrong:
        mine.append(_check(
            "wrong-currency", "accountant", f"{plural(len(wrong), 'invoice')} booked in the wrong currency",
            "You said these are in another currency but were booked as euro: 108 zloty as € 108. Your accountant "
            "books them again in euro; for one paid already, the difference goes on your current account "
            "(rekening-courant). Once the books have it in euro, this point goes away.",
            sum(i["amount"] or 0 for i in wrong), wrong,
            mail_line="These invoices are in another currency but were booked in euro, could you book them again in euro:",
        ))
    if private:
        mine.append(_check(
            "not-business", "accountant",
            f"{plural(len(private), 'bank payment')} that {'wasn' if len(private) == 1 else 'weren'}'t for the company",
            "You said these went out of the company's account for something private. Your accountant books them "
            "on your current account (rekening-courant): you owe the company that money.",
            sum(i["amount"] or 0 for i in private), private,
            mail_line="These payments from the company account were private, could you book them on my current account:",
        ))
    return sorted(mine + out, key=lambda c: OWNERS.index(c["owner"]))


def run_all(
    bank_rows: list[dict],
    invoice_rows: list[dict],
    balances: list[dict],
    today: date,
    on: date | None = None,
    vat_quarters: list[dict] = (),
    history: list[dict] | None = None,
) -> list[dict]:
    """Every check. `history`: the booking lines since the company's start (up to `on`). With it,
    the account totals become concrete points (which supplier, which payment, which month);
    without it (a platform that can't give them), a total per account."""
    unmatched = unmatched_bank_lines(bank_rows, invoice_rows)
    # An invoice cancelled by a credit note is one point, not an old invoice plus an open credit note.
    pairs = credit_note_pairs(invoice_rows)
    paired = {id(r) for pair in pairs for r in pair}
    unpaired = [r for r in invoice_rows if id(r) not in paired]
    if history is not None:
        suppliers = [l for l in history if l["account"].startswith("44")]
        customers = [l for l in history if l["account"].startswith("40")]
        paid_p, taken_p = match_payments(suppliers, invoice_rows, "purchase")
        paid_s, taken_s = match_payments(customers, invoice_rows, "sales")
        linked = {id(r) for r, _ in paid_p}
        supplier_points, covered = contact_checks(suppliers, invoice_rows, "purchase", paid_p, pairs, taken_p)
        customer_points, _ = contact_checks(customers, invoice_rows, "sales", paid_s, taken=taken_s)
        # Copies of a duplicate are that check's point.
        copies = Counter((r["contact"], r["amount"], r["date"]) for r in invoice_rows if r["kind"] == "purchase")
        duplicated = {id(r) for r in invoice_rows if r["kind"] == "purchase" and copies[(r["contact"], r["amount"], r["date"])] > 1}
        standing = missing_standing_orders(bank_rows)
        found = (
            standing
            + unmatched
            + duplicate_invoices(invoice_rows)
            + paired_credit_notes(pairs)
            + open_with_payment(paid_p, today, "purchase")
            + open_with_payment(paid_s, today, "sales")
            + old_unpaid_invoices([r for r in unpaired if id(r) not in linked | covered | duplicated
                                   and not _standing_month(r, standing)], today, searched=True)
            + supplier_points
            + customer_points
            + unknown_account_lines(history, bank_rows)
            + salary_months(history, (on or today).year)
            + balance_checks(balances, on, skip=("4999", "4400", "4000", "4550"))
            + open_credit_notes(unpaired)
            + pending_documents(invoice_rows, today)
            + vat_checks(list(vat_quarters), today)
        )
        return sorted(found, key=lambda c: OWNERS.index(c["owner"]))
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
        + paired_credit_notes(pairs)
        + old_unpaid_invoices(unpaired, today)
        + balances_found
        + open_credit_notes(unpaired)
        + pending_documents(invoice_rows, today)
        + vat_checks(list(vat_quarters), today)
    )
    return sorted(found, key=lambda c: OWNERS.index(c["owner"]))


# -- AI: bookings to ask about ----------------------------------------------
# The rules find what is certainly wrong; whether a cost sits on a sensible account takes reading
# it. The code groups the year's cost and asset bookings (one row per supplier and account) for the
# AI to read (app/ai.py); what it flags becomes a check of kind "question", never counted as sure.
REVIEW_PREFIXES = ("6", "2")  # costs; fixed assets (a laptop bought as a cost, or the other way)
MAX_REVIEW_GROUPS = 250


def booking_groups(lines: list[dict], names: dict[str, str]) -> list[dict]:
    """The year's cost and asset bookings, one row per supplier and account, largest first."""
    groups: dict[tuple, dict] = {}
    for line in lines:
        code = line["account"]
        if not code.startswith(REVIEW_PREFIXES) or code.startswith("29") or abs(line["amount"]) < 0.01:
            continue
        description = re.sub(r"\s+", " ", line.get("description") or "").strip()
        who = (line.get("contact") or "").strip() or description[:60] or "?"
        g = groups.setdefault((who.lower(), code), {
            "key": key("review", who.lower(), code), "who": who, "code": code, "name": names.get(code, ""),
            "count": 0, "total": 0.0, "first": line["date"], "examples": [],
        })
        g["count"] += 1
        g["total"] += line["amount"]
        g["first"] = min(g["first"], line["date"])
        if description and description not in g["examples"] and len(g["examples"]) < 2:
            g["examples"].append(description[:120])
    out = sorted(groups.values(), key=lambda g: -abs(g["total"]))[:MAX_REVIEW_GROUPS]
    for g in out:
        g["total"] = round(g["total"], 2)
    return out


def review_check(flags: list[dict], groups: list[dict], names: dict[str, str]) -> list[dict]:
    """The AI's flags (already checked against the groups) as a question for the accountant."""
    by_key = {g["key"]: g for g in groups}
    items = []
    for f in flags:
        g = by_key.get(f["key"])
        if not g:
            continue
        account = f"{g['code']} {g['name']}".strip()
        better = f["suggest"] and f"{f['suggest']} {names.get(f['suggest'], '')}".strip()
        times = f"{g['count']} booking{'s' * (g['count'] > 1)}"
        item = _item(g["key"], g["first"], f"{g['who']} · {times} on {account} · {f['why']}", g["total"],
                     mail=f"{g['who']}: {times} on {account} ({eur(g['total'])})"
                          + (f", should it be {better}?" if better else "?") + f" {f['why']}")
        item["confidence"] = f["confidence"]
        items.append(item)
    if not items:
        return []
    n = len(items)
    return [_check(
        "ai-review",
        "accountant",
        f"{n} booking{'s' * (n > 1)} to ask about",
        "AI read this year's cost bookings and found these on an account that looks odd, or that look "
        "private. It can be wrong: only tick what you want to ask. Not tax advice.",
        None,
        items,
        mail_line="Could you check whether these are on the right account:",
        kind="question",
        source="ai",
    )]
