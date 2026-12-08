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
import re
from collections import Counter, defaultdict
from datetime import date, timedelta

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
            found.append(_item(key("bank-doc", line_id), r["date"],
                               f"Probably {label} (document of {doc['date']}) · {r['summary']}", r["amount"], [doc]))
        else:
            accounts |= {f"{a['code']} {a['name']}".strip() for a in r.get("bookedTo") or []}
            item = _item(key("bank", line_id), r["date"], r["summary"], r["amount"],
                         mail=f"{short_day(r['date'])} {eur(r['amount'])} {r['summary'].split(' · ')[-1]}")
            if r.get("id"):
                item["bank"] = r["id"]  # what the AI's suggestions refer to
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
    items = [
        _item(_doc_key("old-open", r), r["date"], " · ".join(x for x in (r["contact"] or "Unknown supplier", r.get("reference")) if x),
              r["open"], [r], mail=_ref({**r, "amount": r["open"]}))
        for r in sorted(rows, key=lambda r: -r["open"])
    ]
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
        return [_item(_doc_key("pending", r), r["date"], r["contact"] or r["reference"] or "Unknown", r["amount"], [r],
                      mail=_ref(r)) for r in rs]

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
    for prefix, sign, owner, title, text, answers in BALANCE_RULES:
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


def run_all(
    bank_rows: list[dict],
    invoice_rows: list[dict],
    balances: list[dict],
    today: date,
    on: date | None = None,
    vat_quarters: list[dict] = (),
) -> list[dict]:
    unmatched = unmatched_bank_lines(bank_rows, invoice_rows)
    # An invoice cancelled by a credit note is one point, not an old invoice plus an open credit note.
    pairs = credit_note_pairs(invoice_rows)
    paired = {id(r) for pair in pairs for r in pair}
    unpaired = [r for r in invoice_rows if id(r) not in paired]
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
