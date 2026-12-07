"""VAT per quarter: what is due (or comes back), by when, and whether it was settled.

Read from the booking lines, as Belgian books keep them:

- Yuki books each invoice's VAT on 494xxx accounts (494000 deductible VAT, 494100 VAT on sales,
  494010/494020 reverse charge, ...). At the end of a quarter a "Btw-aangifte" booking moves the
  quarter's total to the VAT current account (494900), through the mirror account 494500; the
  payment or refund goes through the bank against 494900.
- Other Belgian books keep it on 411000 (deductible) and 451000 (to pay).

A quarter's VAT is the sum of its VAT lines, without the return, centralisation and bank
bookings: positive means the state pays you back, negative means you pay. Accruals (411020,
451020: VAT on invoices still to come) and revisions (451001) are not in a return, so they are
left out. A filed return's own amount wins over the sum.
"""

from __future__ import annotations

import calendar
from collections import defaultdict
from datetime import date

from .reports import is_bank

MIRROR, CURRENT = "494500", "494900"
SETTLEMENT_WORDS = ("aangifte", "centralisatie")
STANDARD = ("411000", "451000")
DEDUCTIBLE_SHARE = 21 / 121  # VAT in an amount including 21% VAT


def _quarter(day: str) -> int:
    return (int(day[5:7]) - 1) // 3 + 1


def _bounds(year: int, q: int) -> tuple[date, date]:
    start = date(year, 3 * q - 2, 1)
    end_month = 3 * q
    return start, date(year, end_month, calendar.monthrange(year, end_month)[1])


def due_date(year: int, q: int, region: str) -> date:
    """Belgium: the 20th of the month after the quarter. The Netherlands: that month's last day."""
    month, y = 3 * q + 1, year
    if month > 12:
        month, y = 1, year + 1
    if region == "nl":
        return date(y, month, calendar.monthrange(y, month)[1])
    return date(y, month, 20)


def _group(line: dict) -> tuple:
    return ("entry", line["entry"]) if line.get("entry") else (line["date"], line["description"])


def _settlement(line: dict) -> bool:
    text = line["description"].lower()
    return any(w in text for w in SETTLEMENT_WORDS)


def _vat_account(lines: list[dict]):
    """Which accounts hold VAT movements in these books."""
    if any(line["account"].startswith("494") and line["account"] not in (MIRROR, CURRENT) for line in lines):
        return lambda code: code.startswith("494") and code not in (MIRROR, CURRENT)
    return lambda code: code in STANDARD


def quarters(
    lines: list[dict],
    year: int,
    *,
    later_lines: list[dict] = (),
    returns: dict[int, str] | None = None,
    pending: list[dict] = (),
    today: date,
    region: str = "be",
) -> dict:
    """The year's quarters up to today, newest first.

    lines: the year's booking lines; later_lines: the next year's (payments of Q4).
    returns: the platform's own return status per quarter ("filed" | "draft"), if it has one.
    pending: purchase invoices not booked yet (their VAT is not in the figures).
    """
    every = [*lines, *later_lines]
    is_vat = _vat_account(every)
    with_bank = {_group(line) for line in every if is_bank(line["account"])}
    settle_accounts = {CURRENT, *STANDARD}

    found = any(is_vat(line["account"]) for line in lines)
    estimate: dict[int, float] = defaultdict(float)
    filed: dict[int, float] = {}
    for line in lines:
        if not line["date"].startswith(str(year)):
            continue
        q = _quarter(line["date"])
        if line["account"] == CURRENT and "aangifte" in line["description"].lower():
            filed[q] = filed.get(q, 0.0) + line["amount"]
        elif is_vat(line["account"]) and not _settlement(line) and _group(line) not in with_bank:
            estimate[q] += line["amount"]

    # Payments and refunds: bank bookings against the VAT current account (or 451000/411000).
    settle_groups = {_group(line) for line in every if line["account"] in settle_accounts}
    payments = [line for line in every if is_bank(line["account"]) and _group(line) in settle_groups]

    out = []
    for q in range(4, 0, -1):
        start, end = _bounds(year, q)
        if start > today:
            continue
        net = round(filed[q] if q in filed else estimate[q], 2)
        status = (returns or {}).get(q) or ("filed" if q in filed else ("to file" if end < today else "running"))
        paid = None
        if abs(net) >= 0.01:
            paid = next(
                (
                    {"date": p["date"], "amount": round(p["amount"], 2)}
                    for p in sorted(payments, key=lambda p: p["date"])
                    if p["date"] > end.isoformat() and abs(p["amount"] - net) < 0.01
                ),
                None,
            )
        unbooked = [d for d in pending if d.get("date") and start.isoformat() <= d["date"] <= end.isoformat()]
        unbooked_total = round(sum(abs(d["amount"]) for d in unbooked), 2)
        out.append({
            "quarter": q,
            "label": f"Q{q} {year}",
            "start": start.isoformat(),
            "end": end.isoformat(),
            "amount": net,  # > 0: comes back to you; < 0: to pay
            "fromReturn": q in filed,
            "status": status,  # filed | draft | to file | running
            "due": due_date(year, q, region).isoformat(),
            "settled": paid,
            "unbooked": {
                "count": len(unbooked),
                "total": unbooked_total,
                "vat": round(unbooked_total * DEDUCTIBLE_SHARE, 2),
            },
        })
    return {"found": found, "quarters": out}
