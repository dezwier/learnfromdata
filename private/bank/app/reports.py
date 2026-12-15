"""Income and spending over a period, in total and broken down: per month, per category, per
counterparty and per account; and the balance day by day. Pure functions over stored rows.

Booked transactions only (pending ones are listed, not counted). Money between your own accounts
(`categories.TRANSFER`) is left out of income and spending: it only moves from one pocket to another.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

from .categories import TRANSFER, categorize, counterparty_key, merchant


def months_between(start: date, end: date) -> list[str]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def label(txs: list[dict], own_ibans: set[str], mine: dict[str, str]) -> list[dict]:
    """Each transaction with its category and the key your own rules use for its counterparty."""
    out = []
    for t in txs:
        # A card payment has no counterparty: the shop is in the message.
        who = (t.get("counterparty") or "").replace("?", " ").strip() or merchant(t.get("text") or "")
        out.append({**t, "counterparty": who,
                    "category": categorize(t["amount"], who, t.get("text") or "",
                                           t.get("counterparty_iban") or "", own_ibans, mine),
                    "who": counterparty_key(who, t.get("counterparty_iban") or "")})
    return out


def planned(plans: list[dict], start: date, end: date) -> list[dict]:
    """Your plan as transactions, one per category and month on its first day, so `summarize`
    shows it like the real ones: a month you set apart, else a twelfth of the year."""
    yearly = {(p["year"], p["kind"], p["category"]): p["amount"] for p in plans if p["month"] == 0}
    monthly = {(p["year"], p["kind"], p["category"], p["month"]): p["amount"] for p in plans if p["month"]}
    out = []
    for kind, category in sorted({(p["kind"], p["category"]) for p in plans}):
        for m in months_between(start, end):
            y, mo = int(m[:4]), int(m[5:])
            value = monthly.get((y, kind, category, mo))
            if value is None:
                value = yearly.get((y, kind, category), 0.0) / 12
            if value:
                out.append({"id": f"plan:{kind}:{category}:{m}", "uid": "plan", "day": f"{m}-01",
                            "amount": value if kind == "in" else -value, "status": "BOOK",
                            "category": category, "who": category, "counterparty": "Planned",
                            "counterparty_iban": "", "text": ""})
    return out


def plan_from(summary: dict) -> dict[tuple[str, str], float]:
    """A plan from what happened (a `summarize` result): what each planned category came to, and
    as Life the rest of the spending, without the big one-offs. Rounded to tens."""
    from .categories import BIG_EVENTS, LIFE, PLAN, PLAN_GROUPS
    line = {member: name for name, members in PLAN_GROUPS.items() for member in members}
    out: dict[tuple[str, str], float] = {}
    life = 0.0
    for kind, cats in (("in", summary["income_categories"]), ("out", summary["spending_categories"])):
        for c in cats:
            name = line.get(c["name"], c["name"]) if kind == "out" else c["name"]
            if name in PLAN[kind]:
                out[(kind, name)] = out.get((kind, name), 0.0) + c["total"]
            elif kind == "out" and c["name"] not in BIG_EVENTS:
                life += c["total"]
    out[("out", LIFE)] = life
    return {k: round(v, -1) for k, v in out.items() if round(v, -1)}


def display_name(t: dict) -> str:
    """Who it was with, as the page shows it: the name, else the account number, else the message."""
    if t.get("counterparty"):
        return t["counterparty"]
    if t.get("counterparty_iban"):
        return t["counterparty_iban"]
    text = (t.get("text") or "").strip()
    return text[:60] or t.get("kind") or "Unknown"


def _r(x: float) -> float:
    return round(x + 0.0, 2)


def summarize(txs: list[dict], start: date, end: date, skip: tuple[str, ...] | frozenset = ()) -> dict:
    """Totals, per month, per category (with its counterparties and months) and per account.
    `txs` are labelled (see `label`) and lie between start and end. `skip`: categories left out of
    income and spending (day to day: categories.BIG_EVENTS), their sums in `left_out`."""
    months = months_between(start, end)
    booked = [t for t in txs if t["status"] == "BOOK"]
    flows = [t for t in booked if t["category"] != TRANSFER and t["category"] not in skip]
    skipped = [t for t in booked if t["category"] in skip]

    income = sum(t["amount"] for t in flows if t["amount"] > 0)
    spending = -sum(t["amount"] for t in flows if t["amount"] < 0)

    per_month = {m: {"month": m, "income": 0.0, "spending": 0.0} for m in months}
    for t in flows:
        row = per_month.get(t["day"][:7])
        if row is None:
            continue
        row["income" if t["amount"] > 0 else "spending"] += abs(t["amount"])
    month_rows = [{**r, "income": _r(r["income"]), "spending": _r(r["spending"]),
                   "net": _r(r["income"] - r["spending"])} for r in per_month.values()]

    def breakdown(sign: int) -> list[dict]:
        cats: dict[str, dict] = {}
        for t in flows:
            if (t["amount"] > 0) != (sign > 0):
                continue
            c = cats.setdefault(t["category"], {"name": t["category"], "total": 0.0, "count": 0,
                                                "months": defaultdict(float), "who": {}})
            value = abs(t["amount"])
            c["total"] += value
            c["count"] += 1
            c["months"][t["day"][:7]] += value
            w = c["who"].setdefault(t["who"], {"key": t["who"], "name": display_name(t), "total": 0.0, "count": 0})
            w["total"] += value
            w["count"] += 1
        total = sum(c["total"] for c in cats.values()) or 1
        out = []
        for c in sorted(cats.values(), key=lambda c: -c["total"]):
            out.append({
                "name": c["name"], "total": _r(c["total"]), "count": c["count"],
                "share": round(c["total"] / total, 4),
                "months": {m: _r(c["months"].get(m, 0.0)) for m in months},
                "who": [{**w, "total": _r(w["total"])} for w in sorted(c["who"].values(), key=lambda w: -w["total"])],
            })
        return out

    per_account: dict[str, dict] = {}
    for t in booked:
        a = per_account.setdefault(t["uid"], {"uid": t["uid"], "income": 0.0, "spending": 0.0,
                                              "in_transfers": 0.0, "out_transfers": 0.0})
        if t["category"] == TRANSFER:
            a["in_transfers" if t["amount"] > 0 else "out_transfers"] += abs(t["amount"])
        else:
            a["income" if t["amount"] > 0 else "spending"] += abs(t["amount"])

    return {
        "income": _r(income), "spending": _r(spending), "net": _r(income - spending),
        "saving_rate": round((income - spending) / income, 4) if income > 0 else None,
        "months": month_rows,
        "income_categories": breakdown(+1),
        "spending_categories": breakdown(-1),
        "accounts": [{k: (_r(v) if isinstance(v, float) else v) for k, v in a.items()} for a in per_account.values()],
        "transfers": _r(sum(abs(t["amount"]) for t in booked if t["category"] == TRANSFER and t["amount"] < 0)),
        "left_out": {"in": _r(sum(t["amount"] for t in skipped if t["amount"] > 0)),
                     "out": _r(-sum(t["amount"] for t in skipped if t["amount"] < 0)),
                     "categories": sorted({t["category"] for t in skipped})},
        "pending": len([t for t in txs if t["status"] != "BOOK"]),
    }


def balance_history(accounts: list[dict], txs: list[dict], start: date, end: date) -> list[dict]:
    """The balance of these accounts together at the end of each day from start to end.

    Worked back from each account's last balance read: the balance on a day is that balance less
    every booked transaction after it. Before the first stored transaction of an account the
    history is unknown, so a day counts only from the first day every account is known."""
    if not accounts:
        return []
    by_uid: dict[str, list[dict]] = defaultdict(list)
    for t in txs:
        if t["status"] == "BOOK":
            by_uid[t["uid"]].append(t)
    series: dict[str, dict[str, float]] = {}
    known_from = start
    for a in accounts:
        if a.get("balance") is None:
            continue
        ref_day = date.fromisoformat((a.get("balance_date") or end.isoformat())[:10])
        mine = by_uid.get(a["uid"], [])
        first = min((date.fromisoformat(t["day"]) for t in mine), default=ref_day)
        known_from = max(known_from, first - timedelta(days=1))
        # change per day, then walk back from the reference day
        delta: dict[str, float] = defaultdict(float)
        for t in mine:
            delta[t["day"]] += t["amount"]
        days: dict[str, float] = {}
        bal = float(a["balance"])
        d = ref_day
        # forward of the reference day (a balance read days ago): add what came after
        fwd = bal
        while d < end:
            d += timedelta(days=1)
            fwd += delta.get(d.isoformat(), 0.0)
            days[d.isoformat()] = fwd
        d = ref_day
        while d >= start:
            days[d.isoformat()] = bal
            bal -= delta.get(d.isoformat(), 0.0)
            d -= timedelta(days=1)
        series[a["uid"]] = days
    if not series:
        return []
    out = []
    d = max(start, known_from)
    while d <= end:
        key = d.isoformat()
        out.append({"day": key, "balance": _r(sum(s.get(key, 0.0) for s in series.values()))})
        d += timedelta(days=1)
    return out
