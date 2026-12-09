"""Foreign currencies in euro: the ECB reference rate of a day (via frankfurter.app, no key).

The books give a document's amount in its own currency; the app shows euro. Rates are kept per
day and currency for the process's life: an ECB rate of a past day never changes.
"""

from __future__ import annotations

import logging
import threading
from datetime import date

import httpx

log = logging.getLogger(__name__)
_rates: dict[tuple[str, str], float | None] = {}
_lock = threading.Lock()
URL = "https://api.frankfurter.app/{day}"


def rate(currency: str, day: str) -> float | None:
    """Euro for one unit of `currency` on `day` (ISO), or the last ECB day before it. None: unknown."""
    currency = (currency or "EUR").upper()
    if currency == "EUR":
        return 1.0
    day = min(day or date.today().isoformat(), date.today().isoformat())
    key = (currency, day)
    with _lock:
        if key in _rates:
            return _rates[key]
    try:
        got = httpx.get(URL.format(day=day), params={"from": currency, "to": "EUR"}, timeout=8)
        value = float(got.json()["rates"]["EUR"]) if got.status_code == 200 else None
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        log.warning("No ECB rate for %s on %s", currency, day)
        return None  # not kept: tried again next time
    with _lock:
        _rates[key] = value
    return value


def to_euro(docs: list[dict]) -> list[dict]:
    """Documents with a foreign `currency` get their amount in euro, the original kept in `foreign`."""
    out = []
    for d in docs:
        cur = (d.get("currency") or "EUR").upper()
        if cur == "EUR" or not d.get("amount"):
            out.append(d)
            continue
        r = rate(cur, d.get("date", ""))
        foreign = {"currency": cur, "amount": d["amount"], "rate": r}
        out.append({**d, "amount": round(d["amount"] * r, 2) if r else d["amount"], "foreign": foreign})
    return out
