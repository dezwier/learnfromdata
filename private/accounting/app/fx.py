"""Foreign currencies in euro: the ECB reference rate of a day (via frankfurter.dev, no key).

For an invoice you said is in another currency (the books don't say). Rates are kept per day and
currency for the process's life: an ECB rate of a past day never changes.
"""

from __future__ import annotations

import logging
import threading
from datetime import date

import httpx

log = logging.getLogger(__name__)
_rates: dict[tuple[str, str], float | None] = {}
_lock = threading.Lock()
URL = "https://api.frankfurter.dev/v1/{day}"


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

