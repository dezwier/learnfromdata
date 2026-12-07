"""Euros per US dollar, so every cost shows in euros (Railway and OpenAI bill in dollars).

The ECB's daily reference rate (eurofxref-daily.xml: EUR -> USD), read at most every 12 hours.
If the ECB cannot be read, the last rate read is kept; before the first one, FALLBACK.
"""
from __future__ import annotations

import re
import threading
import time
import urllib.request
from typing import Callable

URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"
FALLBACK = 0.92  # euros per dollar, only until the ECB has been read once
TTL = 12 * 3600
RETRY = 15 * 60
_RATE = re.compile(r"currency=['\"]USD['\"]\s+rate=['\"]([0-9.]+)['\"]")
_TIME = re.compile(r"time=['\"](\d{4}-\d{2}-\d{2})['\"]")

_lock = threading.Lock()
_state: dict = {"at": 0.0, "eurPerUsd": FALLBACK, "date": None, "source": "fallback"}


def _fetch() -> str:
    with urllib.request.urlopen(URL, timeout=10) as r:
        return r.read().decode()


def eur_per_usd(fetch: Callable[[], str] = _fetch) -> dict:
    """{"eurPerUsd": 0.93, "date": "2026-12-04", "source": "ECB" | "fallback"}"""
    with _lock:
        age = time.time() - _state["at"]
        if age < (TTL if _state["source"] == "ECB" else RETRY):
            return {k: _state[k] for k in ("eurPerUsd", "date", "source")}
        _state["at"] = time.time()  # one attempt per window, even if it fails
    try:
        xml = fetch()
        usd = float(_RATE.search(xml).group(1))  # dollars per euro
        day = _TIME.search(xml)
        with _lock:
            _state.update(eurPerUsd=round(1 / usd, 6), date=day.group(1) if day else None, source="ECB")
    except Exception:
        pass  # keep the last rate
    with _lock:
        return {k: _state[k] for k in ("eurPerUsd", "date", "source")}
