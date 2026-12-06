"""OpenAI usage and cost per app, read from each app's own record (shared lfd-llm).

The apps share one OpenAI key, so OpenAI's own usage pages cannot tell them apart. Each app
records every call (feature, model, tokens, images, audio, cost) in its table `lfd_llm_usage`
and serves daily totals at GET /api/v1/internal/llm-usage?days=N, behind X-Usage-Key
(LFD_USAGE_KEY, the same value here and in every app). See learnfromdata shared/llm/SPEC.md.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Callable

from .apps import APPS

PATH = "/api/v1/internal/llm-usage"
DAYS = {"24h": 1, "7d": 7, "30d": 30}
TIMEOUT = 15

Fetch = Callable[[str, dict], list[dict]]


class UsageError(RuntimeError):
    pass


def fetch(url: str, headers: dict) -> list[dict]:
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return json.loads(response.read().decode())["rows"]
    except urllib.error.HTTPError as e:
        raise UsageError(f"HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
        raise UsageError(type(e).__name__) from None


def _days(n: int, today: date) -> list[str]:
    return [(today - timedelta(days=i)).isoformat() for i in range(n - 1, -1, -1)]


def collect_llm(range_key: str, *, key: str | None = None, get: Fetch = fetch,
                now: datetime | None = None) -> dict:
    """Per app: daily cost, and totals per feature and model, over the range's UTC days."""
    n = DAYS[range_key]
    key = os.getenv("LFD_USAGE_KEY", "") if key is None else key
    today = (now or datetime.now(timezone.utc)).date()
    days = _days(n, today)
    apps, errors = [], []
    for app in APPS:
        if not app.api:
            continue
        rows: list[dict] = []
        if key:
            headers = {"X-Usage-Key": key}
            if app.gated:
                headers["X-Private-Gate"] = os.getenv("PRIVATE_GATE_SECRET", "")
            try:
                rows = get(f"{app.api}{PATH}?days={n}", headers)
            except UsageError as e:
                errors.append(f"{app.name}: {e}")
        daily: dict[str, float] = defaultdict(float)
        by_feature: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        by: dict[tuple[str, str], dict] = {}
        for r in rows:
            if r.get("day") not in days:
                continue
            daily[r["day"]] += float(r.get("cost_usd") or 0)
            by_feature[r.get("feature") or ""][r["day"]] += float(r.get("cost_usd") or 0)
            k = (r.get("feature") or "", r.get("model") or "")
            t = by.setdefault(k, {"feature": k[0], "model": k[1], "calls": 0, "input_tokens": 0,
                                  "cached_tokens": 0, "output_tokens": 0, "images": 0,
                                  "audio_seconds": 0.0, "cost_usd": 0.0})
            for f in ("calls", "input_tokens", "cached_tokens", "output_tokens", "images"):
                t[f] += int(r.get(f) or 0)
            t["audio_seconds"] += float(r.get("audio_seconds") or 0)
            t["cost_usd"] += float(r.get("cost_usd") or 0)
        breakdown = sorted(by.values(), key=lambda t: (-t["cost_usd"], t["feature"], t["model"]))
        for t in breakdown:
            t["cost_usd"] = round(t["cost_usd"], 4)
            t["audio_seconds"] = round(t["audio_seconds"], 1)
        apps.append({
            "slug": app.slug, "name": app.name, "color": app.color,
            "costUsd": round(sum(daily.values()), 4),
            "calls": sum(t["calls"] for t in breakdown),
            "tokens": sum(t["input_tokens"] + t["output_tokens"] for t in breakdown),
            "images": sum(t["images"] for t in breakdown),
            "daily": [[d, round(daily.get(d, 0.0), 4)] for d in days],
            "dailyByFeature": {f: [[d, round(v.get(d, 0.0), 4)] for d in days]
                               for f, v in sorted(by_feature.items(), key=lambda kv: -sum(kv[1].values()))},
            "breakdown": breakdown,
        })
    if not key:
        errors.append("LFD_USAGE_KEY is not set")
    return {"range": range_key, "days": days, "apps": apps, "errors": errors}
