"""OpenAI usage and cost per app, read from each app's own record (shared lfd-llm).

The apps share one OpenAI key, so OpenAI's own usage pages cannot tell them apart. Each app
records every call (feature, model, tokens, images, audio, cost) in its table `lfd_llm_usage`
and serves daily totals at GET /api/v1/internal/llm-usage?days=N, behind X-Usage-Key
(LFD_USAGE_KEY, the same value here and in every app). See learnfromdata shared/llm/SPEC.md.

What the apps record is not all the key spends: a script that calls OpenAI without lfd-llm leaves
no record. So the account's real cost per day is read too, from OpenAI's costs API
(GET /v1/organization/costs, with OPENAI_ADMIN_KEY), and what no app recorded is shown apart.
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
COSTS_URL = "https://api.openai.com/v1/organization/costs"
DAYS = {"24h": 1, "7d": 7, "30d": 30}
TIMEOUT = 15

Fetch = Callable[[str, dict], list[dict]]
FetchJson = Callable[[str, dict], dict]


class UsageError(RuntimeError):
    pass


def fetch_json(url: str, headers: dict) -> dict:
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as e:
        raise UsageError(f"HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        raise UsageError(type(e).__name__) from None


def fetch(url: str, headers: dict) -> list[dict]:
    try:
        return fetch_json(url, headers)["rows"]
    except (KeyError, TypeError) as e:
        raise UsageError(type(e).__name__) from None


def account_costs(days: list[str], admin_key: str, get: FetchJson = fetch_json) -> dict[str, float]:
    """What OpenAI charged the whole account per UTC day, in USD, for the given days."""
    start = int(datetime.fromisoformat(days[0]).replace(tzinfo=timezone.utc).timestamp())
    headers = {"Authorization": f"Bearer {admin_key}"}
    out: dict[str, float] = defaultdict(float)
    page = ""
    for _ in range(10):  # a page holds every day of the longest range; this only guards a loop
        url = f"{COSTS_URL}?start_time={start}&bucket_width=1d&limit={len(days)}" + (f"&page={page}" if page else "")
        body = get(url, headers)
        try:
            for bucket in body["data"]:
                day = datetime.fromtimestamp(bucket["start_time"], timezone.utc).date().isoformat()
                if day in days:
                    out[day] += sum(float(r["amount"]["value"]) for r in bucket["results"])
            page = body.get("next_page") or "" if body.get("has_more") else ""
        except (KeyError, TypeError, ValueError) as e:
            raise UsageError(type(e).__name__) from None
        if not page:
            break
    return dict(out)


def _days(n: int, today: date) -> list[str]:
    return [(today - timedelta(days=i)).isoformat() for i in range(n - 1, -1, -1)]


def collect_llm(range_key: str, *, key: str | None = None, get: Fetch = fetch,
                now: datetime | None = None, admin_key: str | None = None,
                get_costs: FetchJson = fetch_json) -> dict:
    """Per app: daily cost, and totals per feature and model, over the range's UTC days. And
    `account`: what OpenAI charged the whole account per day, with what no app recorded
    (None without OPENAI_ADMIN_KEY, or when OpenAI could not be read)."""
    n = DAYS[range_key]
    key = os.getenv("LFD_USAGE_KEY", "") if key is None else key
    admin_key = os.getenv("OPENAI_ADMIN_KEY", "").strip() if admin_key is None else admin_key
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
    account = None
    if admin_key:
        try:
            billed = account_costs(days, admin_key, get_costs)
        except UsageError as e:
            errors.append(f"OpenAI account: {e}")
        else:
            recorded = {d: sum(dict(a["daily"])[d] for a in apps) for d in days}
            # Never below zero: the apps' cost is an estimate and can be a little over OpenAI's.
            unrecorded = {d: max(0.0, billed.get(d, 0.0) - recorded[d]) for d in days}
            account = {
                "costUsd": round(sum(billed.values()), 4),
                "daily": [[d, round(billed.get(d, 0.0), 4)] for d in days],
                "unrecordedUsd": round(sum(unrecorded.values()), 4),
                "unrecordedDaily": [[d, round(unrecorded[d], 4)] for d in days],
            }
    return {"range": range_key, "days": days, "apps": apps, "account": account, "errors": errors}
