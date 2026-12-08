"""Cloudflare R2 per app: storage, objects and requests of each app's media bucket.

One R2 bucket per app (shared/media/SPEC.md), plus its staging twin (<bucket>-staging,
shared/deploy/staging_media_keys.py): `r2_bucket` in app/apps.py. Read from Cloudflare's GraphQL
Analytics API with CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN (a token with Account
Analytics: Read only). Each bucket is its own aliased field with a bucketName filter (the
documented way to split by bucket); one unfiltered field gives the account's total, so buckets
that are no app's show as one row.

Costs are R2's list prices in dollars (Standard storage); the free tier (10 GB-month, 1M Class A
and 10M Class B requests a month) is for the whole account, so it is taken off the account's
month-to-date total only, never per app.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Callable

from .apps import APPS

ENDPOINT = "https://api.cloudflare.com/client/v4/graphql"
HOURS = {"24h": 24, "7d": 7 * 24, "30d": 30 * 24}
GB = 1e9  # R2 bills decimal GB

PRICE_STORAGE = 0.015  # $ per GB-month (Standard)
PRICE_A = 4.50 / 1e6  # $ per Class A request
PRICE_B = 0.36 / 1e6  # $ per Class B request
FREE_STORAGE_GB = 10.0
FREE_A = 1_000_000
FREE_B = 10_000_000

CLASS_A = {
    "ListBuckets", "PutBucket", "ListObjects", "PutObject", "CopyObject", "CompleteMultipartUpload",
    "CreateMultipartUpload", "LifecycleStorageTierTransition", "ListMultipartUploads", "UploadPart",
    "UploadPartCopy", "ListParts", "PutBucketEncryption", "PutBucketCors", "PutBucketLifecycleConfiguration",
}
CLASS_B = {
    "HeadBucket", "HeadObject", "GetObject", "UsageSummary", "GetBucketEncryption", "GetBucketLocation",
    "GetBucketCors", "GetBucketLifecycleConfiguration",
}  # everything else (DeleteObject, DeleteBucket, AbortMultipartUpload) is free

Post = Callable[[str, dict], dict]


class CloudflareError(Exception):
    pass


def graphql(token: str, body: dict) -> dict:
    import requests

    try:
        r = requests.post(ENDPOINT, json=body, headers={"Authorization": f"Bearer {token}"}, timeout=30)
    except Exception as e:  # network
        raise CloudflareError(type(e).__name__) from None
    try:
        data = r.json()
    except ValueError:
        raise CloudflareError(f"HTTP {r.status_code}") from None
    if data.get("errors"):
        raise CloudflareError("; ".join(str(e.get("message", e)) for e in data["errors"]))
    if r.status_code != 200:
        raise CloudflareError(f"HTTP {r.status_code}")
    return data["data"]


def buckets() -> dict[str, str]:
    """Bucket name -> app slug, production and staging."""
    out = {}
    for a in APPS:
        if a.r2_bucket:
            out[a.r2_bucket] = a.slug
            out[f"{a.r2_bucket}-staging"] = a.slug
    return out


def _fields(alias: str, bucket: str | None) -> str:
    """Requests by action, and (for one bucket) its latest storage sample. Without a bucket, a
    storage sample would be the largest bucket's, not the account's: the account's storage is the
    sum of the buckets'."""
    b = f', bucketName: "{bucket}"' if bucket else ""
    ops = f"""
      {alias}_ops: r2OperationsAdaptiveGroups(limit: 1000, filter: {{datetime_geq: $start, datetime_leq: $end{b}}}) {{
        sum {{ requests }}
        dimensions {{ actionType }}
      }}"""
    if not bucket:
        return ops
    return ops + f"""
      {alias}_store: r2StorageAdaptiveGroups(limit: 1, filter: {{datetime_geq: $start, datetime_leq: $end{b}}}, orderBy: [datetime_DESC]) {{
        max {{ objectCount payloadSize metadataSize }}
        dimensions {{ datetime }}
      }}"""


def _query(names: list[str]) -> str:
    fields = _fields("total", None) + "".join(_fields(f"b{i}", n) for i, n in enumerate(names))
    return ("query R2($account: string!, $start: Time, $end: Time) {\n  viewer {\n"
            "    accounts(filter: {accountTag: $account}) {" + fields + "\n    }\n  }\n}")


def _usage(acc: dict, alias: str) -> dict:
    a = b = 0
    for g in acc.get(f"{alias}_ops") or []:
        n = int(g["sum"]["requests"] or 0)
        kind = g["dimensions"]["actionType"]
        if kind in CLASS_A:
            a += n
        elif kind in CLASS_B:
            b += n
    store = (acc.get(f"{alias}_store") or [{}])[0].get("max") or {}
    size = float(store.get("payloadSize") or 0) + float(store.get("metadataSize") or 0)
    return {"storedGb": round(size / GB, 6), "objects": int(store.get("objectCount") or 0),
            "classA": a, "classB": b}


def _read(post: Post, account: str, names: list[str], start: datetime, end: datetime) -> dict[str, dict]:
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    data = post(_query(names), {"account": account, "start": iso(start), "end": iso(end)})
    accounts = (data.get("viewer") or {}).get("accounts") or []
    if not accounts:
        raise CloudflareError("account not found (CLOUDFLARE_ACCOUNT_ID)")
    acc = accounts[0]
    out = {n: _usage(acc, f"b{i}") for i, n in enumerate(names)}
    total = _usage(acc, "total")
    total["storedGb"] = round(sum(out[n]["storedGb"] for n in names), 6)
    total["objects"] = sum(out[n]["objects"] for n in names)
    out[""] = total
    return out


def _sum(rows: list[dict]) -> dict:
    return {k: sum(r[k] for r in rows) for k in ("storedGb", "objects", "classA", "classB")}


def _list_cost(u: dict, month_fraction: float) -> float:
    """List price, no free tier: storage for the part of the month so far, requests as counted."""
    return u["storedGb"] * PRICE_STORAGE * month_fraction + u["classA"] * PRICE_A + u["classB"] * PRICE_B


def collect_cloudflare(range_key: str, *, account: str | None = None, token: str | None = None,
                       post: Post | None = None, now: datetime | None = None) -> dict:
    """Per app over the range: storage now (GB, objects) and Class A / B requests; and the month
    so far (UTC calendar month, R2's billing month): requests, list cost, and the account's cost
    after the free tier."""
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip() if account is None else account
    token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip() if token is None else token
    now = now or datetime.now(timezone.utc)
    out = {"range": range_key, "connected": bool(account and token), "apps": [], "other": None,
           "month": None, "errors": []}
    if not out["connected"]:
        return out
    post = post or (lambda q, v: graphql(token, {"query": q, "variables": v}))
    names = sorted(buckets())
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    next_month = (month_start + timedelta(days=32)).replace(day=1)
    fraction = (now - month_start) / (next_month - month_start)
    try:
        in_range = _read(post, account, names, now - timedelta(hours=HOURS[range_key]), now)
        in_month = _read(post, account, names, month_start, now)
    except CloudflareError as e:
        out["errors"].append(str(e))
        return out

    owner = buckets()
    for a in APPS:
        mine = [n for n in names if owner[n] == a.slug]
        if not mine:
            continue
        rows = [{"bucket": n, **in_range[n]} for n in mine]
        month = _sum([in_month[n] for n in mine])
        out["apps"].append({
            "slug": a.slug, "name": a.name, "color": a.color,
            **_sum(rows), "buckets": rows,
            "monthClassA": month["classA"], "monthClassB": month["classB"],
            "monthListCost": round(_list_cost(month, fraction), 6),
        })
    # Buckets that are no app's: the account's requests less the apps' (never below zero); their
    # storage is not known (see _fields).
    total = in_range[""]
    other = {k: max(0, round(total[k] - sum(in_range[n][k] for n in names), 6)) for k in total}
    out["other"] = other if any(other.values()) else None
    m = in_month[""]
    billable = {
        "storedGb": max(0.0, m["storedGb"] - FREE_STORAGE_GB),
        "classA": max(0, m["classA"] - FREE_A), "classB": max(0, m["classB"] - FREE_B),
    }
    out["month"] = {
        "start": month_start.date().isoformat(),
        "storedGb": m["storedGb"], "classA": m["classA"], "classB": m["classB"],
        "listCost": round(_list_cost(m, fraction), 6),
        # The free tier's storage is per GB-month: billable storage counts for the month so far.
        "cost": round(_list_cost({**billable, "objects": 0}, fraction), 6),
        "free": {"storedGb": FREE_STORAGE_GB, "classA": FREE_A, "classB": FREE_B},
    }
    return out
