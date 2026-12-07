"""Google Cloud cost per app, from the Cloud Billing export to BigQuery.

Google bills per Cloud project, so each app lists its Cloud projects (app/apps.py). The
"Archipelago" billing account exports standard usage cost to the BigQuery table named in
GOOGLE_BILLING_TABLE (project.dataset.gcp_billing_export_v1_<account id>); the service account
in GOOGLE_BILLING_CREDENTIALS (its JSON key, raw or base64) may only read that dataset and run
query jobs. Cost here is cost plus credits (free tier, promotions), in the account's currency.
"""
from __future__ import annotations

import base64
import json
import os
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Callable

from .apps import APPS

DAYS = {"24h": 1, "7d": 7, "30d": 30}
SCOPE = "https://www.googleapis.com/auth/bigquery.readonly"
TABLE_PATTERN = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]\.[A-Za-z0-9_]+\.[A-Za-z0-9_]+$")

Query = Callable[[str, str, list[dict]], list[dict]]

SQL = """
SELECT
  FORMAT_DATE('%F', DATE(usage_start_time, 'UTC')) AS day,
  project.id AS project,
  service.description AS service,
  sku.description AS sku,
  SUM(cost) + SUM(IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) AS c), 0)) AS cost,
  ANY_VALUE(currency) AS currency
FROM `{table}`
WHERE usage_start_time >= TIMESTAMP(@start)
GROUP BY day, project, service, sku
"""


# Google services that are AI models (shown under AI Models); every other service is hosting.
AI_SERVICE = re.compile(
    r"vertex ai|gemini|generative language|ai platform|text-to-speech|speech-to-text|"
    r"cloud speech|cloud vision|translat|natural language|document ai|video intelligence",
    re.IGNORECASE,
)
KINDS = ("ai", "hosting")


def kind_of(service: str) -> str:
    return "ai" if AI_SERVICE.search(service or "") else "hosting"


class BillingError(RuntimeError):
    pass


def _credentials_info() -> dict | None:
    raw = os.getenv("GOOGLE_BILLING_CREDENTIALS", "").strip()
    if not raw:
        return None
    if not raw.startswith("{"):
        raw = base64.b64decode(raw).decode()
    return json.loads(raw)


def bigquery_query(table: str, sql: str, params: list[dict]) -> list[dict]:
    """Run one query as the billing service account; rows as dicts."""
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account

    info = _credentials_info()
    if not info:
        raise BillingError("GOOGLE_BILLING_CREDENTIALS is not set")
    creds = service_account.Credentials.from_service_account_info(info, scopes=[SCOPE])
    project = table.split(".")[0]
    body = {"query": sql, "useLegacySql": False, "parameterMode": "NAMED",
            "queryParameters": params, "timeoutMs": 30000}
    try:
        r = AuthorizedSession(creds).post(
            f"https://bigquery.googleapis.com/bigquery/v2/projects/{project}/queries", json=body, timeout=40)
    except Exception as e:  # network, token
        raise BillingError(type(e).__name__) from None
    if r.status_code != 200:
        try:
            message = r.json()["error"]["message"]
        except Exception:
            message = f"HTTP {r.status_code}"
        raise BillingError(message)
    data = r.json()
    if not data.get("jobComplete", False):
        raise BillingError("query did not finish in time")
    names = [f["name"] for f in data["schema"]["fields"]]
    return [{n: c["v"] for n, c in zip(names, row["f"])} for row in data.get("rows", [])]


def _days(n: int, today: date) -> list[str]:
    return [(today - timedelta(days=i)).isoformat() for i in range(n - 1, -1, -1)]


def collect_google(range_key: str, kind: str | None = None, *, table: str | None = None, query: Query = bigquery_query,
                   now: datetime | None = None) -> dict:
    """Per app: daily cost, and totals per service and SKU, over the range's UTC days.

    kind "ai" keeps only AI model services (Gemini, Vertex AI, speech, ...), "hosting" the rest;
    None keeps everything."""
    n = DAYS[range_key]
    table = os.getenv("GOOGLE_BILLING_TABLE", "").strip() if table is None else table
    today = (now or datetime.now(timezone.utc)).date()
    days = _days(n, today)
    out = {"range": range_key, "kind": kind, "days": days, "connected": bool(table), "currency": None,
           "apps": [], "otherProjects": [], "otherDaily": [[d, 0.0] for d in days], "errors": []}
    if not table:
        return out
    if not TABLE_PATTERN.match(table):
        out["errors"].append("GOOGLE_BILLING_TABLE is not project.dataset.table")
        return out
    try:
        rows = query(table, SQL.format(table=table),
                     [{"name": "start", "parameterType": {"type": "STRING"}, "parameterValue": {"value": days[0]}}])
    except BillingError as e:
        out["errors"].append(str(e))
        return out

    project_app = {p: a for a in APPS for p in a.gcp_projects}
    daily: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    by: dict[str, dict[tuple[str, str], float]] = defaultdict(lambda: defaultdict(float))
    by_service: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    other: dict[str, float] = defaultdict(float)
    other_daily: dict[str, float] = defaultdict(float)
    for r in rows:
        if r["day"] not in days or (kind and kind_of(r["service"]) != kind):
            continue
        cost = float(r["cost"] or 0)
        out["currency"] = out["currency"] or r.get("currency")
        app = project_app.get(r["project"] or "")
        if not app:
            other[r["project"] or "(no project)"] += cost
            other_daily[r["day"]] += cost
            continue
        daily[app.slug][r["day"]] += cost
        by[app.slug][(r["service"] or "", r["sku"] or "")] += cost
        by_service[app.slug][r["service"] or ""][r["day"]] += cost
    for app in APPS:
        if not app.gcp_projects:
            continue
        breakdown = [{"service": s, "sku": k, "cost": round(v, 4)}
                     for (s, k), v in sorted(by[app.slug].items(), key=lambda kv: -kv[1])
                     if round(v, 4) != 0]
        out["apps"].append({
            "slug": app.slug, "name": app.name, "color": app.color, "projects": list(app.gcp_projects),
            "cost": round(sum(daily[app.slug].values()), 4),
            "daily": [[d, round(daily[app.slug].get(d, 0.0), 4)] for d in days],
            "dailyByService": {s: [[d, round(v.get(d, 0.0), 4)] for d in days]
                               for s, v in sorted(by_service[app.slug].items(), key=lambda kv: -sum(kv[1].values()))
                               if round(sum(v.values()), 4) != 0},
            "breakdown": breakdown,
        })
    # Cost on Cloud projects that are not an app's: counted in the all-apps total, never dropped.
    out["otherDaily"] = [[d, round(other_daily.get(d, 0.0), 4)] for d in days]
    out["otherProjects"] = [{"project": p, "cost": round(v, 4)} for p, v in sorted(other.items(), key=lambda kv: -kv[1])
                            if round(v, 4) != 0]
    return out
