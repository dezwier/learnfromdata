"""Gather Railway's numbers into one view: per app, per service, over a time range, with cost."""
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from .apps import APPS, PROJECTS, app_for
from .pricing import USAGE_MEASUREMENTS, cost
from .railway import Railway, RailwayError

SERIES = ["CPU_USAGE", "MEMORY_USAGE_GB", "DISK_USAGE_GB", "NETWORK_TX_GB"]
# range -> (length, seconds between points): about 150-250 points per line
RANGES = {
    "24h": (timedelta(hours=24), 600),
    "7d": (timedelta(days=7), 3600),
    "30d": (timedelta(days=30), 3 * 3600),
}


def _services(projects: list[dict]) -> dict[str, dict]:
    """service id -> {id, name, project, app}"""
    out = {}
    for project in projects:
        for edge in project["services"]["edges"]:
            node = edge["node"]
            app = app_for(project["id"], node["name"])
            if app:
                out[node["id"]] = {"id": node["id"], "name": node["name"], "project": project["name"], "app": app.slug}
    return out


def _environments(projects: list[dict]) -> dict[str, str]:
    return {e["node"]["id"]: e["node"]["name"] for p in projects for e in p["environments"]["edges"]}


def _add(series: dict, ts: int, value: float, step: int) -> None:
    bucket = ts - ts % step
    series[bucket] = series.get(bucket, 0.0) + value


# Billing-period totals do not depend on the chart range: kept per project for a while, so
# switching ranges only fetches the time series again.
TOTALS_SECONDS = 600
_totals: dict[str, tuple[float, list, list]] = {}
_totals_lock = threading.Lock()


def _project_totals(railway: Railway, project_id: str, period_start: datetime, now: datetime) -> tuple[list, list]:
    with _totals_lock:
        hit = _totals.get(project_id)
        if hit and time.time() - hit[0] < TOTALS_SECONDS:
            return hit[1], hit[2]
    usage = railway.usage(project_id, USAGE_MEASUREMENTS, period_start, now)
    estimate = railway.estimated_usage(project_id, USAGE_MEASUREMENTS)
    with _totals_lock:
        _totals[project_id] = (time.time(), usage, estimate)
    return usage, estimate


def collect(railway: Railway, range_key: str, now: datetime | None = None) -> dict:
    span, step = RANGES[range_key]
    now = now or datetime.now(timezone.utc)
    start = now - span
    errors: list[str] = []

    projects = railway.projects(PROJECTS)
    services = _services(projects)
    envs = _environments(projects)
    workspace_id = next((p["workspaceId"] for p in projects if p.get("workspaceId")), None)
    billing = railway.billing(workspace_id) if workspace_id else None
    period = (billing or {}).get("customer", {}).get("billingPeriod") or {}
    period_start = datetime.fromisoformat(period["start"].replace("Z", "+00:00")) if period.get("start") else now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    # One query at a time: Railway allows only 16 concurrent usage queries per token, and each
    # measurement in a query counts.
    names = {p["id"]: p["name"] for p in projects}
    results = []
    for project_id in PROJECTS:
        try:
            metrics = railway.metrics(project_id, SERIES, start, now, step)
            usage, estimate = _project_totals(railway, project_id, period_start, now)
            results.append((project_id, metrics, usage, estimate))
        except RailwayError as e:
            errors.append(f"{names.get(project_id, project_id)}: {e}")
            results.append((project_id, [], [], []))

    # time series: per service (and environment), then summed per app
    service_series: dict[tuple[str, str], dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    app_series: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    month_cost: dict[tuple[str, str], float] = defaultdict(float)  # per (service, environment), period so far
    project_month: dict[str, float] = defaultdict(float)
    app_project_month: dict[tuple[str, str], float] = defaultdict(float)  # (app, project), period so far
    project_estimate: dict[str, float] = {}
    for project_id, metrics, usage, estimate in results:
        for row in metrics:
            sid = row["tags"].get("serviceId")
            if sid not in services:
                continue
            key = (sid, row["tags"].get("environmentId") or "")
            for point in row["values"]:
                _add(service_series[key][row["measurement"]], point["ts"], point["value"], step)
                _add(app_series[services[sid]["app"]][row["measurement"]], point["ts"], point["value"], step)
        for row in usage:
            sid = row["tags"].get("serviceId")
            dollars = cost(row["measurement"], row["value"])
            project_month[project_id] += dollars
            if sid in services:
                month_cost[(sid, row["tags"].get("environmentId") or "")] += dollars
                app_project_month[(services[sid]["app"], project_id)] += dollars
        project_estimate[project_id] = sum(cost(r["measurement"], r["estimatedValue"]) for r in estimate)

    def points(series: dict[int, float]) -> list[list[float]]:
        return [[ts, round(v, 6)] for ts, v in sorted(series.items())]

    apps_out = []
    for app in APPS:
        app_month = sum(v for (sid, _), v in month_cost.items() if services[sid]["app"] == app.slug)
        # Railway estimates per project; share each project's estimate by what each app used there
        # so far (an app can span two projects while it moves; a project nobody used yet goes to its app).
        projected = 0.0
        for project_id, estimate in project_estimate.items():
            if project_month[project_id]:
                projected += estimate * app_project_month[(app.slug, project_id)] / project_month[project_id]
            elif project_id == app.project_id:
                projected += estimate
        rows = []
        for (sid, env_id), measures in service_series.items():
            if services[sid]["app"] != app.slug:
                continue
            rows.append({
                "id": sid, "name": services[sid]["name"], "environment": envs.get(env_id, ""), "envKey": env_id,
                "series": {m: points(measures.get(m, {})) for m in SERIES},
            })
        # services (per environment) that cost something but have no samples in the range
        for (sid, env_id) in month_cost:
            if services[sid]["app"] == app.slug and (sid, env_id) not in service_series:
                rows.append({"id": sid, "name": services[sid]["name"], "environment": envs.get(env_id, ""),
                             "envKey": env_id, "series": {m: [] for m in SERIES}})
        for r in rows:
            r["monthCost"] = round(month_cost.get((r["id"], r.pop("envKey")), 0.0), 4)
        rows.sort(key=lambda r: (-r["monthCost"], r["name"], r["environment"]))
        apps_out.append({
            "slug": app.slug, "name": app.name, "color": app.color, "project": next(
                (p["name"] for p in projects if p["id"] == app.project_id), ""),
            "monthCost": round(app_month, 4),
            "projectedCost": round(projected, 4),
            "series": {m: points(app_series[app.slug].get(m, {})) for m in SERIES},
            "services": rows,
        })

    customer = (billing or {}).get("customer") or {}
    return {
        "generatedAt": now.isoformat(),
        "range": range_key,
        "step": step,
        "billing": {
            "workspace": (billing or {}).get("name"),
            "plan": (billing or {}).get("plan"),
            "periodStart": period.get("start"),
            "periodEnd": period.get("end"),
            "currentUsage": customer.get("currentUsage"),
        },
        "apps": apps_out,
        "errors": errors,
    }


# ---- The public view (learnfromdata.ai/usage/): no bill, no Railway ids, and the services that
# only exist for the private apps (login, accounting, admin UIs, this one) as one row.
PUBLIC_SERVICES = {"learnfromdata": {"learnfromdata-web"}}
PRIVATE_ROW = "Private apps"


def _merge(rows: list[dict]) -> dict:
    series: dict[str, dict[int, float]] = defaultdict(dict)
    for r in rows:
        for m, pts in r["series"].items():
            for ts, v in pts:
                series[m][ts] = series[m].get(ts, 0.0) + v
    return {
        "name": PRIVATE_ROW, "environment": "",
        "series": {m: [[ts, round(v, 6)] for ts, v in sorted(series.get(m, {}).items())] for m in SERIES},
        "monthCost": round(sum(r["monthCost"] for r in rows), 4),
    }


def public_view(full: dict) -> dict:
    apps = []
    for a in full["apps"]:
        shown = PUBLIC_SERVICES.get(a["slug"])
        keep = [s for s in a["services"] if shown is None or s["name"] in shown]
        hidden = [s for s in a["services"] if shown is not None and s["name"] not in shown]
        services = [{k: v for k, v in s.items() if k != "id"} for s in keep]
        if hidden:
            services.append(_merge(hidden))
        services.sort(key=lambda r: (-r["monthCost"], r["name"], r["environment"]))
        apps.append({**a, "services": services})
    return {
        "generatedAt": full["generatedAt"],
        "range": full["range"],
        "step": full["step"],
        "scope": "public",
        "billing": {"periodStart": full["billing"]["periodStart"], "periodEnd": full["billing"]["periodEnd"]},
        "apps": apps,
        "errors": ["some projects could not be read"] if full["errors"] else [],
    }
