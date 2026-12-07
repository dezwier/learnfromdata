"""App Monitoring (service `private-platform`): what every app uses on Railway (CPU, memory, volumes, network) and what it costs.

Runs as the private service `private-platform`: no public domain; the website's nginx shows it
at private.learnfromdata.ai/admin/usage/app/ after the Google login, with X-Private-Gate.
Reads Railway's public API with RAILWAY_API_TOKEN (queries only), cached for a few minutes.

Also OpenAI usage and cost per app (/api/llm), read from each app (app/llm.py); public too,
with the same rules (cached, no forced fetch, errors without detail).

Also public, at learnfromdata.ai/usage/app/: nginx's private server marks its requests with
X-Usage-Scope: admin; every other request gets public_view() (no bill, no ids, private services
as one row) and never forces a fresh fetch, so visitors cannot drive calls to Railway.
"""
import hmac
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from lfd_feedback import router as feedback_router

from .data import RANGES, collect, public_view
from .fx import eur_per_usd
from .gcp import KINDS, collect_google
from .llm import collect_llm
from .railway import Railway, RailwayError

ROOT = Path(__file__).resolve().parent
GATE_SECRET = os.getenv("PRIVATE_GATE_SECRET", "")
CACHE_SECONDS = 300
RETRY_SECONDS = 30  # a partial result (a project failed) is kept only briefly

app = FastAPI(title="Platform", docs_url=None, redoc_url=None, openapi_url=None)


FEEDBACK_PATH = "/api/feedback"
# Public: the website's contact forms and every app post here (any origin: web builds of the apps).
_FEEDBACK_CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "86400",
}


@app.middleware("http")
async def require_gate(request: Request, call_next):
    if request.url.path == "/health":
        return PlainTextResponse("ok")
    if GATE_SECRET and not hmac.compare_digest(request.headers.get("x-private-gate", ""), GATE_SECRET):
        return PlainTextResponse("Forbidden", status_code=403)
    feedback = request.url.path == FEEDBACK_PATH
    if feedback and request.method == "OPTIONS":
        return PlainTextResponse("", status_code=204, headers=_FEEDBACK_CORS)
    if request.method not in ("GET", "HEAD") and not (feedback and request.method == "POST"):
        return PlainTextResponse("Method not allowed", status_code=405)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    if feedback:
        response.headers.update(_FEEDBACK_CORS)
    return response


# Feedback from the website and the apps, mailed with the FEEDBACK_* variables (shared/feedback).
app.include_router(feedback_router(), prefix="/api")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


def railway() -> Railway:
    return Railway(os.getenv("RAILWAY_API_TOKEN", "").strip())


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


def is_admin(request: Request) -> bool:
    return request.headers.get("x-usage-scope", "") == "admin"


@app.get("/api/usage")
def usage(request: Request, range: str = "7d", fresh: bool = False) -> JSONResponse:
    admin = is_admin(request)
    fresh = fresh and admin
    if range not in RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(RANGES))
    with _lock:
        hit = _cache.get(range)
        ttl = RETRY_SECONDS if hit and hit[1]["errors"] else CACHE_SECONDS
        if hit and not fresh and time.time() - hit[0] < ttl:
            data = hit[1]
        else:
            try:
                data = collect(railway(), range)
            except RailwayError as e:
                raise HTTPException(502, str(e) if admin else "Railway could not be read") from e
            _cache[range] = (time.time(), data)
    out = {**data, "scope": "admin"} if admin else public_view(data)
    return JSONResponse({**out, "fx": eur_per_usd()})


_llm_cache: dict[str, tuple[float, dict]] = {}


@app.get("/api/llm")
def llm_usage(request: Request, range: str = "7d", fresh: bool = False) -> JSONResponse:
    """OpenAI usage per app, feature and model. Visitors get the cached data, errors without detail."""
    admin = is_admin(request)
    fresh = fresh and admin
    if range not in RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(RANGES))
    with _lock:
        hit = _llm_cache.get(range)
        ttl = RETRY_SECONDS if hit and hit[1]["errors"] else CACHE_SECONDS
        cached = hit[1] if hit and not fresh and time.time() - hit[0] < ttl else None
    data = cached or collect_llm(range)
    if cached is None:
        with _lock:
            _llm_cache[range] = (time.time(), data)
    if admin:
        return JSONResponse({**data, "scope": "admin", "fx": eur_per_usd()})
    errors = ["some apps could not be read"] if data["errors"] else []
    return JSONResponse({**data, "errors": errors, "fx": eur_per_usd()})


_google_cache: dict[str, tuple[float, dict]] = {}


@app.get("/api/google")
def google_usage(request: Request, range: str = "7d", kind: str | None = None, fresh: bool = False) -> JSONResponse:
    """Google Cloud cost per app (Cloud Billing export); kind=ai or hosting keeps only those
    services. Visitors get the cached data, no project ids."""
    admin = is_admin(request)
    fresh = fresh and admin
    if range not in RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(RANGES))
    if kind is not None and kind not in KINDS:
        raise HTTPException(400, "kind must be one of " + ", ".join(KINDS))
    key = f"{range}:{kind or ''}"
    with _lock:
        hit = _google_cache.get(key)
        ttl = RETRY_SECONDS if hit and hit[1]["errors"] else CACHE_SECONDS
        cached = hit[1] if hit and not fresh and time.time() - hit[0] < ttl else None
    data = cached or collect_google(range, kind)
    if cached is None:
        with _lock:
            _google_cache[key] = (time.time(), data)
    if admin:
        return JSONResponse({**data, "scope": "admin", "fx": eur_per_usd()})
    return JSONResponse({
        **data,
        "apps": [{k: v for k, v in a.items() if k != "projects"} for a in data["apps"]],
        # Other Cloud projects as one row, without their ids.
        "otherProjects": (
            [{"project": "Other Cloud projects", "cost": round(sum(o["cost"] for o in data["otherProjects"]), 4)}]
            if data["otherProjects"] else []
        ),
        "errors": ["Google billing could not be read"] if data["errors"] else [],
        "fx": eur_per_usd(),
    })
