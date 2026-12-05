"""Platform: what every app uses on Railway (CPU, memory, volumes, network) and what it costs.

Runs as the private service `private-platform`: no public domain; the website's nginx shows it
at private.learnfromdata.ai/admin/usage/app/ after the Google login, with X-Private-Gate.
Reads Railway's public API with RAILWAY_API_TOKEN (queries only), cached for a few minutes.

Also OpenAI usage and cost per app (/api/llm), read from each app (app/llm.py); public too,
with the same rules (cached, no forced fetch, errors without detail).

Also public, at learnfromdata.ai/usage/app/: nginx's private server marks its requests with
X-Usage-Scope: admin; every other request gets public_view() (no bill, no ids, private services
as one row) and never forces a fresh fetch, so visitors cannot drive calls to Railway.
"""
import hashlib
import hmac
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .code import CODE_RANGES, store as code_store, summarize as code_summary
from .data import RANGES, collect, public_view
from .gcp import collect_google
from .llm import collect_llm
from .railway import Railway, RailwayError

ROOT = Path(__file__).resolve().parent
GATE_SECRET = os.getenv("PRIVATE_GATE_SECRET", "")
WEBHOOK_PATH = "/api/github/webhook"
CACHE_SECONDS = 300
RETRY_SECONDS = 30  # a partial result (a project failed) is kept only briefly

app = FastAPI(title="Platform", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def require_gate(request: Request, call_next):
    if request.url.path == "/health":
        return PlainTextResponse("ok")
    if GATE_SECRET and not hmac.compare_digest(request.headers.get("x-private-gate", ""), GATE_SECRET):
        return PlainTextResponse("Forbidden", status_code=403)
    if request.method not in ("GET", "HEAD") and not (request.method == "POST" and request.url.path == WEBHOOK_PATH):
        return PlainTextResponse("Method not allowed", status_code=405)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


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
    return JSONResponse({**data, "scope": "admin"} if admin else public_view(data))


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
        return JSONResponse({**data, "scope": "admin"})
    errors = ["some apps could not be read"] if data["errors"] else []
    return JSONResponse({**data, "errors": errors})


_google_cache: dict[str, tuple[float, dict]] = {}


@app.get("/api/google")
def google_usage(request: Request, range: str = "7d", fresh: bool = False) -> JSONResponse:
    """Google Cloud cost per app (Cloud Billing export). Visitors get the cached data, no project ids."""
    admin = is_admin(request)
    fresh = fresh and admin
    if range not in RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(RANGES))
    with _lock:
        hit = _google_cache.get(range)
        ttl = RETRY_SECONDS if hit and hit[1]["errors"] else CACHE_SECONDS
        cached = hit[1] if hit and not fresh and time.time() - hit[0] < ttl else None
    data = cached or collect_google(range)
    if cached is None:
        with _lock:
            _google_cache[range] = (time.time(), data)
    if admin:
        return JSONResponse({**data, "scope": "admin"})
    return JSONResponse({
        **data,
        "apps": [{k: v for k, v in a.items() if k != "projects"} for a in data["apps"]],
        "otherProjects": [],
        "errors": ["Google billing could not be read"] if data["errors"] else [],
    })


# ---- GitHub: lines of code per app over time, from each app's git history (app/code.py). Public.
@app.on_event("startup")
def start_code_sync() -> None:
    if os.getenv("CODE_SYNC", "1") != "0":
        code_store.start()


_code_cache: dict[str, tuple[int, dict]] = {}


@app.get("/api/code")
def code(range: str = "30d") -> JSONResponse:
    if range not in CODE_RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(CODE_RANGES))
    code_store.start()
    with _lock:
        hit = _code_cache.get(range)
    # New commits change the version; otherwise recompute at most every 5 minutes (the day moves on).
    if hit and hit[0] == code_store.version and time.time() - hit[1]["_at"] < CACHE_SECONDS:
        data = hit[1]
    else:
        data = {**code_summary(code_store, range), "_at": time.time()}
        with _lock:
            _code_cache[range] = (code_store.version, data)
    return JSONResponse({k: v for k, v in data.items() if k != "_at"})


@app.post(WEBHOOK_PATH)
async def github_webhook(request: Request) -> PlainTextResponse:
    """GitHub push webhook: read the new commits now instead of at the next poll."""
    secret = os.getenv("GITHUB_WEBHOOK_SECRET", "")
    body = await request.body()
    sent = request.headers.get("x-hub-signature-256", "")
    want = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    if not secret or not hmac.compare_digest(sent, want):
        return PlainTextResponse("Forbidden", status_code=403)
    if request.headers.get("x-github-event") in ("push", "ping"):
        code_store.start()
        code_store.poke()
    return PlainTextResponse("ok", status_code=202)
