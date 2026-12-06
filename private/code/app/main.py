"""Code Analysis: lines of code of every app over time, by part, language or feature.

Runs as the Railway service `private-code`: no public domain; the website's nginx shows it to
everyone at learnfromdata.ai/code/app/ (page /code/<slug>/), with X-Private-Gate. Read-only for
visitors; the one write is GitHub's push webhook, checked against GITHUB_WEBHOOK_SECRET.
The data comes from each app's git history (app/code.py).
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

from .code import CODE_RANGES, health_view
from .code import store as code_store
from .code import summarize as code_summary

ROOT = Path(__file__).resolve().parent
GATE_SECRET = os.getenv("PRIVATE_GATE_SECRET", "")
WEBHOOK_PATH = "/api/github/webhook"
CACHE_SECONDS = 300

app = FastAPI(title="Code Analysis", docs_url=None, redoc_url=None, openapi_url=None)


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

_lock = threading.Lock()
_cache: dict[str, tuple[int, dict]] = {}


@app.on_event("startup")
def start_code_sync() -> None:
    if os.getenv("CODE_SYNC", "1") != "0":
        code_store.start()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/code")
def code(range: str = "30d") -> JSONResponse:
    if range not in CODE_RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(CODE_RANGES))
    code_store.start()
    with _lock:
        hit = _cache.get(range)
    # New commits change the version; otherwise recompute at most every 5 minutes (the day moves on).
    if hit and hit[0] == code_store.version and time.time() - hit[1]["_at"] < CACHE_SECONDS:
        data = hit[1]
    else:
        data = {**code_summary(code_store, range), "_at": time.time()}
        with _lock:
            _cache[range] = (code_store.version, data)
    return JSONResponse({k: v for k, v in data.items() if k != "_at"})


@app.get("/api/health")
def health() -> JSONResponse:
    """Dead code, duplication and longest files of each app at its newest commit (app/health.py)."""
    code_store.start()
    return JSONResponse(health_view(code_store))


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
