"""Platform: what every app uses on Railway (CPU, memory, volumes, network) and what it costs.

Runs as the private service `private-platform`: no public domain; the website's nginx shows it
at private.learnfromdata.ai/admin/usage/app/ after the Google login, with X-Private-Gate.
Reads Railway's public API with RAILWAY_API_TOKEN (queries only), cached for a few minutes.
"""
import hmac
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .data import RANGES, collect
from .railway import Railway, RailwayError

ROOT = Path(__file__).resolve().parent
GATE_SECRET = os.getenv("PRIVATE_GATE_SECRET", "")
CACHE_SECONDS = 300
RETRY_SECONDS = 30  # a partial result (a project failed) is kept only briefly

app = FastAPI(title="Platform", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def require_gate(request: Request, call_next):
    if request.url.path == "/health":
        return PlainTextResponse("ok")
    if GATE_SECRET and not hmac.compare_digest(request.headers.get("x-private-gate", ""), GATE_SECRET):
        return PlainTextResponse("Forbidden", status_code=403)
    if request.method not in ("GET", "HEAD"):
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


@app.get("/api/usage")
def usage(range: str = "7d", fresh: bool = False) -> JSONResponse:
    if range not in RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(RANGES))
    with _lock:
        hit = _cache.get(range)
        ttl = RETRY_SECONDS if hit and hit[1]["errors"] else CACHE_SECONDS
        if hit and not fresh and time.time() - hit[0] < ttl:
            return JSONResponse(hit[1])
        try:
            data = collect(railway(), range)
        except RailwayError as e:
            raise HTTPException(502, str(e)) from e
        _cache[range] = (time.time(), data)
        return JSONResponse(data)
