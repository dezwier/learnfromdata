"""App Monitoring (service `private-platform`): what every app uses and what it costs, on Railway
(CPU, memory, volumes, network), Cloudflare R2 (app/cloudflare.py), OpenAI (app/llm.py) and Google
Cloud (app/gcp.py); and the Status view: what each app runs where, and whether it is up (app/status.py).

Runs as the private service `private-platform`: no public domain; the website's nginx shows it,
public, at learnfromdata.ai/monitoring/app/, with X-Private-Gate. One view for everyone: the bill
and every service by name, no provider ids, always from a cache of a few minutes (nobody can force
a fetch, so visitors cannot drive calls to the providers), errors without detail (logged here).
"""
import hmac
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from lfd_feedback import RateLimit
from lfd_feedback import router as feedback_router

from .cloudflare import collect_cloudflare
from .data import RANGES, collect, public_view
from .fx import eur_per_usd
from .gcp import KINDS, collect_google
from .image_proxy import ProxyError, fetch_image, host_of
from .llm import collect_llm
from .railway import Railway
from .status import collect_repos, collect_services, collect_stores, github

# uvicorn's own logger: it is the one that reaches the service's log in production.
log = logging.getLogger("uvicorn.error")
ROOT = Path(__file__).resolve().parent
GATE_SECRET = os.getenv("PRIVATE_GATE_SECRET", "")
CACHE_SECONDS = 300
RETRY_SECONDS = 30  # a partial result (a project failed) is kept only briefly


class Fresh:
    """The last result at once, refreshed in the background once it is older than `ttl` (`retry`
    when it had errors), one refresh at a time. Nobody waits for the providers except the very
    first request after a start, and nobody can make them be called more often."""

    def __init__(self, fetch, ttl: float, retry: float = RETRY_SECONDS):
        self.fetch, self.ttl, self.retry = fetch, ttl, retry
        self.value: dict | None = None
        self.at = 0.0
        self.busy = False
        self.lock = threading.Lock()
        self.first = threading.Lock()  # the first fetch: concurrent requests wait for the same one

    def _refresh(self) -> None:
        try:
            value = self.fetch()
        except Exception as e:  # noqa: BLE001 - keep the last result; the log says why
            print(f"WARNING refresh: {e!r}", flush=True)
            value = None
        with self.lock:
            if value is not None:
                self.value, self.at = value, time.time()
            self.busy = False

    def refresh_later(self) -> None:
        with self.lock:
            if self.busy:
                return
            self.busy = True
        threading.Thread(target=self._refresh_bg, daemon=True).start()

    def _refresh_bg(self) -> None:
        if self.value is None:
            with self.first:  # a request arriving meanwhile waits for this fetch, not a second one
                self._refresh()
        else:
            self._refresh()

    def get(self) -> dict | None:
        with self.lock:
            value, age = self.value, time.time() - self.at
        if value is None:
            with self.first:
                if self.value is None:
                    with self.lock:
                        self.busy = True
                    self._refresh()
                return self.value
        if age >= (self.retry if value["errors"] else self.ttl):
            self.refresh_later()
        return value


class FreshMap:
    """One Fresh per key (a range, a range and kind), made on first use: each key's result comes
    at once after its first fetch, and one slow provider never holds up another's requests."""

    def __init__(self, fetch, ttl: float = CACHE_SECONDS):
        self.fetch, self.ttl = fetch, ttl
        self.items: dict[str, Fresh] = {}
        self.lock = threading.Lock()

    def get(self, key: str, *args) -> dict | None:
        with self.lock:
            item = self.items.get(key)
            if item is None:
                item = self.items[key] = Fresh(lambda: self.fetch(*args), self.ttl)
        return item.get()

    def warm(self, key: str, *args) -> None:
        """Start fetching `key` in the background (at start), so the first visitor need not wait."""
        with self.lock:
            item = self.items.get(key)
            if item is None:
                item = self.items[key] = Fresh(lambda: self.fetch(*args), self.ttl)
        if item.value is None:
            item.refresh_later()

    def clear(self) -> None:  # tests
        with self.lock:
            self.items.clear()



@asynccontextmanager
async def lifespan(_app):
    """Fetch every Status part, and each usage view's default range, once at start, so the first
    visitor after a deploy need not wait."""
    for part in STATUS_PARTS.values():
        part.refresh_later()
    _cache.warm("7d", "7d")
    _cloudflare_cache.warm("7d", "7d")
    _llm_cache.warm("7d", "7d")
    for kind in KINDS:
        _google_cache.warm(f"7d:{kind}", "7d", kind)
    yield


app = FastAPI(title="Platform", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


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
    path = request.url.path
    # Chart.js is a fixed vendored file: kept a week, not downloaded again for every tab and visit.
    # The page's own files are checked again each time (ETag); everything else is never stored.
    response.headers["Cache-Control"] = (
        "private, max-age=604800" if path.endswith("/chart.umd.min.js")
        else "no-cache" if path.startswith("/static/")
        else "no-store"
    )
    if feedback:
        response.headers.update(_FEEDBACK_CORS)
    return response


# Feedback from the website and the apps, mailed with the FEEDBACK_* variables (shared/feedback).
app.include_router(feedback_router(), prefix="/api")


_image_rate = RateLimit(limit=20, window=60)
_image_slots = threading.BoundedSemaphore(8)  # fetches in flight, whoever asks


class _HideImageProxy(logging.Filter):
    """The pasted URL is in the query string: keep it out of uvicorn's access log."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "/api/image-proxy" not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(_HideImageProxy())


@app.get("/api/image-proxy")
def image_proxy(request: Request, url: str = "") -> Response:
    """A pasted photo URL fetched for the browser (app/image_proxy.py); public through nginx.
    Logs only the host and the resulting status."""
    host = host_of(url)
    # nginx sets X-Client-IP from the last (edge-added, unforgeable) X-Forwarded-For entry.
    client = (request.headers.get("x-client-ip") or "").strip() or (
        (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    ) or (request.client.host if request.client else "unknown")
    try:
        busy = ProxyError("Too many links at once, try again in a minute.", 429)
        if not _image_rate.allow(client):
            raise busy
        if not _image_slots.acquire(blocking=False):
            raise busy
        try:
            jpeg = fetch_image(url)
        finally:
            _image_slots.release()
    except ProxyError as e:
        log.info("image-proxy host=%s status=%s", host, e.status)
        return JSONResponse({"error": e.message}, status_code=e.status, headers={"Cache-Control": "no-store"})
    log.info("image-proxy host=%s status=200", host)
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

_cache = FreshMap(lambda r: collect(railway(), r))


def railway() -> Railway:
    return Railway(os.getenv("RAILWAY_API_TOKEN", "").strip())


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


# Everyone gets the same view (learnfromdata.ai/monitoring/): always from the cache (no forced
# fetch, so visitors cannot drive calls to the providers), errors without detail (logged here).


def _hidden(errors: list[str], message: str) -> list[str]:
    for e in errors:
        print(f"WARNING {e}", flush=True)  # the service's log (no logging config here)
    return [message] if errors else []


@app.get("/api/usage")
def usage(range: str = "7d") -> JSONResponse:
    if range not in RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(RANGES))
    data = _cache.get(range, range)
    if data is None:
        raise HTTPException(502, "Railway could not be read")
    out = public_view(data)
    return JSONResponse({**out, "errors": _hidden(data["errors"], "some projects could not be read"), "fx": eur_per_usd()})


_llm_cache = FreshMap(lambda r: collect_llm(r))


@app.get("/api/llm")
def llm_usage(range: str = "7d") -> JSONResponse:
    """OpenAI usage per app, feature and model."""
    if range not in RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(RANGES))
    data = _llm_cache.get(range, range)
    if data is None:
        raise HTTPException(502, "OpenAI usage could not be read")
    return JSONResponse({**data, "errors": _hidden(data["errors"], "some apps could not be read"), "fx": eur_per_usd()})


_google_cache = FreshMap(lambda r, k: collect_google(r, k))


@app.get("/api/google")
def google_usage(range: str = "7d", kind: str | None = None) -> JSONResponse:
    """Google Cloud cost per app (Cloud Billing export); kind=ai or hosting keeps only those
    services. No project ids."""
    if range not in RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(RANGES))
    if kind is not None and kind not in KINDS:
        raise HTTPException(400, "kind must be one of " + ", ".join(KINDS))
    data = _google_cache.get(f"{range}:{kind or ''}", range, kind)
    if data is None:
        raise HTTPException(502, "Google billing could not be read")
    return JSONResponse({
        **data,
        "apps": [{k: v for k, v in a.items() if k != "projects"} for a in data["apps"]],
        # Other Cloud projects as one row, without their ids.
        "otherProjects": (
            [{"project": "Other Cloud projects", "cost": round(sum(o["cost"] for o in data["otherProjects"]), 4)}]
            if data["otherProjects"] else []
        ),
        "errors": _hidden(data["errors"], "Google billing could not be read"),
        "fx": eur_per_usd(),
    })


_cloudflare_cache = FreshMap(lambda r: collect_cloudflare(r))


@app.get("/api/cloudflare")
def cloudflare_usage(range: str = "7d") -> JSONResponse:
    """Cloudflare R2 per app: storage, objects, requests, and the month's cost (app/cloudflare.py)."""
    if range not in RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(RANGES))
    data = _cloudflare_cache.get(range, range)
    if data is None:
        raise HTTPException(502, "Cloudflare could not be read")
    return JSONResponse({**data, "errors": _hidden(data["errors"], "Cloudflare could not be read"), "fx": eur_per_usd()})



# Status (the Status view), in three parts the page asks for at once and shows as each comes:
# services (Railway, health) every minute, repos (GitHub) every 3 minutes, stores every 5.
STATUS_PARTS = {
    "services": Fresh(lambda: collect_services(railway(), github()), 60),
    "repos": Fresh(lambda: collect_repos(github()), 180),
    "stores": Fresh(lambda: collect_stores(github()), 300),
}


@app.get("/api/status/{part}")
def status(part: str) -> JSONResponse:
    """One part of the Status view: services, repos or stores."""
    if part not in STATUS_PARTS:
        raise HTTPException(404, "part must be one of " + ", ".join(STATUS_PARTS))
    data = STATUS_PARTS[part].get()
    if data is None:
        raise HTTPException(502, "could not be read")
    return JSONResponse({**data, "errors": _hidden(data["errors"], "some sources could not be read")})
