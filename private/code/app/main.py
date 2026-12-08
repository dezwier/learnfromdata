"""Code Analysis: lines of code and code health of git repos over time, by part, language or feature.

Runs as the Railway service `private-code`: no public domain; the website's nginx shows it at
private.learnfromdata.ai/code/ (page /code/, the app in an iframe at /code/app/), with
X-Private-Gate, and X-User-Email from the learnfromdata.ai login (empty for visitors), like
Accounting:
- visitors see the studio's own apps as a demo;
- the owner (CODE_OWNERS) sees those same apps as their own, and can add more repos after them;
- anyone else who signs in adds GitHub repos of their own: public ones by name, private ones with
  a token (stored encrypted, app/repos.py). Until they add one, they see the demo.
The data comes from each repo's git history (app/code.py). Writes: adding and removing repos (only
from the private origin's own pages), GitHub's push webhook for the studio's apps (checked against
GITHUB_WEBHOOK_SECRET) and Stripe's webhook (lfd-billing, off for now: everything is free).
"""
import contextvars
import hashlib
import hmac
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from lfd_billing import Billing
from lfd_billing.router import WEBHOOK_PATH as BILLING_WEBHOOK_PATH

from . import code as codemod
from . import repos as user_repos
from .apps import APPS
from .code import CODE_RANGES, IDLE_SECONDS, USER_POLL_SECONDS, CodeStore, Repo, health_view
from .code import store as code_store
from .code import summarize as code_summary

# The owner can disconnect a studio app (the Your repos panel): it is then neither read nor shown.
code_store.off = user_repos.studio_off

ROOT = Path(__file__).resolve().parent
GATE_SECRET = os.getenv("PRIVATE_GATE_SECRET", "")
PRIVATE_ORIGIN = os.getenv("PRIVATE_ORIGIN", "https://private.learnfromdata.ai")
LOGIN_URL = os.getenv("CODE_LOGIN_URL", f"{PRIVATE_ORIGIN}/login?next=/code/")
APP_URL = os.getenv("CODE_APP_URL", f"{PRIVATE_ORIGIN}/code/")
OWNERS = {e.strip().lower() for e in os.getenv("CODE_OWNERS", "dewaele.desire@gmail.com").split(",") if e.strip()}
WEBHOOK_PATH = "/api/github/webhook"
CACHE_SECONDS = 300
# Colours for users' repos, in the order they were added.
COLORS = ["#c9962f", "#d0574b", "#5f9e6e", "#6f95c4", "#a77bc2", "#c27b4f", "#4fa3a5", "#9a8f5a", "#b5667f", "#7c8a99"]

app = FastAPI(title="Code Analysis", docs_url=None, redoc_url=None, openapi_url=None)
billing = Billing.from_env(app="code", default_db=os.getenv("BILLING_DB_DEFAULT", str(ROOT.parent / "data" / "billing.db")))


@dataclass
class Viewer:
    email: str  # "" for visitors
    mode: str  # "demo" | "owner" | "connected" | "local"
    store: CodeStore
    scope: str  # cache namespace: "studio", or one per user


_viewer: contextvars.ContextVar["Viewer | None"] = contextvars.ContextVar("viewer", default=None)
_users: dict[str, tuple[tuple, CodeStore]] = {}
_users_lock = threading.Lock()


def _scope(email: str) -> str:
    return "u" + hashlib.sha256(email.lower().encode()).hexdigest()[:16]


def user_store(email: str, rows: list[user_repos.UserRepo], shown_with: CodeStore | None = None) -> CodeStore:
    """One store per user, rebuilt when their repos (or tokens) change; clones stay on disk.
    The owner's is shown after the studio's apps (`shown_with`), in the colours after theirs."""
    scope = _scope(email)
    sig = (id(shown_with),) + tuple((r.id, r.github, hashlib.sha256(r.token.encode()).hexdigest()) for r in rows)
    offset = len(APPS) if shown_with else 0
    with _users_lock:
        hit = _users.get(scope)
        if hit and hit[0] == sig:
            return hit[1]
        if hit:
            hit[1].stop()
        store = CodeStore(repos=[
            Repo(f"r{r.id}", r.github.split("/")[-1], COLORS[(i + offset) % len(COLORS)], r.github, token=r.token,
                 folder=f"users/{scope}", private=r.private)
            for i, r in enumerate(rows)
        ], poll=USER_POLL_SECONDS, idle=IDLE_SECONDS, shown_with=shown_with)
        _users[scope] = (sig, store)
        return store


def resolve_viewer(request: Request) -> Viewer:
    if not GATE_SECRET:  # locally: the owner's view of the studio's apps
        return Viewer("local", "local", code_store, "studio")
    return resolve_viewer_from(request.headers.get("x-user-email", "").strip().lower())


def resolve_viewer_from(email: str) -> Viewer:
    rows = user_repos.list_for(email) if email else []
    if email and email in OWNERS:
        if rows:
            return Viewer(email, "owner", user_store(email, rows, shown_with=code_store), _scope(email))
        return Viewer(email, "owner", code_store, "studio")
    if rows:
        return Viewer(email, "connected", user_store(email, rows), _scope(email))
    return Viewer(email, "demo", code_store, "studio")


def resolve_viewer_for(email: str) -> Viewer:
    """The viewer as the next request will see it (after adding or removing a repo)."""
    return resolve_viewer_from(email)


def viewer() -> Viewer:
    return _viewer.get() or Viewer("", "demo", code_store, "studio")


@app.middleware("http")
async def require_gate(request: Request, call_next):
    if request.url.path == "/health":
        return PlainTextResponse("ok")
    if GATE_SECRET and not hmac.compare_digest(request.headers.get("x-private-gate", ""), GATE_SECRET):
        return PlainTextResponse("Forbidden", status_code=403)
    webhook = request.method == "POST" and request.url.path in (WEBHOOK_PATH, BILLING_WEBHOOK_PATH)
    if request.method not in ("GET", "HEAD") and not webhook:
        if request.method not in ("POST", "DELETE"):
            return PlainTextResponse("Method not allowed", status_code=405)
        # Changes only from the app's own pages (browsers send Origin with every POST/DELETE).
        if GATE_SECRET and request.headers.get("origin") != PRIVATE_ORIGIN:
            return PlainTextResponse("Forbidden", status_code=403)
    token = _viewer.set(resolve_viewer(request))
    try:
        response = await call_next(request)
    finally:
        _viewer.reset(token)
    path = request.url.path
    # Chart.js is a fixed vendored file: kept a week, not downloaded again for every tab and visit.
    # The page's own files are checked again each time (ETag); everything else is never stored.
    response.headers["Cache-Control"] = (
        "private, max-age=604800" if path.endswith("/chart.umd.min.js")
        else "no-cache" if path.startswith("/static/")
        else "no-store"
    )
    return response


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.include_router(billing.router(email_of=lambda request: viewer().email if viewer().email != "local" else "",
                                  return_url=APP_URL))

_lock = threading.Lock()
_cache: dict[tuple[str, str], tuple[int, int, dict]] = {}


@app.on_event("startup")
def start_code_sync() -> None:
    if os.getenv("CODE_SYNC", "1") != "0":
        code_store.start()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/me")
def me() -> dict:
    """Who is looking, and at what: the demo (the studio's apps), the owner's own apps, or their repos."""
    v = viewer()
    signed_in = bool(v.email) and v.email != "local"
    mine = user_repos.list_for(v.email) if signed_in else []
    return {
        "signedIn": signed_in,
        "email": v.email if signed_in else "",
        "mode": v.mode,
        "loginUrl": LOGIN_URL,
        "canAddRepos": signed_in,
        "canStoreTokens": user_repos.can_store_tokens(),
        "maxRepos": user_repos.MAX_REPOS,
        "repos": [{"id": r.id, "slug": f"r{r.id}", "github": r.github, "private": r.private} for r in mine],
        "connections": connections(v, mine),
    }


def _status(repo: Repo | None) -> dict:
    if repo is None:
        return {"status": "reading", "detail": None, "readAt": None}
    if repo.error:
        return {"status": "error", "detail": repo.error, "readAt": repo.updated or None}
    if repo.head is None:
        return {"status": "reading", "detail": None, "readAt": None}
    return {"status": "ok", "detail": None, "readAt": repo.updated or None}


def connections(v: Viewer, mine: list) -> list[dict]:
    """Every repo connected for this viewer, how, and how its last read went: the owner sees the
    studio's apps (and can disconnect them), everyone their own repos."""
    out = []
    if v.mode in ("owner", "local"):
        off = user_repos.studio_off()
        for a in APPS:
            repo = code_store.repos.get(a.slug)
            on = a.slug not in off
            out.append({
                "kind": "studio", "slug": a.slug, "name": a.name, "github": a.github,
                "url": f"https://github.com/{a.github}", "private": None, "connected": on,
                "via": "the studio's GitHub token, read on every push",
                **(_status(repo) if on else {"status": "off", "detail": None, "readAt": None}),
            })
    store_repos = v.store.repos if v.mode in ("owner", "connected") and v.store is not code_store else {}
    for r in mine:
        repo = store_repos.get(f"r{r.id}")
        out.append({
            "kind": "yours", "id": r.id, "slug": f"r{r.id}", "name": r.github.split("/")[-1], "github": r.github,
            "url": f"https://github.com/{r.github}", "private": r.private, "connected": True,
            "via": "your token, read every 15 minutes while you look" if r.private else "public, read every 15 minutes while you look",
            **_status(repo),
        })
    return out


@app.post("/api/studio/{slug}")
def connect_studio_app(slug: str, payload: dict = Body(...)) -> dict:
    """The owner connects or disconnects one of the studio's apps (for everyone: it is the demo too)."""
    v = viewer()
    if v.mode not in ("owner", "local"):
        raise HTTPException(403, "Only the owner manages the studio's apps")
    if slug not in code_store.repos:
        raise HTTPException(404, "No such app")
    user_repos.set_studio(slug, bool(payload.get("on")))
    code_store.changed()
    with _lock:
        _cache.clear()
    return {"ok": True}


@app.post("/api/repos")
def add_repo(payload: dict = Body(...)) -> dict:
    """Checks the repo on GitHub with the user's own token (or none), then saves it."""
    v = viewer()
    if not v.email or v.email == "local":
        raise HTTPException(401, "Log in first")
    token = str(payload.get("token", "")).strip()
    try:
        github = user_repos.parse(str(payload.get("repo", "")))
        info = user_repos.check_on_github(github, token)
        if not info["private"]:
            token = ""  # a public repo needs none: don't keep it
        rid = user_repos.add(v.email, info["github"], token, info["private"])
    except user_repos.RepoError as exc:
        raise HTTPException(400, str(exc)) from exc
    resolve_viewer_for(v.email).store.start()
    return {"ok": True, "id": rid, "slug": f"r{rid}", "github": info["github"], "private": info["private"]}


@app.delete("/api/repos/{repo_id}")
def remove_repo(repo_id: int) -> dict:
    """Forgets the repo and its token, and deletes its clone."""
    v = viewer()
    if not v.email or v.email == "local":
        raise HTTPException(401, "Log in first")
    if not user_repos.remove(v.email, repo_id):
        raise HTTPException(404, "No such repo")
    rows = user_repos.list_for(v.email)
    if rows:
        resolve_viewer_for(v.email)
    else:
        with _users_lock:
            hit = _users.pop(_scope(v.email), None)
        if hit:
            hit[1].stop()
    shutil.rmtree(codemod.CODE_DIR / "users" / _scope(v.email) / f"r{repo_id}.git", ignore_errors=True)
    with _lock:
        for k in [k for k in _cache if k[0] == _scope(v.email)]:
            del _cache[k]
    return {"ok": True}


@app.get("/api/code")
def code(range: str = "30d") -> JSONResponse:
    if range not in CODE_RANGES:
        raise HTTPException(400, "range must be one of " + ", ".join(CODE_RANGES))
    v = viewer()
    v.store.start()
    key = (v.scope, range)
    with _lock:
        hit = _cache.get(key)
    # New commits change the version; otherwise recompute at most every 5 minutes (the day moves on).
    if hit and hit[0] == id(v.store) and hit[1] == v.store.version and time.time() - hit[2]["_at"] < CACHE_SECONDS:
        data = hit[2]
    else:
        data = {**code_summary(v.store, range), "_at": time.time()}
        with _lock:
            _cache[key] = (id(v.store), v.store.version, data)
    return JSONResponse({k: val for k, val in data.items() if k != "_at"})


@app.get("/api/health")
def health() -> JSONResponse:
    """Dead code, duplication and longest files of each repo at its newest commit (app/health.py)."""
    v = viewer()
    v.store.start()
    return JSONResponse(health_view(v.store))


@app.post(WEBHOOK_PATH)
async def github_webhook(request: Request) -> PlainTextResponse:
    """GitHub push webhook (the studio's apps): read the new commits now instead of at the next poll."""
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
