"""Sign in with Google for learnfromdata.ai, and the gate in front of /private/.

Anyone can sign in with a Google account. Private apps are only for the addresses in
PRIVATE_ADMINS: the website's nginx asks /private/_check (auth_request) before every
request to a private app, and only proxies it on when this service answers 204.

Configuration (Railway variables on the private-auth service):
  GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET  OAuth client (Google Cloud Console, type "Web application",
                                          redirect URI <PUBLIC_ORIGIN>/private/auth/google/callback)
  PRIVATE_SESSION_KEY    random key that signs the cookies; change it to sign everyone out
  PRIVATE_ADMINS         comma-separated Google addresses with access to the private apps
  PRIVATE_SESSION_HOURS  session length, default 12
  PUBLIC_ORIGIN          default https://learnfromdata.ai
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response

COOKIE = "lfd_session"
STATE_COOKIE = "lfd_oauth"
PREFIX = "/private"
CALLBACK = f"{PREFIX}/auth/google/callback"
GOOGLE_AUTH = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN = "https://oauth2.googleapis.com/token"
GOOGLE_ISSUERS = ("accounts.google.com", "https://accounts.google.com")
DEFAULT_ADMINS = "dewaele.desire@gmail.com"
# Card images of the private apps (screenshots with real data): served to admins only.
THUMBS = Path(__file__).resolve().parent / "thumbs"
# Private apps: listed on /private/, and on the homepage among the web apps for admins
# (via /private/session). Each also needs its own nginx locations in website/nginx.conf.
APPS = [
    {
        "name": "Accounting",
        "href": f"{PREFIX}/accounting/",
        "topic": "Finance",
        "blurb": "The company books from Yuki: income and expenses, bank, invoices, and checks on what needs action.",
        "thumb": {"light": f"{PREFIX}/thumbs/accounting-light.jpg", "dark": f"{PREFIX}/thumbs/accounting-dark.jpg"},
    },
]


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def admins() -> set[str]:
    return {a.strip().lower() for a in env("PRIVATE_ADMINS", DEFAULT_ADMINS).split(",") if a.strip()}


def origin() -> str:
    return env("PUBLIC_ORIGIN", "https://learnfromdata.ai").rstrip("/")


# -- signed cookies ---------------------------------------------------------
def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign(key: str, payload: str) -> str:
    return b64(hmac.new(key.encode(), payload.encode(), hashlib.sha256).digest())


def seal(key: str, data: dict, seconds: float, now: float | None = None) -> str:
    payload = b64(json.dumps({**data, "x": int((time.time() if now is None else now) + seconds)}).encode())
    return f"{payload}.{sign(key, payload)}"


def unseal(key: str, token: str | None, now: float | None = None) -> dict | None:
    if not key or not token or token.count(".") != 1:
        return None
    payload, mac = token.split(".")
    if not hmac.compare_digest(sign(key, payload), mac):
        return None
    try:
        data = json.loads(unb64(payload))
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("x", 0) <= (time.time() if now is None else now):
        return None
    return data


# -- Google -----------------------------------------------------------------
def exchange_code(code: str) -> dict:
    """Swap the authorization code for tokens at Google, and return the ID token's claims.

    The ID token comes straight from Google's token endpoint over TLS, so its signature
    need not be checked here (OpenID Connect Core 3.1.3.7); its claims still are.
    """
    body = urllib.parse.urlencode({
        "code": code,
        "client_id": env("GOOGLE_CLIENT_ID"),
        "client_secret": env("GOOGLE_CLIENT_SECRET"),
        "redirect_uri": origin() + CALLBACK,
        "grant_type": "authorization_code",
    }).encode()
    request = urllib.request.Request(GOOGLE_TOKEN, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(request, timeout=10) as response:
        tokens = json.loads(response.read())
    return json.loads(unb64(tokens["id_token"].split(".")[1]))


def valid_claims(claims: dict, nonce: str, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    return (
        claims.get("iss") in GOOGLE_ISSUERS
        and claims.get("aud") == env("GOOGLE_CLIENT_ID")
        and claims.get("exp", 0) > now
        and hmac.compare_digest(str(claims.get("nonce", "")), nonce)
        and claims.get("email_verified") is True
        and bool(claims.get("email"))
    )


# -- app --------------------------------------------------------------------
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Robots-Tag"] = "noindex, nofollow"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
    )
    return response


def user(request: Request) -> dict | None:
    return unseal(env("PRIVATE_SESSION_KEY"), request.cookies.get(COOKIE))


def is_admin(u: dict | None) -> bool:
    return bool(u) and str(u.get("e", "")).lower() in admins()


def safe_next(target: str | None, default: str = "/") -> str:
    """Only send people on to a page of this site (a path, never another host)."""
    if not target:
        return default
    parts = urlsplit(target)
    if parts.scheme or parts.netloc or not target.startswith("/") or "\\" in target or "//" in target:
        return default
    return target


def same_origin(request: Request) -> bool:
    origin_header = request.headers.get("origin")
    if not origin_header or origin_header == "null":
        return origin_header is None
    host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    return urlsplit(origin_header).netloc == host


def cookie_args(max_age: int) -> dict:
    # Lax, not Strict: the session must already count on the redirect back from Google.
    return dict(max_age=max_age, path=PREFIX, secure=True, httponly=True, samesite="lax")


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex, nofollow"><title>{title}</title>
<style>
:root{{color-scheme:light dark;--bg:#f3eee6;--ink:#1a1612;--muted:#6a635a;--line:rgba(26,22,18,.14);--gold:#8d5e12;--card:#fffaf2}}
@media(prefers-color-scheme:dark){{:root{{--bg:#07080b;--ink:#f3eee4;--muted:#9b9488;--line:rgba(243,238,228,.12);--gold:#e8c37a;--card:#12110e}}}}
*{{box-sizing:border-box}}body{{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;padding:24px}}
main{{width:100%;max-width:400px;background:var(--card);border:1px solid var(--line);border-radius:18px;padding:28px}}
.k{{color:var(--gold);font-size:12px;letter-spacing:.18em;text-transform:uppercase;margin:0 0 6px}}
h1{{font:400 30px/1.1 Georgia,serif;margin:0 0 14px}}p{{color:var(--muted)}}a{{color:var(--gold)}}
ul{{list-style:none;padding:0;margin:0}}li+li{{border-top:1px solid var(--line)}}
li a{{display:block;padding:14px 0;color:var(--ink);text-decoration:none}}li a b{{display:block;font-weight:600}}li a span{{color:var(--muted);font-size:14px}}
li a:hover b{{color:var(--gold)}}
</style></head><body><main><p class="k">Learn from Data</p>{body}<p><a href="/">← learnfromdata.ai</a></p></main></body></html>"""


def page(title: str, body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(PAGE.format(title=html.escape(title), body=body), status_code=status)


@app.get("/health")
def health() -> PlainTextResponse:
    return PlainTextResponse("ok")


@app.get(f"{PREFIX}/_check")
def check(request: Request) -> Response:
    """For nginx: 204 for admins, 401 when signed out, 403 when signed in without access."""
    u = user(request)
    return Response(status_code=204 if is_admin(u) else 403 if u else 401)


@app.get(f"{PREFIX}/login")
def login(request: Request, next: str = "") -> Response:
    target = safe_next(next)
    key, client_id = env("PRIVATE_SESSION_KEY"), env("GOOGLE_CLIENT_ID")
    if not (key and client_id and env("GOOGLE_CLIENT_SECRET")):
        return page("Log in", "<h1>Log in</h1><p>Google sign-in is not configured on the server yet.</p>", 503)
    if user(request):
        return RedirectResponse(target, status_code=303)
    state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    query = urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": origin() + CALLBACK,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "nonce": nonce,
        "prompt": "select_account",
    })
    response = RedirectResponse(f"{GOOGLE_AUTH}?{query}", status_code=303)
    response.set_cookie(STATE_COOKIE, seal(key, {"s": state, "n": nonce, "t": target}, 600), **cookie_args(600))
    return response


@app.get(CALLBACK)
def callback(request: Request, code: str = "", state: str = "", error: str = "") -> Response:
    key = env("PRIVATE_SESSION_KEY")
    pending = unseal(key, request.cookies.get(STATE_COOKIE))
    failed = page("Log in", '<h1>Log in failed</h1><p>Google sign-in did not complete. <a href="/private/login">Try again</a>.</p>', 400)
    if error or not code or not pending or not hmac.compare_digest(state, str(pending.get("s", ""))):
        return failed
    try:
        claims = exchange_code(code)
    except (urllib.error.URLError, KeyError, ValueError, IndexError):
        return failed
    if not valid_claims(claims, str(pending.get("n", ""))):
        return failed
    hours = float(env("PRIVATE_SESSION_HOURS", "12") or 12)
    session = {"e": claims["email"].lower(), "n": claims.get("given_name") or claims.get("name") or ""}
    response = RedirectResponse(safe_next(pending.get("t")), status_code=303)
    response.set_cookie(COOKIE, seal(key, session, hours * 3600), **cookie_args(int(hours * 3600)))
    response.delete_cookie(STATE_COOKIE, path=PREFIX, secure=True, httponly=True, samesite="lax")
    return response


@app.get(f"{PREFIX}/session")
def session(request: Request) -> JSONResponse:
    """For the website's top bar and homepage: who is signed in, and which private apps they see."""
    u = user(request)
    if not u:
        return JSONResponse({"signedIn": False, "admin": False, "apps": []})
    admin = is_admin(u)
    return JSONResponse({"signedIn": True, "name": u.get("n", ""), "email": u["e"], "admin": admin, "apps": APPS if admin else []})


@app.post(f"{PREFIX}/logout")
def logout(request: Request, next: str = Form("")) -> Response:
    if not same_origin(request):
        return PlainTextResponse("Forbidden", status_code=403)
    response = RedirectResponse(safe_next(next), status_code=303)
    response.delete_cookie(COOKIE, path=PREFIX, secure=True, httponly=True, samesite="lax")
    return response


@app.get(f"{PREFIX}/thumbs/{{name}}")
def thumb(request: Request, name: str) -> Response:
    path = THUMBS / name
    if not is_admin(user(request)) or path.parent != THUMBS or not path.is_file():
        return Response(status_code=404)
    return FileResponse(path)


@app.get(f"{PREFIX}/")
def index(request: Request) -> Response:
    u = user(request)
    if not u:
        return RedirectResponse(f"{PREFIX}/login?next={PREFIX}/", status_code=303)
    if not is_admin(u):
        return page("Private", f"<h1>Private</h1><p>Signed in as {html.escape(u['e'])}. There are no private apps for this account.</p>", 403)
    items = "".join(
        f'<li><a href="{html.escape(a["href"])}"><b>{html.escape(a["name"])}</b><span>{html.escape(a["blurb"])}</span></a></li>'
        for a in APPS
    )
    return page("Private", f"<h1>Private apps</h1><ul>{items}</ul>")
