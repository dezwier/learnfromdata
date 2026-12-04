"""Login for learnfromdata.ai/private/: one password plus a 6-digit authenticator code (TOTP).

The website's nginx sends every request for a private app through `auth_request` to
/private/_check first, and only proxies it on when this service answers 204. Login,
logout and the list of private apps are served here, under /private/.

Configuration (Railway variables; make them with setup.py):
  PRIVATE_PASSWORD_HASH  scrypt hash of the password
  PRIVATE_TOTP_SECRET    base32 secret shared with the authenticator app
  PRIVATE_SESSION_KEY    random key that signs session cookies; change it to sign everyone out
  PRIVATE_SESSION_HOURS  session length, default 12
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import os
import secrets
import struct
import time
from pathlib import Path
from collections import defaultdict, deque
from urllib.parse import urlsplit

from fastapi import FastAPI, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response

COOKIE = "lfd_private"
# Card images of the private apps (screenshots with real data): served only when signed in.
THUMBS = Path(__file__).resolve().parent / "thumbs"
PREFIX = "/private"
# Private apps: listed on /private/, and on the homepage among the web apps once signed in
# (via /private/session). Each also needs its own nginx location in website/nginx.conf.
APPS = [
    {
        "name": "Accounting",
        "href": f"{PREFIX}/accounting/",
        "topic": "Finance",
        "blurb": "The company books from Yuki: income and expenses, bank, invoices, and checks on what needs action.",
        "thumb": {"light": f"{PREFIX}/thumbs/accounting-light.jpg", "dark": f"{PREFIX}/thumbs/accounting-dark.jpg"},
    },
]

IP_FAILS, IP_WINDOW = 5, 15 * 60  # per address: 5 wrong tries per 15 minutes
ALL_FAILS, ALL_WINDOW = 20, 60 * 60  # everyone together: 20 wrong tries per hour, then all logins wait


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


# -- password ---------------------------------------------------------------
def hash_password(password: str, salt: bytes | None = None, n: int = 2**15, r: int = 8, p: int = 1) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=64 * 1024 * 1024)
    b64 = lambda b: base64.b64encode(b).decode()
    return f"scrypt${n}${r}${p}${b64(salt)}${b64(digest)}"


def check_password(password: str, stored: str) -> bool:
    try:
        kind, n, r, p, salt, digest = stored.split("$")
        if kind != "scrypt":
            return False
        got = hashlib.scrypt(
            password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), maxmem=64 * 1024 * 1024
        )
        return hmac.compare_digest(got, base64.b64decode(digest))
    except (ValueError, TypeError):
        return False


# -- TOTP (RFC 6238: SHA-1, 6 digits, 30 seconds) ---------------------------
def totp(secret: str, counter: int) -> str:
    key = base64.b32decode(secret.upper() + "=" * (-len(secret) % 8))
    mac = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = mac[-1] & 0x0F
    return f"{(struct.unpack('>I', mac[offset:offset + 4])[0] & 0x7FFFFFFF) % 1_000_000:06d}"


class Totp:
    """Accepts the current code and its neighbours (clock drift), each code only once."""

    def __init__(self) -> None:
        self.last_counter = -1

    def verify(self, secret: str, code: str, now: float | None = None) -> bool:
        code = "".join(c for c in code if c.isdigit())
        if len(code) != 6 or not secret:
            return False
        now_counter = int((time.time() if now is None else now) // 30)
        for counter in (now_counter - 1, now_counter, now_counter + 1):
            if counter > self.last_counter and hmac.compare_digest(totp(secret, counter), code):
                self.last_counter = counter
                return True
        return False


# -- sessions ---------------------------------------------------------------
def sign(key: str, payload: str) -> str:
    return base64.urlsafe_b64encode(hmac.new(key.encode(), payload.encode(), hashlib.sha256).digest()).decode().rstrip("=")


def make_session(key: str, hours: float, now: float | None = None) -> str:
    payload = f"{int((time.time() if now is None else now) + hours * 3600)}.{secrets.token_urlsafe(9)}"
    return f"{payload}.{sign(key, payload)}"


def valid_session(key: str, token: str | None, now: float | None = None) -> bool:
    if not key or not token or token.count(".") != 2:
        return False
    payload, mac = token.rsplit(".", 1)
    if not hmac.compare_digest(sign(key, payload), mac):
        return False
    try:
        return int(payload.split(".")[0]) > (time.time() if now is None else now)
    except ValueError:
        return False


# -- rate limiting ----------------------------------------------------------
class Limiter:
    def __init__(self) -> None:
        self.by_ip: dict[str, deque[float]] = defaultdict(deque)
        self.all: deque[float] = deque()

    @staticmethod
    def _trim(q: deque[float], window: float, now: float) -> deque[float]:
        while q and q[0] < now - window:
            q.popleft()
        return q

    def blocked(self, ip: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        return (
            len(self._trim(self.by_ip[ip], IP_WINDOW, now)) >= IP_FAILS
            or len(self._trim(self.all, ALL_WINDOW, now)) >= ALL_FAILS
        )

    def fail(self, ip: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.by_ip[ip].append(now)
        self.all.append(now)


# -- app --------------------------------------------------------------------
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
codes = Totp()
limiter = Limiter()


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


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")


def signed_in(request: Request) -> bool:
    return valid_session(env("PRIVATE_SESSION_KEY"), request.cookies.get(COOKIE))


def safe_next(target: str | None, default: str = f"{PREFIX}/") -> str:
    """Only send people on to a page of this site (a path, never another host)."""
    if not target:
        return default
    parts = urlsplit(target)
    if parts.scheme or parts.netloc or not target.startswith("/") or "\\" in target or "//" in target:
        return default
    return target


def same_origin(request: Request) -> bool:
    origin = request.headers.get("origin")
    if not origin or origin == "null":
        return origin is None
    host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    return urlsplit(origin).netloc == host


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex, nofollow"><title>{title}</title>
<style>
:root{{color-scheme:light dark;--bg:#f3eee6;--ink:#1a1612;--muted:#6a635a;--line:rgba(26,22,18,.14);--gold:#8d5e12;--card:#fffaf2;--bad:#b42318}}
@media(prefers-color-scheme:dark){{:root{{--bg:#07080b;--ink:#f3eee4;--muted:#9b9488;--line:rgba(243,238,228,.12);--gold:#e8c37a;--card:#12110e;--bad:#ff8a80}}}}
*{{box-sizing:border-box}}body{{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;padding:24px}}
main{{width:100%;max-width:380px;background:var(--card);border:1px solid var(--line);border-radius:18px;padding:28px}}
.k{{color:var(--gold);font-size:12px;letter-spacing:.18em;text-transform:uppercase;margin:0 0 6px}}
h1{{font:400 30px/1.1 Georgia,serif;margin:0 0 20px}}label{{display:block;font-size:14px;color:var(--muted);margin:14px 0 6px}}
input{{width:100%;font:inherit;font-size:17px;padding:11px 12px;border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--ink)}}
input:focus{{outline:2px solid var(--gold);outline-offset:1px}}
button{{margin-top:20px;width:100%;font:inherit;font-weight:600;padding:12px;border:0;border-radius:10px;background:var(--ink);color:var(--bg);cursor:pointer}}
.err{{color:var(--bad);font-size:14px;margin:12px 0 0}}ul{{list-style:none;padding:0;margin:0}}li+li{{border-top:1px solid var(--line)}}
li a{{display:block;padding:14px 0;color:var(--ink);text-decoration:none}}li a b{{display:block;font-weight:600}}li a span{{color:var(--muted);font-size:14px}}
li a:hover b{{color:var(--gold)}}.back{{margin:18px 0 0;font-size:14px;text-align:center}}.back a{{color:var(--muted);text-decoration:none}}.back a:hover{{color:var(--ink)}}.out{{margin-top:18px}}.out button{{background:none;color:var(--muted);border:1px solid var(--line)}}
</style></head><body><main>{body}</main></body></html>"""


def page(title: str, body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(PAGE.format(title=html.escape(title), body=body), status_code=status)


def login_page(next_url: str, error: str = "", status: int = 200) -> HTMLResponse:
    err = f'<p class="err" role="alert">{html.escape(error)}</p>' if error else ""
    return page(
        "Sign in",
        f"""<p class="k">Learn from Data</p><h1>Private</h1>
<form method="post" action="{PREFIX}/login">
<input type="hidden" name="next" value="{html.escape(next_url)}">
<label for="pw">Password</label><input id="pw" name="password" type="password" autocomplete="current-password" required autofocus>
<label for="code">Authenticator code</label><input id="code" name="code" inputmode="numeric" autocomplete="one-time-code" pattern="[0-9 ]{{6,7}}" maxlength="7" required>
{err}<button type="submit">Sign in</button></form>
<p class="back"><a href="/">← learnfromdata.ai</a></p>""",
        status,
    )


@app.get("/health")
def health() -> PlainTextResponse:
    return PlainTextResponse("ok")


@app.get(f"{PREFIX}/_check")
def check(request: Request) -> Response:
    return Response(status_code=204 if signed_in(request) else 401)


@app.get(f"{PREFIX}/login")
def login_form(request: Request, next: str = "") -> Response:
    if signed_in(request):
        return RedirectResponse(safe_next(next), status_code=303)
    return login_page(safe_next(next))


@app.post(f"{PREFIX}/login")
def login(request: Request, password: str = Form(""), code: str = Form(""), next: str = Form("")) -> Response:
    """The login page posts a form and gets a redirect; the top bar's login box asks for JSON."""
    target = safe_next(next)
    wants_json = "application/json" in request.headers.get("accept", "")

    def fail(message: str, status: int) -> Response:
        if wants_json:
            return JSONResponse({"ok": False, "error": message}, status_code=status)
        return login_page(target, message, status)

    if not same_origin(request):
        return PlainTextResponse("Forbidden", status_code=403)
    pw_hash, secret, key = env("PRIVATE_PASSWORD_HASH"), env("PRIVATE_TOTP_SECRET"), env("PRIVATE_SESSION_KEY")
    if not (pw_hash and secret and key):
        return fail("Login is not configured on the server.", 503)
    ip = client_ip(request)
    if limiter.blocked(ip):
        return fail("Too many attempts. Try again later.", 429)
    # One message for both cases, so the answer does not reveal which one was wrong.
    # The code is only checked (and used up) after a right password.
    pw_ok = check_password(password, pw_hash)
    code_ok = codes.verify(secret, code) if pw_ok else False
    if not (pw_ok and code_ok):
        limiter.fail(ip)
        time.sleep(0.4)
        return fail("Wrong password or code.", 401)
    response: Response = JSONResponse({"ok": True}) if wants_json else RedirectResponse(target, status_code=303)
    hours = float(env("PRIVATE_SESSION_HOURS", "12") or 12)
    response.set_cookie(
        COOKIE, make_session(key, hours), max_age=int(hours * 3600), path=PREFIX,
        secure=True, httponly=True, samesite="strict",
    )
    return response


@app.get(f"{PREFIX}/session")
def session(request: Request) -> JSONResponse:
    """For the website's top bar and homepage: am I signed in, and which private apps are there."""
    if signed_in(request):
        return JSONResponse({"signedIn": True, "apps": APPS})
    return JSONResponse({"signedIn": False, "apps": []})


@app.get(f"{PREFIX}/thumbs/{{name}}")
def thumb(request: Request, name: str) -> Response:
    path = THUMBS / name
    if not signed_in(request) or path.parent != THUMBS or not path.is_file():
        return Response(status_code=404)
    return FileResponse(path)


@app.post(f"{PREFIX}/logout")
def logout(request: Request, next: str = Form("")) -> Response:
    if not same_origin(request):
        return PlainTextResponse("Forbidden", status_code=403)
    response = RedirectResponse(safe_next(next, f"{PREFIX}/login"), status_code=303)
    response.delete_cookie(COOKIE, path=PREFIX, secure=True, httponly=True, samesite="strict")
    return response


@app.get(f"{PREFIX}/")
def index(request: Request) -> Response:
    if not signed_in(request):
        return RedirectResponse(f"{PREFIX}/login", status_code=303)
    items = "".join(
        f'<li><a href="{html.escape(a["href"])}"><b>{html.escape(a["name"])}</b><span>{html.escape(a["blurb"])}</span></a></li>'
        for a in APPS
    )
    return page(
        "Private",
        f"""<p class="k">Learn from Data</p><h1>Private apps</h1><ul>{items}</ul>
<form class="out" method="post" action="{PREFIX}/logout"><button type="submit">Sign out</button></form>""",
    )
