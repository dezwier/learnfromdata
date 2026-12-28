"""Accounting web app on top of a bookkeeping platform (Yuki, Exact Online).

Online, anyone can open it: visitors see a fictional company (app/demo.py); a signed-in user
connects their own books: Yuki with an access key (read-only or with uploads), or Exact Online
by signing in there (read-only). Secrets are stored encrypted (app/connections.py) and never
sent back to the browser. Everything below works on the neutral shapes of app/ledger.py.
Run locally with `make run`, then open http://127.0.0.1:8000.
The only write is uploading a purchase or sales document to Yuki, for connections that allow it.
Billing (lfd-billing, Stripe) is built in but off: everything is free.
"""

from __future__ import annotations

import contextvars
import hashlib
import hmac
import io
import logging
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable, TypeVar
from urllib.parse import quote
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from lfd_billing import Billing
from lfd_billing.router import WEBHOOK_PATH as BILLING_WEBHOOK_PATH
from lfd_llm.router import usage_router

from . import ai, books_cache, chartmap, checks, connections, exact, fx, preview, reports, vat
from .demo import DemoLedger
from .ledger import PLATFORM_NAMES, Ledger, LedgerError
from .yuki import PRIVATE_PAYMENT, YukiClient, YukiError, YukiLedger

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT.parent / ".env")

app = FastAPI(title="Accounting (Yuki)", docs_url=None, redoc_url=None, openapi_url=None)

# Online, the website's nginx adds this header only after the private/auth login check.
# The service has no public domain; the header also shuts out other services on the
# private network. Locally (no PRIVATE_GATE_SECRET set) the app stays open on 127.0.0.1.
GATE_SECRET = os.getenv("PRIVATE_GATE_SECRET", "")
# Changes only from the app's own pages (browsers send Origin with every POST/PUT/DELETE).
PRIVATE_ORIGIN = os.getenv("PRIVATE_ORIGIN", "https://private.learnfromdata.ai")


@app.middleware("http")
async def require_gate(request: Request, call_next):
    if request.url.path == "/health":  # Railway's healthcheck; reveals nothing
        return PlainTextResponse("ok")
    if GATE_SECRET and not hmac.compare_digest(request.headers.get("x-private-gate", ""), GATE_SECRET):
        return PlainTextResponse("Forbidden", status_code=403)
    # Stripe's webhook comes from Stripe, not these pages: it is checked by its signature instead.
    stripe_webhook = request.method == "POST" and request.url.path == BILLING_WEBHOOK_PATH
    if (GATE_SECRET and not stripe_webhook and request.method not in ("GET", "HEAD", "OPTIONS")
            and request.headers.get("origin") != PRIVATE_ORIGIN):
        return PlainTextResponse("Forbidden", status_code=403)
    token = _viewer.set(resolve_viewer(request))
    note: dict = {}
    note_token = _books_note.set(note)
    try:
        response = await call_next(request)
    finally:
        _viewer.reset(token)
        _books_note.reset(note_token)
    if note.get("why"):  # the books refused: say what was shown instead (app.js shows a note)
        response.headers["X-Books-From"] = str(int(note.get("from") or 0))
        response.headers["X-Books-Why"] = quote(note["why"][:200])
    # The page and its script and styles change together on each deploy: a browser asks again each
    # time (a quick "not modified" when nothing changed), so it never mixes an old page and a new script.
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response

app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

T = TypeVar("T")

LOGIN_URL = os.getenv("ACCOUNTING_LOGIN_URL", f"{PRIVATE_ORIGIN}/login?next=/accounting/")
APP_URL = os.getenv("ACCOUNTING_APP_URL", f"{PRIVATE_ORIGIN}/accounting/")
EXACT_REDIRECT_URI = os.getenv("EXACT_REDIRECT_URI", f"{PRIVATE_ORIGIN}/accounting/app/exact/callback")


@dataclass
class Viewer:
    email: str  # "" when not signed in
    ledger: Ledger
    mode: str  # "demo" | "connected" | "local" (running locally on the key in .env)
    write: bool
    company: str = ""
    secret_id: str = ""  # identifies the stored key or token, for the cache
    ai: bool = False  # AI help on: opted in for this connection, or trying it on the demo company
    region: str = ""  # be | nl: a Dutch chart of accounts needs a mapping (chartmap.py)

    @property
    def scope(self) -> str:
        """Cache namespace: one per user and connection, so nobody ever sees another's data."""
        if self.mode == "demo":
            return "demo"
        return hashlib.sha256(f"{self.email}|{self.ledger.platform}|{self.secret_id}".encode()).hexdigest()[:16]


_viewer: contextvars.ContextVar[Viewer | None] = contextvars.ContextVar("viewer", default=None)
_ledgers: dict[tuple, Ledger] = {}
_ledgers_lock = threading.Lock()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def yuki_ledger(key: str, region: str, write: bool) -> Ledger:
    """One client per key, so its Yuki session is reused across requests."""
    k = ("yuki", _digest(key), region, write)
    with _ledgers_lock:
        if k not in _ledgers:
            _ledgers[k] = YukiLedger(YukiClient(access_key=key, region=region, can_write=write))
        return _ledgers[k]


def exact_ledger(conn: connections.Connection) -> Ledger:
    """One client per user: its tokens change on every refresh and are saved back."""
    k = ("exact", conn.email, conn.region)
    with _ledgers_lock:
        if k not in _ledgers:
            client = exact.ExactClient(conn.region, conn.secret, lambda t, email=conn.email: connections.update_secret(email, t))
            _ledgers[k] = exact.ExactLedger(client)
        return _ledgers[k]


def forget_ledger(email: str) -> None:
    with _ledgers_lock:
        for k in [k for k in _ledgers if k[0] == "exact" and k[1] == email]:
            del _ledgers[k]


def resolve_viewer(request: Request) -> Viewer:
    # Locally (no gate secret) the app is single-user on the Yuki key in .env.
    if not GATE_SECRET:
        key = os.getenv("YUKI_ACCESS_KEY", "")
        if key:
            region = os.getenv("YUKI_REGION", "be")
            return Viewer("local", _mapped("local", yuki_ledger(key, region, True)), "local", True,
                          secret_id=_digest(key), ai=True, region=region)
        return Viewer("", DemoLedger(), "demo", False, ai=True)
    # Online, nginx sets X-User-Email from the login (empty when signed out).
    email = request.headers.get("x-user-email", "").strip().lower()
    conn = connections.get(email) if email else None
    if conn and conn.platform == "yuki" and conn.secret.get("key"):
        ledger = _mapped(email, yuki_ledger(conn.secret["key"], conn.region, conn.write))
        return Viewer(email, ledger, "connected", conn.write, conn.company, _digest(conn.secret["key"]),
                      ai=conn.ai, region=conn.region)
    if conn and conn.platform == "exact" and exact.credentials(conn.region):
        return Viewer(email, _mapped(email, exact_ledger(conn)), "connected", False, conn.company, conn.region,
                      ai=conn.ai, region=conn.region)
    # Signed in without books: AI help can be tried on the made-up company (no real data).
    return Viewer(email, DemoLedger(), "demo", False, ai=bool(email))


def _mapped(email: str, ledger: Ledger) -> Ledger:
    """Dutch charts of accounts: the user's confirmed mapping, per company (chartmap.py)."""
    mappings = connections.chart_mappings(email)
    return chartmap.MappedLedger(ledger, mappings) if mappings else ledger


def viewer() -> Viewer:
    v = _viewer.get()
    if v is None:  # outside a request (tests calling helpers directly)
        v = Viewer("", DemoLedger(), "demo", False)
    return v


def ledger() -> Ledger:
    return viewer().ledger


# Off until BILLING_ENABLED=1 and a Stripe key are set (shared/billing/SPEC.md): everything is free.
billing = Billing.from_env(
    app="accounting", default_db=Path(os.getenv("ACCOUNTING_DB", str(ROOT.parent / "data" / "accounting.db"))).parent / "billing.db"
)
app.include_router(billing.router(email_of=lambda request: "" if viewer().email == "local" else viewer().email,
                                  return_url=APP_URL))


log = logging.getLogger("accounting")


@app.exception_handler(Exception)
async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    # Show the reason instead of a bare "HTTP 500"; the full traceback goes to the logs.
    log.exception("Unhandled error")
    return JSONResponse({"detail": f"Unexpected error: {type(exc).__name__}: {exc}"}, status_code=500)


@app.exception_handler(LedgerError)
async def ledger_error(_: Request, exc: LedgerError) -> JSONResponse:
    name = PLATFORM_NAMES.get(viewer().ledger.platform, "Your books")
    # 424, not 502: the app is up, the books platform said no; a 502 reads as a restart in app.js.
    return JSONResponse({"detail": f"{name}: {exc}"}, status_code=424)


# -- caching ---------------------------------------------------------------
# Per request: from when the oldest answer is that was used because the books platform refused.
_books_note: contextvars.ContextVar[dict | None] = contextvars.ContextVar("books_note", default=None)
_cache: dict[tuple, tuple[float, object, bool]] = {}  # (fetched at, value, still fresh)
_cache_lock = threading.Lock()
BOOKS_TZ = ZoneInfo("Europe/Brussels")


def _books_day(at: float):
    """The day an answer was fetched on, in Belgian time: answers count for that whole day."""
    return datetime.fromtimestamp(at, BOOKS_TZ).date()


def cached(key: tuple, loader: Callable[[], T]) -> T:
    """The books are read once a day (per user): the first look of the day fetches, after that the
    answers are reused until tomorrow or until Refresh (clear_cache). Yuki allows 1000 calls a day.

    Also kept on disk (books_cache.py), so a deploy doesn't fetch everything again. When the books
    platform refuses (a daily limit, an outage), the last answer is used and the response says
    from when (see _books_note)."""
    v = viewer()
    key = (v.scope, *key)
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
    if hit is None and v.mode != "demo":
        hit = books_cache.get(key)
        if hit is not None:
            with _cache_lock:
                _cache.setdefault(key, hit)
    if hit and hit[2] and _books_day(hit[0]) == _books_day(now):
        return hit[1]  # type: ignore[return-value]
    try:
        value = loader()
    except LedgerError as exc:
        if hit is None:
            raise
        note = _books_note.get()
        if note is not None:
            note["from"] = min(note.get("from", hit[0]), hit[0])
            note["why"] = str(exc)
        log.warning("Books refused (%s): using the answer from %s", exc, hit[0])
        return hit[1]  # type: ignore[return-value]
    with _cache_lock:
        _cache[key] = (now, value, True)
    if v.mode != "demo":
        books_cache.put(key, v.email, now, value)
    return value


def clear_cache(everyone: bool = False) -> None:
    """Refresh, or a change in the books: the current user's answers are fetched again on the next
    look, but kept to fall back on while the books platform refuses. everyone=True forgets all."""
    if everyone:
        with _cache_lock:
            _cache.clear()
        books_cache.forget_all()
        return
    scope = viewer().scope
    with _cache_lock:
        for k in [k for k in _cache if k[0] == scope]:
            _cache[k] = (_cache[k][0], _cache[k][1], False)
    books_cache.expire(scope)


# -- data helpers ----------------------------------------------------------
def year_end(year: int) -> date:
    return min(date(year, 12, 31), date.today())


def balances_at(company: str, on: date) -> list[dict]:
    return cached(("balance", company, on), lambda: ledger().balances(company, on))


def year_lines(company: str, year: int) -> list[dict]:
    return cached(("lines", company, year), lambda: ledger().lines(company, date(year, 1, 1), year_end(year)))


def account_names(company: str) -> dict[str, str]:
    return cached(("names", company), lambda: ledger().account_names(company))


def company_list() -> list[dict]:
    def load() -> list[dict]:
        out = []
        for c in ledger().companies():
            start = c["start"][:4]
            out.append({
                "id": c["id"],
                "name": c["name"],
                "startYear": int(start) if start.isdigit() else date.today().year,
                "startDate": c["start"],
            })
        return out

    return cached(("companies",), load)


def year_documents(company: str, kind: str, year: int) -> list[dict]:
    return cached(("docs", company, kind, year), lambda: ledger().documents(company, kind, date(year, 1, 1), date(year, 12, 31)))


# -- routes ----------------------------------------------------------------
@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/config")
def config() -> dict:
    v = viewer()
    return {
        "configured": True,
        "defaultAdministrationId": os.getenv("YUKI_ADMINISTRATION_ID", "") if v.mode == "local" else "",
    }


@app.get("/api/me")
def me() -> dict:
    """Who is looking, and at what: the demo company or their own Yuki."""
    v = viewer()
    company = v.company
    if v.mode == "local" and not company:
        try:
            names = [a["name"] for a in company_list()]
            company = names[0] if len(names) == 1 else f"{len(names)} companies"
        except LedgerError:
            company = ""
    return {
        "signedIn": bool(v.email) and v.email != "local",
        "email": "" if v.email == "local" else v.email,
        "mode": v.mode,
        "platform": v.ledger.platform,
        "platformName": PLATFORM_NAMES.get(v.ledger.platform, ""),
        "write": v.write,
        "canUpload": v.write and v.ledger.can_upload,
        "exactRegions": exact.regions(),
        "company": company,
        "canConnect": bool(os.getenv("ACCOUNTING_SECRET")),
        "loginUrl": LOGIN_URL,
        # AI help: on for this viewer, and whether the server can do it at all.
        "ai": v.ai and ai.llm.configured,
        "aiConfigured": ai.llm.configured,
        "region": v.region,
    }


def _signed_in() -> Viewer:
    v = viewer()
    if not v.email:
        raise HTTPException(401, "Log in first")
    return v


@app.post("/api/connection")
def connect(payload: dict = Body(...)) -> dict:
    """Yuki: checks the key with a read-only call, then stores it encrypted.

    (Exact Online connects through /api/exact/start and the OAuth callback instead.)
    """
    v = _signed_in()
    key = str(payload.get("accessKey", "")).strip()
    region = str(payload.get("region", "be")).strip().lower()
    write = bool(payload.get("write", False))
    if not key:
        raise HTTPException(400, "Enter your Yuki access key")
    if region not in ("be", "nl"):
        raise HTTPException(400, "Choose Belgium or the Netherlands")
    try:
        admins = YukiClient(access_key=key, region=region).administrations()
    except YukiError as exc:
        raise HTTPException(400, f"Yuki did not accept this key: {exc}") from exc
    if not admins:
        raise HTTPException(400, "This key has no administrations in Yuki")
    company = admins[0].get("Name", "") if len(admins) == 1 else f"{len(admins)} administrations"
    try:
        connections.save(v.email, "yuki", {"key": key}, region, write, company)
    except connections.ConnectionError_ as exc:
        raise HTTPException(503, str(exc)) from exc
    clear_cache()
    return {"ok": True, "company": company, "write": write}


@app.put("/api/connection/ai")
def set_ai(payload: dict = Body(...)) -> dict:
    """Opt in or out of AI help for this connection."""
    v = _signed_in()
    if v.mode != "connected":
        raise HTTPException(400, "Connect your books first")
    on = bool(payload.get("on"))
    connections.set_ai(v.email, on)
    return {"ok": True, "ai": on}


@app.delete("/api/connection")
def disconnect() -> dict:
    """Deletes the stored key or tokens: the user sees the demo company until they connect again."""
    v = _signed_in()
    clear_cache()
    connections.delete(v.email)
    forget_ledger(v.email)
    return {"ok": True}


# -- Exact Online: connect by signing in there (OAuth) ----------------------
def _state(email: str, region: str) -> str:
    """Signed, so the callback knows the request started here, for this user and country."""
    nonce = secrets.token_urlsafe(12)
    payload = f"{region}.{nonce}.{int(time.time())}"
    sig = hmac.new(os.getenv("ACCOUNTING_SECRET", "").encode(), f"{email}|{payload}".encode(), "sha256").hexdigest()[:32]
    return f"{payload}.{sig}"


def _check_state(email: str, state: str) -> str:
    try:
        region, nonce, issued, sig = state.split(".")
    except ValueError:
        raise HTTPException(400, "Invalid sign-in state") from None
    want = hmac.new(os.getenv("ACCOUNTING_SECRET", "").encode(), f"{email}|{region}.{nonce}.{issued}".encode(), "sha256").hexdigest()[:32]
    if not hmac.compare_digest(sig, want) or time.time() - int(issued) > 900:
        raise HTTPException(400, "This sign-in link expired or is not yours: connect again")
    return region


@app.post("/api/exact/start")
def exact_start(payload: dict = Body(...)) -> dict:
    """Where to send the browser to sign in with Exact Online."""
    v = _signed_in()
    region = str(payload.get("region", "be")).lower()
    if not exact.credentials(region):
        raise HTTPException(400, "Exact Online is not available for this country yet")
    if not os.getenv("ACCOUNTING_SECRET"):
        raise HTTPException(503, "ACCOUNTING_SECRET is not set on the server, so tokens cannot be stored safely")
    return {"url": exact.authorize_url(region, _state(v.email, region), EXACT_REDIRECT_URI)}


@app.get("/exact/callback")
def exact_callback(code: str = "", state: str = "", error: str = "") -> RedirectResponse:
    """Exact Online sends the browser back here: swap the code for tokens and store them."""
    v = _signed_in()
    if error or not code:
        return RedirectResponse(f"{APP_URL}#connect-failed", status_code=303)
    region = _check_state(v.email, state)
    tokens = exact.exchange_code(region, code, EXACT_REDIRECT_URI)
    client = exact.ExactClient(region, tokens, lambda t: tokens.update(t))
    companies = exact.ExactLedger(client).companies()
    company = companies[0]["name"] if len(companies) == 1 else f"{len(companies)} companies"
    forget_ledger(v.email)
    connections.save(v.email, "exact", client.tokens, region, False, company)
    clear_cache()
    return RedirectResponse(APP_URL, status_code=303)


@app.get("/api/administrations")
def administrations() -> list[dict]:
    return company_list()


@app.post("/api/refresh")
def refresh() -> dict:
    """Clears the cache only; nothing is sent to the bookkeeping platform."""
    clear_cache()
    return {"ok": True}


@app.get("/api/{admin_id}/income-expenses")
def income_expenses(admin_id: str) -> dict:
    admin = next((a for a in company_list() if a["id"] == admin_id), None)
    first = admin["startYear"] if admin else date.today().year
    by_year = {y: balances_at(admin_id, year_end(y)) for y in range(first, date.today().year + 1)}
    # A first financial year can run past 31 December (e.g. 22 Dec 2020 - 31 Dec 2021).
    # Year-end income and cost balances count from the start of the financial year, so the second calendar
    # year then already contains the first: show them as one column.
    extended = (
        first + 1 in by_year
        and reports.first_year_is_extended(by_year[first], by_year[first + 1], year_lines(admin_id, first + 1))
    )
    if extended:
        del by_year[first]
    result = reports.income_and_expenses(by_year)
    result["firstYear"] = (
        {"year": first + 1, "from": admin.get("startDate", ""), "to": f"{first + 1}-12-31"} if extended else None
    )
    # Drop years without any bookings (e.g. a founding year of a few days).
    result["years"] = [
        y for y in result["years"]
        if result["totals"]["income"][y] or result["totals"]["expenses"][y] or result["totals"]["tax"][y]
    ]
    return chartmap.unmap(result)


@app.get("/api/{admin_id}/bank")
def bank(admin_id: str, year: int) -> dict:
    lines = reports.bank_lines(year_lines(admin_id, year), account_names(admin_id))
    # Payments of last year's invoices too.
    reports.link_invoices(lines, invoice_rows(admin_id, year - 1) + invoice_rows(admin_id, year))
    matches = active_matches(admin_id)
    for line in lines:
        m = matches.get(f"bank:{line['id']}")
        if m:
            line["matched"] = m  # the invoice the director linked it to, not linked in the books yet
    unmatched = [line for line in lines if line["status"] == "unmatched"]
    return chartmap.unmap({
        "asOf": year_end(year).isoformat(),
        **reports.key_balances(balances_at(admin_id, year_end(year))),
        "unmatched": {"count": len(unmatched), "total": round(sum(line["amount"] for line in unmatched), 2)},
        "counts": {s: sum(line["status"] == s for line in lines) for s in ("unmatched", "invoice", "booked")},
        "lines": lines,
    })


@app.get("/api/{admin_id}/rekening-courant")
def rekening_courant(admin_id: str, year: int) -> dict:
    accounts = reports.key_balances(balances_at(admin_id, year_end(year)))["rekeningCourant"]
    opening = {
        row["code"]: row["amount"]
        for row in balances_at(admin_id, date(year - 1, 12, 31))
        if row["code"] in {a["code"] for a in accounts}
    }
    lines = year_lines(admin_id, year)
    bank_rows = reports.bank_lines(lines, account_names(admin_id))
    return chartmap.unmap({"asOf": year_end(year).isoformat(),
                           **reports.rekening_courant(accounts, opening, lines, bank_rows)})


MAX_UPLOAD_BYTES = 15 * 1024 * 1024
UPLOAD_TYPES = (".pdf", ".png", ".jpg", ".jpeg", ".heic", ".xml", ".tif", ".tiff")
PHOTO_TYPES = (".jpg", ".jpeg", ".png")
PHOTO_MAX_SIDE = 2400  # px: a receipt stays sharp, a phone photo drops from ~4 MB to a few hundred KB
PHOTO_SHRINK_FROM = 1_000_000  # bytes


def shrink_photo(name: str, data: bytes) -> tuple[str, bytes]:
    """Phone photos are large and slow to upload: resize them to a sharp JPEG."""
    if not name.lower().endswith(PHOTO_TYPES) or len(data) < PHOTO_SHRINK_FROM:
        return name, data
    from PIL import Image, ImageOps

    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    except Exception:  # not a readable image: send it as it is
        return name, data
    img.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE))
    out = io.BytesIO()
    img.convert("RGB").save(out, "JPEG", quality=85, optimize=True)
    if out.tell() >= len(data):
        return name, data
    return f"{Path(name).stem}.jpg", out.getvalue()


@app.get("/api/payment-methods")
def payment_methods() -> list[dict]:
    return cached(("paymethods",), lambda: ledger().payment_methods())


@app.post("/api/{admin_id}/upload")
async def upload(
    admin_id: str,
    file: UploadFile = File(...),
    amount: float = Form(...),
    paymentMethod: int = Form(PRIVATE_PAYMENT),
    remarks: str = Form(""),
    kind: str = Form("purchase"),
    match: str = Form(""),
    matchDay: str = Form(""),
    matchAmount: float = Form(0),
    matchText: str = Form(""),
) -> dict:
    """Uploads a purchase or a sales document (Yuki only). This is the only write the app does.

    `kind`: "purchase" (a receipt or supplier invoice, with how it was paid) or "sales" (an invoice
    you sent a customer: it goes to the sales folder, without a payment method).

    `match`: the payment it is the invoice for (a bank line or check item, see payment_matches),
    remembered for the person signed in so the app shows it as matched until it is booked."""
    v = viewer()
    if not (v.write and v.ledger.can_upload):
        raise HTTPException(403, "Uploads are off: connect with 'Read and upload' first")
    name = Path(file.filename or "").name
    if not name.lower().endswith(UPLOAD_TYPES):
        raise HTTPException(400, f"Unsupported file type: {name or 'no file'}")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "The file is larger than 15 MB")
    if amount <= 0:
        raise HTTPException(400, "Enter the invoice amount")
    if kind not in ("purchase", "sales"):
        raise HTTPException(400, "Unknown kind of invoice")
    if kind == "purchase" and paymentMethod not in {m["id"] for m in payment_methods()}:
        raise HTTPException(400, "Unknown payment method")
    if match and (kind == "sales" or not _MATCH_LINE.fullmatch(match)):  # a payment going out is for a purchase
        raise HTTPException(400, "Unknown payment")
    name, data = shrink_photo(name, data)
    if kind == "sales":
        result = ledger().upload(admin_id, name, data, amount, 0, remarks.strip(), kind="sales")
    else:
        result = ledger().upload(admin_id, name, data, amount, paymentMethod, remarks.strip())
    clear_cache()
    if match and v.email:
        doc = result if isinstance(result, str) and _FILE_ID.fullmatch(result) else ""
        connections.save_payment_match(v.email, admin_id, match, name, doc, round(amount, 2),
                                       payment=_payment(matchDay, matchAmount, matchText))
    return {"ok": True, "fileName": name, "result": result}


_MATCH_LINE = re.compile(r"(bank:|paid:|drop:|fx:)?[0-9a-f]{12}")
# How an invoice was paid when no bank line shows it (said on the Invoices page or in Checks).
PAID_WAYS = ("private", "cash", "card")


def _payment(day, amount, text) -> dict | None:
    """The payment a link is for, as the page sent it: kept to show the link where it isn't listed."""
    try:
        when = date.fromisoformat(str(day)).isoformat()
        value = round(float(amount), 2)
    except (TypeError, ValueError):
        return None
    return {"date": when, "amount": value, "text": str(text or "").strip()[:200]} if value else None


@app.delete("/api/{admin_id}/matches/{line}")
def delete_match(admin_id: str, line: str) -> dict:
    """Forgets that an uploaded invoice is for a payment (the document stays in the books)."""
    v = _signed_in()
    if not _MATCH_LINE.fullmatch(line):
        raise HTTPException(404, "Unknown payment")
    connections.delete_payment_match(v.email, admin_id, line)
    return {"ok": True}


MATCH_STATUSES = ("pending", "open", "overdue", "partial")
MAX_CANDIDATES = 12


def _doc_line_key(doc_id: str) -> str:
    """The 12 hex digits after paid: or drop: for an invoice id."""
    return hashlib.sha1(doc_id.encode()).hexdigest()[:12]


def _purchase_documents(admin_id: str, day: date) -> list[dict]:
    """Purchase documents a payment of `day` can be for that nobody linked a payment to yet: not booked
    yet, or booked and still open. From the payment's year and the year before."""
    rows = []
    for year in (day.year, day.year - 1):
        try:
            rows += invoice_rows(admin_id, year)
        except LedgerError:
            pass  # a year before the books start
    seen, out = set(), []
    for r in rows:
        if (r["kind"] == "purchase" and r["status"] in MATCH_STATUSES and r["amount"] > 0  # no credit notes
                and r.get("id") and r["id"] not in seen):
            seen.add(r["id"])
            out.append(r)
    return out


def _doc_label(r: dict) -> str:
    return " · ".join(x for x in (r.get("contact") or "Not booked yet", r.get("reference")) if x)


@app.get("/api/{admin_id}/match-candidates")
def match_candidates(admin_id: str, day: date, amount: float) -> dict:
    """What a payment may be for, closest first: same amount, then the nearest date."""
    taken = {m["doc"] for m in matches_for(admin_id).values() if m["doc"]}
    rows = [r for r in _purchase_documents(admin_id, day) if r["id"] not in taken]
    paid = abs(amount)

    def score(r: dict) -> tuple:
        owed = r["open"] if r["status"] != "pending" else r["amount"]
        return (round(abs(abs(owed) - paid), 2), abs((date.fromisoformat(r["date"]) - day).days))

    rows.sort(key=score)
    return chartmap.unmap({"candidates": [
        {**{k: r.get(k) for k in ("id", "file", "kind", "contact", "reference", "date", "amount", "open", "status")},
         "same": score(r)[0] < 0.005}
        for r in rows[:MAX_CANDIDATES]
    ]})


@app.post("/api/{admin_id}/matches")
def link_match(admin_id: str, payload: dict = Body(...)) -> dict:
    """Says which document in the books a payment is for (nothing is written to the books)."""
    v = _signed_in()
    line, doc, day = payload.get("line"), payload.get("doc"), payload.get("day")
    payment = _payment(day, payload.get("amount"), payload.get("text"))
    if not (isinstance(line, str) and _MATCH_LINE.fullmatch(line)):
        raise HTTPException(400, "Unknown payment")
    try:
        when = date.fromisoformat(str(day))
    except ValueError as exc:
        raise HTTPException(400, "Unknown payment date") from exc
    r = next((r for r in _purchase_documents(admin_id, when) if doc and doc in (r["id"], r.get("file"))), None)
    if not r:
        raise HTTPException(404, "That document is booked and paid already, or not in your books")
    connections.save_payment_match(v.email, admin_id, line, _doc_label(r), r.get("file") or "", r["amount"],
                                   "document" if r["status"] == "pending" else "invoice", payment=payment)
    return {"ok": True}


@app.post("/api/{admin_id}/invoice-paid")
def invoice_paid(admin_id: str, payload: dict = Body(...)) -> dict:
    """Says how a supplier invoice was paid without a bank line of the company: privately, from the
    company cash or with the company credit card (nothing is written to the books)."""
    v = _signed_in()
    doc, how = payload.get("doc"), payload.get("how")
    if how not in PAID_WAYS:
        raise HTTPException(400, "Unknown way of paying")
    try:
        when = date.fromisoformat(str(payload.get("day")))
    except ValueError as exc:
        raise HTTPException(400, "Unknown invoice date") from exc
    r = next((r for r in _purchase_documents(admin_id, when) if doc and doc in (r["id"], r.get("file"))), None)
    if not r:
        raise HTTPException(404, "That invoice is paid already, or not in your books")
    owed = r["open"] if r["status"] != "pending" else r["amount"]
    line = "paid:" + hashlib.sha1(r["id"].encode()).hexdigest()[:12]
    # An invoice booked in the books may have no file attached: then its id names it.
    connections.save_payment_match(v.email, admin_id, line, _doc_label(r), r.get("file") or r["id"], r["amount"], how,
                                   payment={"date": r["date"], "amount": round(owed, 2), "text": ""})
    return {"ok": True}


@app.post("/api/{admin_id}/invoice-currency")
def invoice_currency(admin_id: str, payload: dict = Body(...)) -> dict:
    """Says a booked invoice is in another currency but was booked as euro (108 zloty as € 108): the
    accountant corrects it (nothing is written to the books). It goes once the booking differs from
    the invoice's own amount."""
    v = _signed_in()
    doc, cur = payload.get("doc"), str(payload.get("currency") or "").strip().upper()
    if not re.fullmatch(r"[A-Z]{3}", cur) or cur == "EUR":
        raise HTTPException(400, "Give the invoice's currency as a code like PLN or USD")
    try:
        when = date.fromisoformat(str(payload.get("day")))
    except ValueError as exc:
        raise HTTPException(400, "Unknown invoice date") from exc
    rows = []
    for year in (when.year, when.year - 1):
        try:
            rows += invoice_rows(admin_id, year)
        except LedgerError:
            pass
    r = next((r for r in rows if doc and doc in (r["id"], r.get("file")) and r["status"] != "pending"), None)
    if not r:
        raise HTTPException(404, "That invoice isn't booked yet, or not in your books")
    line = "fx:" + _doc_line_key(r["id"])
    connections.save_payment_match(v.email, admin_id, line, _doc_label(r), r.get("file") or r["id"], r["amount"], "currency",
                                   payment={"date": r["date"], "amount": round(r["amount"], 2), "text": cur})
    return {"ok": True}


@app.post("/api/{admin_id}/invoice-drop")
def invoice_drop(admin_id: str, payload: dict = Body(...)) -> dict:
    """Says a supplier invoice doesn't belong in the books (not for the company, a copy, a mistake):
    the accountant removes it (nothing is written to the books). It replaces how it was paid."""
    v = _signed_in()
    doc = payload.get("doc")
    try:
        when = date.fromisoformat(str(payload.get("day")))
    except ValueError as exc:
        raise HTTPException(400, "Unknown invoice date") from exc
    r = next((r for r in _purchase_documents(admin_id, when) if doc and doc in (r["id"], r.get("file"))), None)
    if not r:
        raise HTTPException(404, "That invoice is paid already, or not in your books")
    line = "drop:" + hashlib.sha1(r["id"].encode()).hexdigest()[:12]
    connections.save_payment_match(v.email, admin_id, line, _doc_label(r), r.get("file") or r["id"], r["amount"], "drop",
                                   payment={"date": r["date"], "amount": round(r["amount"], 2), "text": r["status"]})
    return {"ok": True}


@app.post("/api/{admin_id}/not-business")
def not_business(admin_id: str, payload: dict = Body(...)) -> dict:
    """Says a bank line wasn't for the company (a private payment from the company's account): the
    accountant books it on the director's current account (nothing is written to the books)."""
    v = _signed_in()
    line = payload.get("line")
    payment = _payment(payload.get("day"), payload.get("amount"), payload.get("text"))
    if not (isinstance(line, str) and line.startswith("bank:") and _MATCH_LINE.fullmatch(line)) or not payment:
        raise HTTPException(400, "Unknown bank line")
    connections.save_payment_match(v.email, admin_id, line, "Not for the company", "", payment["amount"],
                                   "nobusiness", payment=payment)
    return {"ok": True}


@app.post("/api/{admin_id}/documents/{doc}/vat")
def document_vat(admin_id: str, doc: str, payload: dict = Body(...)) -> dict:
    """The VAT on a document not booked yet: typed ({"vat": 12.5}, or null to forget it), or read by
    the AI from the document ({"ai": true})."""
    v = _signed_in()
    if not _FILE_ID.fullmatch(doc):
        raise HTTPException(404, "Unknown document")
    if payload.get("ai"):
        _ai_viewer()
        found = ledger().document_file(admin_id, doc)
        read = ai.read_receipt(Path(found["name"]).name or "invoice.pdf", found["data"], user=ai.user_ref(v.email))
        if read.get("vat") is None:
            raise HTTPException(422, "The AI could not find the VAT on this document: type it instead")
        vat, source = round(abs(read["vat"]), 2), "ai"
    else:
        raw = payload.get("vat")
        try:
            vat = None if raw in (None, "") else round(abs(float(raw)), 2)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, "Type the VAT as an amount") from exc
        source = "you"
    connections.save_document_vat(v.email, admin_id, doc, vat, source)
    return {"ok": True, "vat": vat, "source": source if vat is not None else None}


@app.get("/api/{admin_id}/user-layer/counts")
def user_layer_counts(admin_id: str) -> dict:
    """How much you added for these books, for Settings."""
    v = _signed_in()
    return connections.user_layer_counts(v.email, admin_id)


@app.delete("/api/{admin_id}/user-layer")
def clear_user_layer(admin_id: str) -> dict:
    """Forgets everything you added for these books (nothing in the books changes)."""
    v = _signed_in()
    connections.clear_user_layer(v.email, admin_id)
    return {"ok": True}


@app.get("/api/{admin_id}/user-layer")
def user_layer(admin_id: str) -> dict:
    """What the director added that the books don't have yet, as it changes the numbers:
    - expenses: invoices not booked yet that they linked or said how they paid (total less the VAT,
      the total when the VAT is not known), by invoice date;
    - rc: their current account, from their side (positive: the company owes them): invoices they
      paid privately, bank lines that weren't for the company;
    - lines: the bank lines they handled (linked or not for the company)."""
    v = viewer()
    if not v.email:
        return {"expenses": [], "rc": [], "lines": [], "dropped": [], "currency": []}
    matches = active_matches(admin_id)
    vats = connections.document_vats(v.email, admin_id)
    expenses, seen, rc, dropped, currency = [], set(), [], [], []
    for k, m in sorted(matches.items(), key=lambda km: km[1]["date"]):
        how, pay = m.get("how") or "upload", m.get("payment") or {}
        if how == "currency":  # booked as euro: at the ECB rate of its date, the difference is too much
            cur, day = pay.get("text") or "", m.get("docDate") or pay.get("date") or m["date"]
            r = fx.rate(cur, day)
            if r:
                eur = round(m["amount"] * r, 2)
                diff = round(m["amount"] - eur, 2)
                currency.append({"doc": m["doc"], "line": k, "name": m["fileName"], "date": day, "currency": cur,
                                 "rate": r, "booked": round(m["amount"], 2), "eur": eur, "diff": diff,
                                 "net": diff, "vat": 0, "status": m.get("status"),
                                 "open": round((m.get("docOpen") or 0) * r, 2), "openDiff": round((m.get("docOpen") or 0) * (1 - r), 2)})
                if m.get("status") == "paid":  # paid already: the difference comes off your current account
                    rc.append({"line": k, "date": day, "amount": -diff,
                               "text": f"{m['fileName']}: in {cur}, booked as euro"})
            continue
        if how == "drop":
            vat = vats.get(m["doc"])
            amount = round(m["amount"], 2)
            dropped.append({
                "doc": m["doc"], "line": k, "name": m["fileName"], "date": m.get("docDate") or pay.get("date") or m["date"],
                "amount": amount, "booked": m.get("status") not in ("pending", None),
                "vat": vat["vat"] if vat else None, "vatSource": vat["source"] if vat else None,
                "net": round(amount - vat["vat"], 2) if vat else amount,
            })
            continue
        if m["doc"] and how != "nobusiness" and m.get("status") in ("pending", None) and m["doc"] not in seen:
            seen.add(m["doc"])
            vat = vats.get(m["doc"])
            amount = round(m["amount"], 2)
            expenses.append({
                "doc": m["doc"], "line": k, "how": how, "name": m["fileName"],
                "date": m.get("docDate") or pay.get("date") or m["date"], "amount": amount,
                "vat": vat["vat"] if vat else None, "vatSource": vat["source"] if vat else None,
                "net": round(amount - vat["vat"], 2) if vat else amount,
            })
        if how == "private" and pay:
            rc.append({"line": k, "date": pay["date"], "amount": round(abs(pay["amount"]), 2),
                       "text": f"{m['fileName']}: you paid it privately"})
        elif how == "nobusiness" and pay:
            rc.append({"line": k, "date": pay["date"], "amount": round(pay["amount"], 2),
                       "text": f"{pay['text']}: not for the company"})
    lines = [k for k in matches if k.startswith("bank:")]
    return {"expenses": expenses, "rc": rc, "lines": lines, "dropped": dropped, "currency": currency}


@app.get("/api/{admin_id}/payment-candidates")
def payment_candidates(admin_id: str, day: date, amount: float) -> dict:
    """The payments an invoice of `day` may have been paid with, closest first: bank lines going out
    that nobody booked or linked to an invoice yet, from the invoice's year and the year after."""
    # Lines you linked or marked yourself are listed too, saying so: linking one here moves it.
    mine = matches_for(admin_id)
    rows = []
    for year in (day.year, day.year + 1):
        if year > date.today().year:
            break
        try:
            lines = reports.bank_lines(year_lines(admin_id, year), account_names(admin_id))
            reports.link_invoices(lines, invoice_rows(admin_id, year - 1) + invoice_rows(admin_id, year))
        except LedgerError:
            continue
        rows += [line for line in lines if line["amount"] < 0
                 and (line["status"] in ("unmatched", "unknown") or (line["status"] == "invoice" and not line.get("invoice")))]

    def score(line: dict) -> tuple:
        return (round(abs(abs(line["amount"]) - abs(amount)), 2), abs((date.fromisoformat(line["date"]) - day).days))

    rows.sort(key=score)
    return chartmap.unmap({"candidates": [
        {"line": f"bank:{line['id']}", "date": line["date"], "amount": line["amount"], "text": line["summary"],
         "contact": line["contact"], "status": line["status"], "same": score(line)[0] < 0.005,
         "yours": _yours(mine.get(f"bank:{line['id']}"))}
        for line in rows[:MAX_CANDIDATES]
    ]})


def _yours(m: dict | None) -> str | None:
    """What you said about a payment already, in a few words (None: nothing)."""
    if not m:
        return None
    return "not for the company, you said" if m.get("how") == "nobusiness" else f"linked by you to {m['fileName']}"


def matches_for(admin_id: str) -> dict[str, dict]:
    v = viewer()
    return connections.payment_matches(v.email, admin_id) if v.email else {}


def active_matches(admin_id: str) -> dict[str, dict]:
    """The links the director made that the books don't have yet. Once the books link them (the
    invoice is paid, or the bank line is booked or paid against an invoice), the books win: the link
    is deleted, so it never comes back if the books change again later."""
    matches = matches_for(admin_id)
    if not matches:
        return {}
    years = set()
    for m in matches.values():
        for d in (m["date"], (m.get("payment") or {}).get("date")):
            if d:
                years |= {int(d[:4]), int(d[:4]) - 1}
    docs, lines, loaded = {}, {}, set()
    for year in sorted(y for y in years if y <= date.today().year):
        try:
            rows = invoice_rows(admin_id, year)
            year_bank = reports.bank_lines(year_lines(admin_id, year), account_names(admin_id))
            reports.link_invoices(year_bank, invoice_rows(admin_id, year - 1) + rows)
        except LedgerError:
            continue  # a year before the books start
        loaded.add(str(year))
        for r in rows:
            for k in (r.get("id"), r.get("file")):
                if k:
                    docs[k] = r
        lines.update({f"bank:{line['id']}": line for line in year_bank})
    out, overruled = {}, []
    v = viewer()
    # Ways of paying saved before an invoice without a file was named by its id: find it by the key.
    by_key = {_doc_line_key(r["id"]): r for r in docs.values() if r.get("id")}
    for k, m in matches.items():
        if not m["doc"] and k.startswith(("paid:", "drop:")) and k[5:] in by_key:
            r = by_key[k[5:]]
            m["doc"] = r.get("file") or r["id"]
            if v.email:
                connections.set_payment_match_doc(v.email, admin_id, k, m["doc"])
        doc, line = docs.get(m["doc"]) if m["doc"] else None, lines.get(k)
        how = m.get("how")
        gone = how in ("drop", "currency") and m["doc"] and not doc and (m.get("payment") or {}).get("date", "")[:4] in loaded
        if how == "currency":  # it goes once the books have it in euro (or no longer have it), paid or not
            if gone or (doc and doc.get("foreign")):
                overruled.append(k)
            else:
                out[k] = {**m, "status": doc["status"] if doc else None, "docDate": doc["date"] if doc else None,
                          "docOpen": doc["open"] if doc else None}
            continue
        if gone or (doc and doc["status"] == "paid") or (
                line and (line["status"] == "booked" or (line["status"] == "invoice" and line.get("invoice")))):
            overruled.append(k)
            continue
        out[k] = {**m, "status": doc["status"] if doc else None, "docDate": doc["date"] if doc else None}
    for k in overruled:
        connections.delete_payment_match(v.email, admin_id, k)
    return out


def invoice_rows(admin_id: str, year: int) -> list[dict]:
    lines = year_lines(admin_id, year)
    docs = in_euro(year_documents(admin_id, "sales", year) + year_documents(admin_id, "purchase", year), lines)
    open_items = cached(
        ("open", admin_id),
        lambda: ledger().open_items(admin_id, "sales") + ledger().open_items(admin_id, "purchase"),
    )
    booked = {line["document"] for line in lines if line.get("document")}
    return reports.invoices(docs, open_items, booked, date.today())


def in_euro(docs: list[dict], lines: list[dict]) -> list[dict]:
    """The books don't say a document's currency, only its amount on the document: 108 for 108 zloty.
    Once booked, the supplier (44..) or customer (40..) account has it in euro: that amount counts,
    the one on the document is kept in `foreign`."""
    booked: dict[str, float] = {}
    for line in lines:
        if line.get("document") and line["account"][:2] in ("40", "44"):
            d = line["document"]
            booked[d] = max(booked.get(d, 0.0), abs(line["amount"]))  # the invoice's own booking, not its payments
    out = []
    for d in docs:
        eur = booked.get(d["id"])
        if eur and d["amount"] and abs(eur - abs(d["amount"])) > 0.01:
            out.append({**d, "amount": round(eur if d["amount"] > 0 else -eur, 2), "foreign": {"amount": d["amount"]}})
        else:
            out.append(d)
    return out


DOCUMENT_TYPES = (  # first bytes -> what the browser gets
    (b"%PDF", "application/pdf", ".pdf"),
    (b"\x89PNG", "image/png", ".png"),
    (b"\xff\xd8", "image/jpeg", ".jpg"),
    (b"GIF8", "image/gif", ".gif"),
    (b"II*\x00", "image/tiff", ".tif"),
    (b"MM\x00*", "image/tiff", ".tif"),
)
_FILE_ID = re.compile(r"[\w{}-]{1,80}")


def document_type(name: str, data: bytes) -> tuple[str, str]:
    """Content type and file extension, from the file's first bytes (platforms rarely say)."""
    for magic, mime, ext in DOCUMENT_TYPES:
        if data.startswith(magic):
            return mime, ext
    if data.lstrip(b"\xef\xbb\xbf \r\n\t").startswith(b"<"):
        return "text/xml; charset=utf-8", ".xml"  # e-invoices (UBL / Peppol)
    return "application/octet-stream", Path(name).suffix.lower()


@app.get("/api/{admin_id}/documents/{file_id}")
def document_file(admin_id: str, file_id: str) -> Response:
    """An invoice's file as uploaded (PDF, photo or XML), to open in the browser."""
    if not _FILE_ID.fullmatch(file_id):
        raise HTTPException(404, "Unknown document")
    found = ledger().document_file(admin_id, file_id)  # not cached: files can be large
    mime, ext = document_type(found["name"], found["data"])
    name = Path(found["name"]).name or f"invoice{ext}"
    if ext and not name.lower().endswith(ext):
        name += ext
    disposition = "inline" if mime != "application/octet-stream" else "attachment"
    headers = {
        "Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(name)}",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, max-age=300",
    }
    # The file comes from whoever made the invoice: an XML file could carry scripts, so it may
    # never run them on this site. PDFs and images can't (and Chrome won't show a PDF in a sandbox).
    if not (mime == "application/pdf" or mime.startswith("image/")):
        headers["Content-Security-Policy"] = "sandbox"
    return Response(found["data"], media_type=mime, headers=headers)


@app.get("/api/{admin_id}/documents/{file_id}/preview")
def document_preview(admin_id: str, file_id: str) -> dict:
    """The invoice for the drawer: its pages as images, or an XML e-invoice's text."""
    if not _FILE_ID.fullmatch(file_id):
        raise HTTPException(404, "Unknown document")
    found = ledger().document_file(admin_id, file_id)
    mime, _ = document_type(found["name"], found["data"])
    return preview.preview(mime, found["data"])


def history_lines(admin_id: str, year: int) -> list[dict]:
    """Every booking line from the company's start to the end of `year` (one call per year, cached):
    what the checks need to say which supplier, payment or month an account total is made of."""
    company = next((c for c in company_list() if c["id"] == admin_id), None)
    first = company["startYear"] if company else year
    return [line for y in range(min(first, year), year + 1) for line in year_lines(admin_id, y)]


def computed_checks(admin_id: str, year: int) -> list[dict]:
    """What the rules find (app/checks.py), before anything the director did with it."""
    bank_rows = reports.bank_lines(year_lines(admin_id, year), account_names(admin_id))
    return checks.run_all(bank_rows, invoice_rows(admin_id, year), balances_at(admin_id, year_end(year)), date.today(),
                          year_end(year), vat_quarters=vat_quarters(admin_id, year)["quarters"],
                          history=history_lines(admin_id, year))


@app.get("/api/{admin_id}/checks")
def run_checks(admin_id: str, year: int) -> dict:
    """The checks, the last AI review of the bookings, and what was done with each item.

    Only for someone signed in (`saved`): a visitor's answers and mailed marks last until the page
    reloads, since there is nobody to keep them for.
    """
    v = viewer()
    found = computed_checks(admin_id, year)
    matches = active_matches(admin_id)
    if year == date.today().year and v.email:
        # A payment without a bank line (a booking on a supplier or the unknown account) that no check
        # lists any more: the books placed it, so they win over the link (see active_matches).
        listed = {i.get("line") for c in found for i in c.get("items") or []}
        for k in [k for k in matches if not k.startswith(("bank:", "paid:", "drop:", "fx:")) and k not in listed]:
            connections.delete_payment_match(v.email, admin_id, k)
            del matches[k]
    found = checks.apply_matches(found, matches)
    saved = bool(v.email)
    review = connections.check_review(v.email, admin_id, year) if saved else None
    if review:
        found = sorted(found + review["checks"], key=lambda c: checks.OWNERS.index(c["owner"]))
    return chartmap.unmap({
        "asOf": year_end(year).isoformat(),
        "checks": found,
        "saved": saved,
        "state": connections.check_state(v.email, admin_id) if saved else {},
        "reviewedAt": review["at"] if review else None,
    })


MAX_STATE_KEYS = 500


@app.put("/api/{admin_id}/checks/state")
def save_check_state(admin_id: str, payload: dict = Body(...)) -> dict:
    """Remembers what the director did with check items: `sent` (true: mailed today), `answer`
    and `note` (a reply to a check for you). A field left out stays as it was."""
    v = _signed_in()
    keys = payload.get("keys")
    if not isinstance(keys, list) or not keys or len(keys) > MAX_STATE_KEYS \
            or not all(isinstance(k, str) and re.fullmatch(r"[0-9a-f]{12}", k) for k in keys):
        raise HTTPException(400, "Unknown check items")
    changes: dict = {}
    if "sent" in payload:
        changes["sent"] = date.today().isoformat() if payload["sent"] else None
    for field, limit in (("answer", 30), ("note", 500)):
        if field in payload:
            value = payload[field]
            if value is not None and not isinstance(value, str):
                raise HTTPException(400, f"Invalid {field}")
            changes[field] = (value or "").strip()[:limit] or None
    if not changes:
        raise HTTPException(400, "Nothing to change")
    return {"state": connections.set_check_state(v.email, admin_id, keys, changes)}


@app.get("/api/{admin_id}/invoices")
def invoices(admin_id: str, year: int) -> dict:
    rows = invoice_rows(admin_id, year)

    def summary(kind: str) -> dict:
        items = [r for r in rows if r["kind"] == kind]
        unpaid = [r for r in items if r["status"] in ("open", "partial", "overdue")]
        pending = [r for r in items if r["status"] == "pending"]
        return {
            "count": len(items),
            "total": round(sum(r["amount"] for r in items), 2),
            "unpaidCount": len(unpaid),
            "unpaidTotal": round(sum(r["open"] for r in unpaid), 2),
            "pendingCount": len(pending),
            "pendingTotal": round(sum(r["amount"] for r in pending), 2),
        }

    active = active_matches(admin_id)
    linked = {m["doc"]: {"line": k, **m} for k, m in active.items() if m["doc"] and m.get("how") != "currency"}
    wrong = {m["doc"]: {"line": k, "currency": (m.get("payment") or {}).get("text")}
             for k, m in active.items() if m["doc"] and m.get("how") == "currency"}
    # What you added, by the invoice's file, or its id when the books have no file for it.
    rows = [{**r, "matched": linked[key]} if (key := r.get("file") or r["id"]) in linked else r for r in rows]
    rows = [{**r, "wrongCurrency": wrong[key]} if (key := r.get("file") or r["id"]) in wrong else r for r in rows]
    return {"sales": summary("sales"), "purchase": summary("purchase"), "invoices": rows}


@app.get("/api/{admin_id}/vat")
def vat_quarters(admin_id: str, year: int) -> dict:
    """VAT per quarter: to pay or to get back, due date, settled or not (app/vat.py)."""
    today = date.today()
    later = year_lines(admin_id, year + 1) if year < today.year else []
    get_returns = getattr(ledger(), "vat_returns", None)
    try:
        returns = cached(("vatreturns", admin_id, year), lambda: get_returns(admin_id, year)) if get_returns else {}
    except LedgerError:
        returns = {}  # the status is extra: the figures come from the bookings
    pending = [r for r in invoice_rows(admin_id, year) if r["kind"] == "purchase" and r["status"] == "pending"]
    region = viewer().region or "be"
    return {"region": region,
            **vat.quarters(year_lines(admin_id, year), year, later_lines=later, returns=returns,
                           pending=pending, today=today, region=region)}


# -- AI help (opt-in; app/ai.py) ---------------------------------------------
# The usage page of learnfromdata.ai reads what the AI cost (behind X-Usage-Key and the gate).
app.include_router(usage_router(ai.store, app="accounting"), prefix="/api/v1")


@app.exception_handler(ai.AIError)
async def ai_error(_: Request, exc: ai.AIError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=503 if isinstance(exc, ai.AIUnavailable) else 400)


def _ai_viewer() -> Viewer:
    v = viewer()
    if not ai.llm.configured:
        raise HTTPException(503, "AI help is not set up on the server")
    if not v.ai:
        raise HTTPException(403, "Log in to use AI help" if not v.email else "Turn on AI help under Books first")
    return v


@app.post("/api/ai/receipt")
async def ai_receipt(file: UploadFile = File(...), kind: str = Form("purchase")) -> dict:
    """Reads supplier (the customer, for a sales invoice), date, number, total and VAT from a receipt,
    to prefill the upload."""
    v = _ai_viewer()
    name = Path(file.filename or "").name
    if not name.lower().endswith(UPLOAD_TYPES):
        raise HTTPException(400, f"Unsupported file type: {name or 'no file'}")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "The file is empty or larger than 15 MB")
    if kind == "sales":
        return ai.read_receipt(name, data, user=ai.user_ref(v.email), sales=True)
    return ai.read_receipt(name, data, user=ai.user_ref(v.email))


@app.post("/api/{admin_id}/ai/bank")
def ai_bank(admin_id: str, year: int) -> dict:
    """What each unmatched bank line probably is: an open invoice or an account."""
    v = _ai_viewer()
    lines = [line for line in reports.bank_lines(year_lines(admin_id, year), account_names(admin_id))
             if line["status"] == "unmatched"]
    found = ai.bank_suggestions(lines, invoice_rows(admin_id, year), _own_accounts(admin_id), user=ai.user_ref(v.email))
    return chartmap.unmap({"suggestions": found, "considered": min(len(lines), ai.MAX_BANK_LINES),
                           "unmatched": len(lines)})


MAX_MAIL_POINTS = 40
MAX_MAIL_ITEMS = 200


def _mail_points(raw) -> list[dict]:
    """The points the page put in the mail (ticked items and answers), within limits."""
    points, items = [], 0
    for p in raw if isinstance(raw, list) else []:
        if not isinstance(p, dict) or not isinstance(p.get("line"), str) or not isinstance(p.get("items"), list):
            continue
        texts = [str(i)[:400] for i in p["items"] if isinstance(i, str) and i.strip()][:MAX_MAIL_ITEMS - items]
        if texts:
            points.append({"line": p["line"][:300], "items": texts})
            items += len(texts)
        if len(points) >= MAX_MAIL_POINTS or items >= MAX_MAIL_ITEMS:
            break
    return points


@app.post("/api/{admin_id}/ai/mail")
def ai_mail(admin_id: str, year: int, payload: dict = Body(...)) -> dict:
    """The mail to the accountant, written from the points the director ticked on the Checks page."""
    v = _ai_viewer()
    points = _mail_points(payload.get("points"))
    company = next((a["name"] for a in company_list() if a["id"] == admin_id), v.company)
    text = ai.accountant_mail(points, company=company, platform=PLATFORM_NAMES.get(v.ledger.platform, ""),
                              language=str(payload.get("language", "nl")), user=ai.user_ref(v.email))
    return {"text": text}


def _facts(admin_id: str, year: int) -> dict:
    """What the AI may answer from: figures computed by the code, never estimated."""
    pnl = income_expenses(admin_id)
    bank_now = bank(admin_id, year)
    inv = invoices(admin_id, year)
    open_rows = [r for r in inv["invoices"] if r["status"] in ("open", "partial", "overdue", "pending")]
    company = next((a for a in company_list() if a["id"] == admin_id), {})
    return {
        "company": company.get("name", ""),
        "selectedYear": year,
        "resultsByYear": {k: pnl[k] for k in ("years", "totals", "incomeGroups", "expenses", "tax")},
        "bank": {"asOf": bank_now["asOf"], "accounts": bank_now["bank"], "rekeningCourant": bank_now["rekeningCourant"],
                 "unmatched": bank_now["unmatched"]},
        "invoices": {"sales": inv["sales"], "purchase": inv["purchase"],
                     "openOrNotBooked": [{k: r[k] for k in ("kind", "date", "contact", "reference", "amount", "open",
                                                            "dueDate", "status")} for r in open_rows[:60]]},
        "checks": [{"title": c["title"], "text": c["text"], "amount": c.get("amount")}
                   for c in run_checks(admin_id, year)["checks"]],
    }


@app.post("/api/{admin_id}/ai/duplicates")
def ai_duplicates(admin_id: str, year: int) -> dict:
    """For each possible duplicate: are the documents the same invoice, read side by side?"""
    v = _ai_viewer()
    found = next((c for c in computed_checks(admin_id, year) if c["id"] == "invoice-duplicates"), None)
    groups = [{"key": i["key"], "docs": i.get("docs") or []} for i in (found or {}).get("items", [])]
    verdicts = ai.compare_duplicates(groups, lambda file: ledger().document_file(admin_id, file),
                                     user=ai.user_ref(v.email))
    return {"verdicts": verdicts}


@app.post("/api/{admin_id}/ai/review")
def ai_review(admin_id: str, year: int) -> dict:
    """Cost bookings on an account that looks odd: kept as this year's review until run again."""
    v = _ai_viewer()
    names = {code: reports.clean_name(name) for code, name in account_names(admin_id).items()}
    groups = checks.booking_groups(year_lines(admin_id, year), names)
    accounts = {code: name for code, name in names.items() if code.startswith(checks.REVIEW_PREFIXES)}
    flags = ai.review_bookings(groups, accounts, user=ai.user_ref(v.email))
    found = checks.review_check(flags, groups, names)
    # Kept for someone signed in; locally on the demo company (no user) only shown.
    at = connections.save_check_review(v.email, admin_id, year, {"checks": found}) if v.email else date.today().isoformat()
    return chartmap.unmap({"checks": found, "reviewedAt": at, "reviewed": len(groups)})


@app.post("/api/{admin_id}/ai/ask")
def ai_ask(admin_id: str, payload: dict = Body(...)) -> dict:
    """A question about the books, answered from the figures the app computed."""
    v = _ai_viewer()
    year = int(payload.get("year") or date.today().year)
    history = payload.get("history") if isinstance(payload.get("history"), list) else []
    text = ai.answer(str(payload.get("question", "")), history, _facts(admin_id, year), user=ai.user_ref(v.email))
    return {"answer": text}


def _own_accounts(admin_id: str) -> dict[str, str]:
    """The company's accounts under their own codes (before any mapping)."""
    inner = getattr(ledger(), "inner", ledger())
    return {code: reports.clean_name(name) for code, name in inner.account_names(admin_id).items()}


@app.get("/api/{admin_id}/chart")
def chart(admin_id: str) -> dict:
    """The stored mapping of a Dutch chart of accounts, with every account and the roles."""
    v = _signed_in()
    mapping = connections.chart_mappings(v.email).get(admin_id, {}) if v.mode in ("connected", "local") else {}
    accounts = _own_accounts(admin_id)
    return {
        "roles": chartmap.ROLES,
        "mapped": bool(mapping),
        "accounts": [{"code": c, "name": n, "role": mapping.get(c)} for c, n in sorted(accounts.items())],
        "unmapped": sum(1 for c in accounts if c not in mapping) if mapping else 0,
    }


@app.post("/api/{admin_id}/ai/chart")
def ai_chart(admin_id: str) -> dict:
    """Proposed roles for a Dutch chart of accounts; nothing changes until the user saves them."""
    v = _ai_viewer()
    accounts = _own_accounts(admin_id)
    proposed = ai.map_chart(accounts, user=ai.user_ref(v.email))
    return {"accounts": [{"code": c, "name": n, "role": proposed.get(c, "balance")} for c, n in sorted(accounts.items())]}


@app.put("/api/{admin_id}/chart")
def save_chart(admin_id: str, payload: dict = Body(...)) -> dict:
    """Stores the confirmed roles: from then on the reports use them."""
    v = _signed_in()
    if v.mode not in ("connected", "local"):
        raise HTTPException(400, "Connect your books first")
    accounts = _own_accounts(admin_id)
    raw = payload.get("mapping") if isinstance(payload.get("mapping"), dict) else {}
    mapping = {str(c): r for c, r in raw.items() if str(c) in accounts and r in chartmap.ROLES}
    if not mapping:
        raise HTTPException(400, "Nothing to save")
    connections.save_chart_mapping(v.email, admin_id, mapping)
    clear_cache()
    return {"ok": True, "mapped": len(mapping)}


@app.delete("/api/{admin_id}/chart")
def delete_chart(admin_id: str) -> dict:
    v = _signed_in()
    connections.save_chart_mapping(v.email, admin_id, {})
    clear_cache()
    return {"ok": True}
