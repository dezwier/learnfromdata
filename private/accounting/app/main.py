"""Accounting web app backed by the Yuki SOAP API.

Online, anyone can open it: visitors see a fictional company (app/demo.py); a signed-in user
can connect their own Yuki with an access key, read-only or with uploads allowed. The key is
stored encrypted (app/connections.py) and never sent back to the browser.
Run locally with `make run`, then open http://127.0.0.1:8000.
The only write to Yuki is uploading a purchase document (e.g. a receipt paid privately), and
only for connections that allow it.
"""

from __future__ import annotations

import contextvars
import hashlib
import hmac
import io
import logging
import os
import threading
import time
from datetime import date
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, TypeVar, Union

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import checks, connections, reports
from .demo import DemoClient
from .yuki import PRIVATE_PAYMENT, YukiClient, YukiError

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
    if GATE_SECRET and request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("origin") != PRIVATE_ORIGIN:
        return PlainTextResponse("Forbidden", status_code=403)
    token = _viewer.set(resolve_viewer(request))
    try:
        return await call_next(request)
    finally:
        _viewer.reset(token)

app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

SALES_FOLDER, PURCHASE_FOLDER = 2, 1
T = TypeVar("T")


Client = Union[YukiClient, DemoClient]
# The owner's own key from the environment, used when the owner has not stored one (and locally).
OWNER_EMAILS = {e.strip().lower() for e in os.getenv("ACCOUNTING_OWNERS", "dewaele.desire@gmail.com").split(",") if e.strip()}
LOGIN_URL = os.getenv("ACCOUNTING_LOGIN_URL", f"{PRIVATE_ORIGIN}/login?next=/accounting/")


@dataclass
class Viewer:
    email: str  # "" when not signed in
    client: Client
    mode: str  # "demo" | "yuki" | "owner"
    write: bool
    company: str = ""

    @property
    def scope(self) -> str:
        """Cache namespace: one per user and key, so nobody ever sees another's data."""
        if self.mode == "demo":
            return "demo"
        key = getattr(self.client, "access_key", "")
        return hashlib.sha256(f"{self.email}|{key}".encode()).hexdigest()[:16]


_viewer: contextvars.ContextVar[Viewer | None] = contextvars.ContextVar("viewer", default=None)
_clients: dict[tuple, YukiClient] = {}
_clients_lock = threading.Lock()


def yuki_client(key: str, region: str, write: bool) -> YukiClient:
    """One client per key, so its Yuki session is reused across requests."""
    k = (hashlib.sha256(key.encode()).hexdigest(), region, write)
    with _clients_lock:
        if k not in _clients:
            _clients[k] = YukiClient(access_key=key, region=region, can_write=write)
        return _clients[k]


def owner_key_allowed(email: str) -> bool:
    return bool(os.getenv("YUKI_ACCESS_KEY")) and (email in OWNER_EMAILS or not GATE_SECRET)


def resolve_viewer(request: Request) -> Viewer:
    # Online, nginx sets X-User-Email from the login (empty when signed out); without the gate
    # (locally) the app is single-user and uses the key in .env.
    email = request.headers.get("x-user-email", "").strip().lower() if GATE_SECRET else "local"
    if email:
        conn = connections.get(email) if GATE_SECRET or os.getenv("ACCOUNTING_SECRET") else None
        if conn and conn.access_key:
            return Viewer(email, yuki_client(conn.access_key, conn.region, conn.write), "yuki", conn.write, conn.company)
        env_key = os.getenv("YUKI_ACCESS_KEY", "")
        # An owner who disconnected keeps a row without a key: show them the demo, not the server key.
        if env_key and not conn and owner_key_allowed(email):
            return Viewer(email, yuki_client(env_key, os.getenv("YUKI_REGION", "be"), True), "owner", True)
    return Viewer("" if email == "local" else email, DemoClient(), "demo", False)


def viewer() -> Viewer:
    v = _viewer.get()
    if v is None:  # outside a request (tests calling helpers directly)
        v = Viewer("", DemoClient(), "demo", False)
    return v


def get_client() -> Client:
    return viewer().client


log = logging.getLogger("accounting")


@app.exception_handler(Exception)
async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    # Show the reason instead of a bare "HTTP 500"; the full traceback goes to the logs.
    log.exception("Unhandled error")
    return JSONResponse({"detail": f"Unexpected error: {type(exc).__name__}: {exc}"}, status_code=500)


@app.exception_handler(YukiError)
async def yuki_error(_: Request, exc: YukiError) -> JSONResponse:
    return JSONResponse({"detail": f"Yuki: {exc}"}, status_code=502)


# -- caching ---------------------------------------------------------------
_cache: dict[tuple, tuple[float, object]] = {}
_cache_lock = threading.Lock()
CACHE_SECONDS = 300


def cached(key: tuple, loader: Callable[[], T]) -> T:
    """Small TTL cache so switching tabs and years doesn't refetch Yuki data (per user)."""
    key = (viewer().scope, *key)
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_SECONDS:
            return hit[1]  # type: ignore[return-value]
    value = loader()
    with _cache_lock:
        _cache[key] = (now, value)
    return value


def clear_cache(everyone: bool = False) -> None:
    """Forget the current user's cached data (or everyone's)."""
    scope = viewer().scope
    with _cache_lock:
        for k in [k for k in _cache if everyone or k[0] == scope]:
            del _cache[k]


# -- data helpers ----------------------------------------------------------
def year_end(year: int) -> date:
    return min(date(year, 12, 31), date.today())


def balances_at(admin_id: str, on: date) -> list[dict]:
    return cached(("balance", admin_id, on), lambda: get_client().gl_account_balance(admin_id, on))


def year_lines(admin_id: str, year: int) -> list[dict]:
    return cached(
        ("lines", admin_id, year),
        lambda: get_client().transaction_details(admin_id, date(year, 1, 1), year_end(year)),
    )


def account_names(admin_id: str) -> dict[str, str]:
    def load() -> dict[str, str]:
        try:
            scheme = get_client().gl_account_scheme(admin_id)
        except YukiError:
            return {}
        return {a["code"]: a.get("descripton") or a.get("descriptionNL") or "" for a in scheme if a.get("code")}

    return cached(("names", admin_id), load)


def admin_list() -> list[dict]:
    def load() -> list[dict]:
        out = []
        for row in get_client().administrations():
            start = row.get("StartDate", "")[:4]
            out.append(
                {
                    "id": row.get("ID", ""),
                    "name": row.get("Name", ""),
                    "startYear": int(start) if start.isdigit() else date.today().year,
                    "startDate": row.get("StartDate", "")[:10],
                }
            )
        return out

    return cached(("admins",), load)


def documents_in_folder(folder: int, year: int) -> list[dict]:
    return cached(("docs", folder, year), lambda: get_client().documents_in_folder(folder, date(year, 1, 1), date(year, 12, 31)))


# -- routes ----------------------------------------------------------------
@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/config")
def config() -> dict:
    v = viewer()
    return {
        "configured": True,
        "defaultAdministrationId": os.getenv("YUKI_ADMINISTRATION_ID", "") if v.mode == "owner" else "",
    }


@app.get("/api/me")
def me() -> dict:
    """Who is looking, and at what: the demo company or their own Yuki."""
    v = viewer()
    company = v.company
    if v.mode == "owner" and not company:
        try:
            names = [a["name"] for a in admin_list()]
            company = names[0] if len(names) == 1 else f"{len(names)} administrations"
        except YukiError:
            company = ""
    return {
        "signedIn": bool(v.email) and v.email != "local",
        "email": "" if v.email == "local" else v.email,
        "mode": v.mode,
        "write": v.write,
        "company": company,
        # Owners can go back from the demo to the key on the server.
        "serverKey": v.mode == "demo" and bool(v.email) and owner_key_allowed(v.email),
        "canConnect": bool(os.getenv("ACCOUNTING_SECRET")),
        "loginUrl": LOGIN_URL,
    }


def _signed_in() -> Viewer:
    v = viewer()
    if not v.email:
        raise HTTPException(401, "Log in first")
    return v


@app.post("/api/connection")
def connect(payload: dict = Body(...)) -> dict:
    """Checks the key against Yuki (read-only call), then stores it encrypted."""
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
        connections.save(v.email, key, region, write, company)
    except connections.ConnectionError_ as exc:
        raise HTTPException(503, str(exc)) from exc
    clear_cache()
    return {"ok": True, "company": company, "write": write}


@app.patch("/api/connection")
def change_access(payload: dict = Body(...)) -> dict:
    v = _signed_in()
    if v.mode != "yuki":
        raise HTTPException(400, "No Yuki connection to change")
    connections.set_write(v.email, bool(payload.get("write", False)))
    return {"ok": True, "write": bool(payload.get("write", False))}


@app.delete("/api/connection")
def disconnect() -> dict:
    """Deletes the stored key. An owner on the server's key gets a row without a key, so they see the demo.

    From the demo, an owner's DELETE removes that row again: back to the server's key.
    """
    v = _signed_in()
    clear_cache()
    if v.mode == "owner":
        try:
            connections.save(v.email, "", "be", False, "")
        except connections.ConnectionError_ as exc:
            raise HTTPException(503, str(exc)) from exc
    else:
        connections.delete(v.email)
    return {"ok": True}


@app.get("/api/administrations")
def administrations() -> list[dict]:
    return admin_list()


@app.post("/api/refresh")
def refresh() -> dict:
    """Clears the local cache only; nothing is sent to Yuki."""
    clear_cache()
    return {"ok": True}


@app.get("/api/{admin_id}/income-expenses")
def income_expenses(admin_id: str) -> dict:
    admin = next((a for a in admin_list() if a["id"] == admin_id), None)
    first = admin["startYear"] if admin else date.today().year
    by_year = {y: balances_at(admin_id, year_end(y)) for y in range(first, date.today().year + 1)}
    # A first financial year can run past 31 December (e.g. 22 Dec 2020 - 31 Dec 2021).
    # Yuki's year-end P&L balances are financial-year-to-date, so the second calendar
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
    return result


@app.get("/api/{admin_id}/bank")
def bank(admin_id: str, year: int) -> dict:
    lines = reports.bank_lines(year_lines(admin_id, year), account_names(admin_id))
    unmatched = [line for line in lines if line["status"] == "unmatched"]
    return {
        "asOf": year_end(year).isoformat(),
        **reports.key_balances(balances_at(admin_id, year_end(year))),
        "unmatched": {"count": len(unmatched), "total": round(sum(line["amount"] for line in unmatched), 2)},
        "counts": {s: sum(line["status"] == s for line in lines) for s in ("unmatched", "invoice", "booked")},
        "lines": lines,
    }


@app.get("/api/{admin_id}/rekening-courant")
def rekening_courant(admin_id: str, year: int) -> dict:
    accounts = reports.key_balances(balances_at(admin_id, year_end(year)))["rekeningCourant"]
    opening = {
        row["Code"]: float(row.get("Amount") or 0)
        for row in balances_at(admin_id, date(year - 1, 12, 31))
        if row.get("Code") in {a["code"] for a in accounts}
    }
    lines = year_lines(admin_id, year)
    bank_rows = reports.bank_lines(lines, account_names(admin_id))
    return {"asOf": year_end(year).isoformat(), **reports.rekening_courant(accounts, opening, lines, bank_rows)}


MAX_UPLOAD_BYTES = 15 * 1024 * 1024
UPLOAD_TYPES = (".pdf", ".png", ".jpg", ".jpeg", ".heic", ".xml", ".tif", ".tiff")
PHOTO_TYPES = (".jpg", ".jpeg", ".png")
PHOTO_MAX_SIDE = 2400  # px: a receipt stays sharp, a phone photo drops from ~4 MB to a few hundred KB
PHOTO_SHRINK_FROM = 1_000_000  # bytes


def shrink_photo(name: str, data: bytes) -> tuple[str, bytes]:
    """Phone photos are large and slow to send to Yuki: resize them to a sharp JPEG."""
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
    rows = cached(("paymethods",), lambda: get_client().payment_methods())
    return [{"id": int(r["ID"]), "name": r.get("Description", "")} for r in rows if r.get("ID", "").isdigit()]


@app.post("/api/{admin_id}/upload")
async def upload(
    admin_id: str,
    file: UploadFile = File(...),
    amount: float = Form(...),
    paymentMethod: int = Form(PRIVATE_PAYMENT),
    remarks: str = Form(""),
) -> dict:
    """Uploads a purchase document to Yuki. This is the only write the app does."""
    if not viewer().write:
        raise HTTPException(403, "Uploads are off: allow uploads in your Yuki connection first")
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
    if paymentMethod not in {m["id"] for m in payment_methods()}:
        raise HTTPException(400, "Unknown payment method")
    name, data = shrink_photo(name, data)
    result = get_client().upload_document(admin_id, name, data, amount, paymentMethod, remarks.strip())
    clear_cache()
    return {"ok": True, "fileName": name, "result": result}


def invoice_rows(admin_id: str, year: int) -> list[dict]:
    yc = get_client()
    docs = documents_in_folder(SALES_FOLDER, year) + documents_in_folder(PURCHASE_FOLDER, year)
    open_items = cached(
        ("open", admin_id),
        lambda: yc.outstanding(admin_id, "debtors") + yc.outstanding(admin_id, "creditors"),
    )
    booked = {line["documentID"] for line in year_lines(admin_id, year) if line.get("documentID")}
    return reports.invoices(docs, open_items, booked, date.today())


@app.get("/api/{admin_id}/checks")
def run_checks(admin_id: str, year: int) -> dict:
    bank_rows = reports.bank_lines(year_lines(admin_id, year), account_names(admin_id))
    found = checks.run_all(bank_rows, invoice_rows(admin_id, year), balances_at(admin_id, year_end(year)), date.today())
    return {"asOf": year_end(year).isoformat(), "checks": found}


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

    return {"sales": summary("sales"), "purchase": summary("purchase"), "invoices": rows}
