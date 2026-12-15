"""Bank: your KBC accounts, read through Enable Banking (PSD2), as income and spending.

Online it runs as a Railway service with no public domain. The website's nginx lets only the
admins in (private/auth's /_check) and adds `X-Private-Gate`; requests without it are refused.
Locally (no PRIVATE_GATE_SECRET) it is open on 127.0.0.1; `make demo` shows made-up accounts.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT.parent / ".env")

from . import categories, enablebanking, reports, store, sync  # noqa: E402
from .enablebanking import BankError, EnableBanking, Psu  # noqa: E402

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("bank")

GATE_SECRET = os.getenv("PRIVATE_GATE_SECRET", "")
PRIVATE_ORIGIN = os.getenv("PRIVATE_ORIGIN", "https://private.learnfromdata.ai")
DEMO = os.getenv("BANK_DEMO", "") == "1" and not GATE_SECRET
REDIRECT_URL = os.getenv("BANK_REDIRECT_URL", f"{PRIVATE_ORIGIN}/bank/app/callback")
APP_URL = os.getenv("BANK_APP_URL", f"{PRIVATE_ORIGIN}/bank/" if GATE_SECRET else "/")
# The banks of the KBC group (KBC, CBC, KBC Brussels), as Enable Banking names them.
BANK_WORDS = ("kbc", "cbc")
CONSENT_DAYS = 180

_first_reads: set[str] = set()  # bank logins whose first read is running


async def _schedule() -> None:
    """Every minute: a scheduled read when one is due (sync.SCHEDULE)."""
    while True:
        try:
            if enablebanking.configured():
                await asyncio.to_thread(sync.run_if_due)
        except Exception:  # keep the loop alive; the next minute tries again
            log.exception("scheduled read failed")
        await asyncio.sleep(60)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if DEMO:
        from . import demo
        demo.seed()
        yield
        return
    task = asyncio.create_task(_schedule())
    yield
    task.cancel()


app = FastAPI(title="Bank", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


@app.middleware("http")
async def require_gate(request: Request, call_next):
    if request.url.path == "/health":
        return PlainTextResponse("ok")
    if GATE_SECRET and not hmac.compare_digest(request.headers.get("x-private-gate", ""), GATE_SECRET):
        return PlainTextResponse("Forbidden", status_code=403)
    if (GATE_SECRET and request.method not in ("GET", "HEAD", "OPTIONS")
            and request.headers.get("origin") != PRIVATE_ORIGIN):
        return PlainTextResponse("Forbidden", status_code=403)
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    else:
        response.headers.setdefault("Cache-Control", "no-store")
    return response


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


def psu_of(request: Request) -> Psu:
    forwarded = request.headers.get("x-forwarded-for", "")
    ip = forwarded.split(",")[0].strip() or (request.client.host if request.client else "")
    return Psu(ip=ip, user_agent=request.headers.get("user-agent", ""))


def _ts(value: float | None) -> str | None:
    return datetime.fromtimestamp(value, timezone.utc).isoformat() if value else None


# -- status, banks and login --------------------------------------------------------
@app.get("/api/status")
def status():
    sync.expire_links()
    now = datetime.now(timezone.utc)
    links = []
    for link in store.links():
        try:
            until = datetime.fromisoformat(link["valid_until"].replace("Z", "+00:00"))
            if until.tzinfo is None:
                until = until.replace(tzinfo=timezone.utc)
            days_left = max(0, (until - now).days)
        except ValueError:
            days_left = None
        links.append({"session": link["session_id"], "bank": link["aspsp"], "status": link["status"],
                      "valid_until": link["valid_until"], "days_left": days_left, "error": link["error"],
                      "reading": link["session_id"] in _first_reads})
    accounts = [{
        "uid": a["uid"], "iban": a["iban"], "name": a["name"], "product": a["product"], "currency": a["currency"],
        "kind": a["kind"], "balance": a["balance"], "balance_type": a["balance_type"],
        "balance_date": a["balance_date"], "hidden": bool(a["hidden"]), "bank": a["aspsp"],
        "synced": _ts(a["synced"]),
    } for a in store.accounts()]
    last = store.last_fetch(ok=True)
    failed = store.last_fetch(ok=False)
    return {
        "configured": enablebanking.configured() or DEMO,
        "demo": DEMO,
        "links": links,
        "accounts": accounts,
        "last_read": _ts(last["at"]) if last else None,
        "last_error": failed["error"] if failed and (not last or failed["at"] > last["at"]) else None,
        "next_read": sync.next_slot(datetime.now(sync.TZ)).isoformat(),
        "refresh_in": 0 if DEMO else round(sync.attended_gap_left()),
        "categories": categories.all_categories(),
        "plan_categories": categories.PLAN,
    }


@app.get("/api/banks")
def banks():
    if DEMO:
        return {"banks": [{"name": "KBC", "country": "BE", "logo": None}]}
    try:
        found = EnableBanking().aspsps("BE")
    except BankError as exc:
        raise HTTPException(502, str(exc)) from exc
    kbc = [{"name": a["name"], "country": a.get("country", "BE"), "logo": a.get("logo"),
            "max_days": (a.get("maximum_consent_validity") or 0) // 86400 or None}
           for a in found if any(w in a.get("name", "").lower() for w in BANK_WORDS)]
    return {"banks": sorted(kbc, key=lambda b: (b["name"] != "KBC", b["name"]))}


@app.post("/api/link")
async def link(request: Request):
    body = await request.json()
    bank = str(body.get("bank") or "KBC")
    if DEMO:
        raise HTTPException(400, "The demo has no bank to log in to.")
    eb = EnableBanking()
    try:
        days = CONSENT_DAYS
        for a in eb.aspsps("BE"):
            if a.get("name") == bank and a.get("maximum_consent_validity"):
                days = min(days, int(a["maximum_consent_validity"]) // 86400)
        state = secrets.token_urlsafe(24)
        store.save_state(state, bank, "BE")
        until = datetime.now(timezone.utc) + timedelta(days=max(1, days))
        res = eb.start_auth(bank, "BE", until, REDIRECT_URL, state)
    except BankError as exc:
        raise HTTPException(502, str(exc)) from exc
    return {"url": res["url"]}


def _first_read(session_id: str, psu: Psu) -> None:
    try:
        sync.sync_all(psu=psu)
    except Exception:
        log.exception("first read failed")
    finally:
        _first_reads.discard(session_id)


@app.get("/callback")
def callback(request: Request, code: str = "", state: str = "", error: str = "", error_description: str = ""):
    """Back from the bank login: the code becomes a session, and the first read starts."""
    pending = store.take_state(state) if state else None
    if error or not code or not pending:
        why = error_description or error or ("This login link is old or was used already." if code else "No code")
        return RedirectResponse(f"{APP_URL}#error={why[:200]}", status_code=303)
    try:
        session = EnableBanking().create_session(code)
    except BankError as exc:
        return RedirectResponse(f"{APP_URL}#error={str(exc)[:200]}", status_code=303)
    accounts = []
    for a in session.get("accounts") or []:
        acc = a.get("account_id") or {}
        accounts.append({"uid": a.get("uid"), "iban": (acc.get("iban") or "").replace(" ", ""),
                         "name": a.get("name") or a.get("details") or "", "product": a.get("product") or "",
                         "currency": a.get("currency") or "EUR", "kind": a.get("cash_account_type") or ""})
    accounts = [a for a in accounts if a["uid"]]
    access = session.get("access") or {}
    store.save_link(session["session_id"], pending["aspsp"], pending["country"],
                    access.get("valid_until") or (datetime.now(timezone.utc) + timedelta(days=CONSENT_DAYS)).isoformat(),
                    accounts)
    _first_reads.add(session["session_id"])
    threading.Thread(target=_first_read, args=(session["session_id"], psu_of(request)), daemon=True).start()
    return RedirectResponse(f"{APP_URL}#linked", status_code=303)


@app.delete("/api/links/{session_id}")
def unlink(session_id: str):
    """Forget a bank login: it ends at Enable Banking too, and what was read with it is deleted."""
    if not any(link["session_id"] == session_id for link in store.links()):
        raise HTTPException(404, "No such bank login")
    if not DEMO:
        try:
            EnableBanking().end_session(session_id)
        except BankError as exc:
            log.warning("ending session at Enable Banking: %s", exc)
    store.delete_link(session_id)
    return {"ok": True}


@app.post("/api/refresh")
def refresh(request: Request):
    """Read the accounts now (you are at the page, so it doesn't count against the bank's limit),
    unless that was done in the last minutes."""
    if DEMO:
        return {"read": False, "reason": "demo"}
    wait = sync.attended_gap_left()
    if wait > 0:
        return {"read": False, "wait": round(wait)}
    if not enablebanking.configured():
        raise HTTPException(400, "Enable Banking is not set up")
    res = sync.sync_all(psu=psu_of(request))
    return {"read": True, **res}


# -- the numbers --------------------------------------------------------------------
def _period(start: str | None, end: str | None) -> tuple[date, date]:
    today = date.today()
    try:
        d_to = date.fromisoformat(end) if end else today
        d_from = date.fromisoformat(start) if start else date(d_to.year, d_to.month, 1) - timedelta(days=330)
    except ValueError as exc:
        raise HTTPException(400, "Dates as YYYY-MM-DD") from exc
    if d_from > d_to:
        raise HTTPException(400, "The start is after the end")
    return d_from.replace(day=1) if not start else d_from, d_to


def _scope(account: str | None) -> tuple[list[dict], set[str]]:
    every = store.accounts()
    if account and account != "all":
        chosen = [a for a in every if a["uid"] == account]
        if not chosen:
            raise HTTPException(404, "No such account")
    else:  # your own money: never a company's account
        chosen = [a for a in every if not a["hidden"] and not store.is_business(a)]
    return chosen, categories.own_markers(every, chosen)


@app.get("/api/overview")
def overview(start: str | None = None, end: str | None = None, account: str | None = None,
             mode: str | None = None):
    """mode "daily": day to day, without the big one-offs (categories.BIG_EVENTS); "plan": your plan."""
    d_from, d_to = _period(start, end)
    chosen, own = _scope(account)
    uids = [a["uid"] for a in chosen]
    txs = reports.label(store.transactions(d_from.isoformat(), d_to.isoformat(), uids), own, store.rules())
    if mode == "plan":
        summary = reports.summarize(reports.planned(store.plans(), d_from, d_to), d_from, d_to)
    else:
        grouped = [{**t, "category": categories.group(t["amount"], t["category"])} for t in txs]
        summary = reports.summarize(grouped, d_from, d_to, categories.BIG_EVENTS if mode == "daily" else ())
    # The balance chart walks back from today through every transaction after the period too.
    later = store.transactions(d_from.isoformat(), None, uids)
    history = reports.balance_history(chosen, later, d_from, min(d_to, date.today()))
    first = store.rows("SELECT MIN(day) AS d FROM transactions")[0]["d"]
    return {"start": d_from.isoformat(), "end": d_to.isoformat(), "first_day": first,
            "balance": round(sum(a["balance"] or 0 for a in chosen if (a["currency"] or "EUR") == "EUR"), 2),
            "balances": history, **summary}


@app.get("/api/transactions")
def transactions(start: str | None = None, end: str | None = None, account: str | None = None):
    d_from, d_to = _period(start, end)
    chosen, own = _scope(account)
    txs = reports.label(store.transactions(d_from.isoformat(), d_to.isoformat(), [a["uid"] for a in chosen]),
                        own, store.rules())
    return {"transactions": [{
        "id": t["id"], "uid": t["uid"], "day": t["day"], "amount": t["amount"], "currency": t["currency"],
        "pending": t["status"] != "BOOK", "name": reports.display_name(t), "iban": t["counterparty_iban"],
        "text": t["text"], "kind": t["kind"], "category": t["category"], "who": t["who"],
        "group": categories.group(t["amount"], t["category"]),
    } for t in txs]}


@app.put("/api/rules")
async def set_rule(request: Request):
    """Put every transaction with this counterparty in this category (no category: back to the rules)."""
    body = await request.json()
    who = str(body.get("who") or "").strip()
    category = (str(body.get("category") or "").strip() or None)
    if not who:
        raise HTTPException(400, "Which counterparty?")
    if category and len(category) > 60:
        raise HTTPException(400, "A shorter name, please")
    store.set_rule(who, category)
    return {"ok": True}


def _year(value) -> int:
    try:
        year = int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "Which year?") from exc
    if not 2000 <= year <= 2100:
        raise HTTPException(400, "Which year?")
    return year


@app.get("/api/plan")
def get_plan(year: int):
    return {"year": _year(year), "rows": store.plans(year), "years": store.plan_years()}


@app.put("/api/plan")
async def put_plan(request: Request):
    """One amount of your plan: a whole year (month 0) or one month. No amount: forget it."""
    body = await request.json()
    year = _year(body.get("year"))
    kind = body.get("kind")
    category = str(body.get("category") or "").strip()
    month = body.get("month")
    if kind not in ("in", "out") or category not in categories.PLAN[kind]:
        raise HTTPException(400, "Which category?")
    if not isinstance(month, int) or not 0 <= month <= 12:
        raise HTTPException(400, "Which month?")
    amount = body.get("amount")
    if amount is not None:
        try:
            amount = round(float(amount), 2)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, "An amount, please") from exc
        if not 0 <= amount < 1e9:
            raise HTTPException(400, "An amount, please")
    store.set_plan(year, kind, category, month, amount)
    return {"ok": True}


@app.post("/api/plan/fill")
async def fill_plan(request: Request):
    """Start a year's plan from what happened in the last twelve whole months: every planned category
    with nothing planned yet gets what it came to (Life: all other spending), rounded to tens."""
    year = _year((await request.json()).get("year"))
    end = date.today().replace(day=1) - timedelta(days=1)
    start = date(end.year - 1, end.month, 1) + timedelta(days=32)
    start = start.replace(day=1)
    chosen, own = _scope(None)
    txs = reports.label(store.transactions(start.isoformat(), end.isoformat(), [a["uid"] for a in chosen]),
                        own, store.rules())
    summary = reports.summarize(txs, start, end)
    have = {(p["kind"], p["category"]) for p in store.plans(year)}
    filled = 0
    for (kind, name), amount in reports.plan_from(summary).items():
        if (kind, name) not in have:
            store.set_plan(year, kind, name, 0, amount)
            filled += 1
    return {"filled": filled, "start": start.isoformat(), "end": end.isoformat()}


@app.put("/api/accounts/{uid}")
async def set_account(uid: str, request: Request):
    body = await request.json()
    if not any(a["uid"] == uid for a in store.accounts()):
        raise HTTPException(404, "No such account")
    store.set_hidden(uid, bool(body.get("hidden")))
    return {"ok": True}


@app.exception_handler(BankError)
async def bank_error(_: Request, exc: BankError):
    return JSONResponse({"detail": str(exc)}, status_code=502)
