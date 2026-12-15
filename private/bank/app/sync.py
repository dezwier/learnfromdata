"""Reading the accounts from the bank: balances and transactions, into the store.

Two kinds of read:
- **attended**: you are at the page (opening it, Refresh). The PSU headers go along, so the bank
  does not count it against its few unattended reads a day.
- **scheduled**: four times a day (`SCHEDULE`, Belgian time), without you; the bank allows about
  four of those per account per day, so never more than `MAX_UNATTENDED` a day.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from . import store
from .enablebanking import BankError, EnableBanking, Psu

log = logging.getLogger("bank.sync")
TZ = ZoneInfo("Europe/Brussels")
SCHEDULE = ("06:30", "11:30", "16:30", "21:30")
MAX_UNATTENDED = 4
# A read you ask for again within this time shows what is stored instead.
ATTENDED_GAP = 10 * 60
# Days read again before the last booked day: late bookings and corrections.
OVERLAP_DAYS = 5
# The first read asks for this far back (the bank gives what it has, often all of it right after login).
FIRST_DAYS = 5 * 365

# Balance types, the most useful first: booked at the end of the day, then the others.
BALANCE_ORDER = ("CLBD", "ITBD", "XPCD", "ITAV", "CLAV", "OPBD", "PRCD", "OTHR", "FWAV", "INFO")


def pick_balance(balances: list[dict]) -> tuple[float, str, str] | None:
    """(amount, type, day) of the balance that says best what is on the account now."""
    best = None
    for b in balances:
        amt = (b.get("balance_amount") or {}).get("amount")
        if amt is None:
            continue
        kind = b.get("balance_type") or "OTHR"
        rank = BALANCE_ORDER.index(kind) if kind in BALANCE_ORDER else len(BALANCE_ORDER)
        day = (b.get("reference_date") or (b.get("last_change_date_time") or "")[:10]
               or date.today().isoformat())
        if best is None or rank < best[0]:
            best = (rank, float(amt), kind, day)
    return (best[1], best[2], best[3]) if best else None


def _text(t: dict) -> str:
    parts = t.get("remittance_information") or []
    if isinstance(parts, str):
        parts = [parts]
    return " ".join(p.strip() for p in parts if p and p.strip())


def normalize(uid: str, raw: list[dict]) -> list[dict]:
    """The bank's transactions in this app's shape: a signed amount (+ in, - out), the other side
    (the creditor when money goes out, the debtor when it comes in), and an id that stays the same
    from one read to the next."""
    out: list[dict] = []
    seen: dict[str, int] = {}
    for t in raw:
        money = t.get("transaction_amount") or {}
        try:
            amount = float(money.get("amount"))
        except (TypeError, ValueError):
            continue
        if t.get("credit_debit_indicator") == "DBIT" and amount > 0:
            amount = -amount
        status = "BOOK" if (t.get("status") or "BOOK") == "BOOK" else "PDNG"
        day = (t.get("booking_date") or t.get("value_date") or t.get("transaction_date") or "")[:10]
        if not day:
            continue
        other = (t.get("creditor") if amount < 0 else t.get("debtor")) or {}
        other_acc = (t.get("creditor_account") if amount < 0 else t.get("debtor_account")) or {}
        name = (other.get("name") or "").strip()
        iban = (other_acc.get("iban") or "").replace(" ", "").upper()
        text = _text(t)
        kind = ((t.get("bank_transaction_code") or {}).get("description") or "").strip()
        bank_id = t.get("transaction_id") or t.get("entry_reference")
        if bank_id and status == "BOOK":
            tid = f"{uid}:{bank_id}"
        else:
            # No id from the bank: what it says, plus how many times it was said before in this read
            # (two coffees of € 3.20 on one day are two transactions).
            base = hashlib.sha1(json.dumps([status, day, round(amount, 2), name, iban, text],
                                           ensure_ascii=False).encode()).hexdigest()[:20]
            n = seen.get(base, 0)
            seen[base] = n + 1
            tid = f"{uid}:{'p' if status != 'BOOK' else 'h'}{base}{'-' + str(n) if n else ''}"
        out.append({"id": tid, "day": day, "amount": round(amount, 2), "currency": money.get("currency") or "EUR",
                    "status": status, "counterparty": name, "counterparty_iban": iban, "text": text,
                    "kind": kind, "raw": t})
    return out


def sync_account(eb: EnableBanking, account: dict, psu: Psu | None) -> dict:
    uid = account["uid"]
    first = not account.get("first_sync_done")
    res = {"uid": uid, "new": 0}
    try:
        found = pick_balance(eb.balances(uid, psu=psu))
        if found:
            store.save_balance(uid, *found)
        if first:
            since = (date.today() - timedelta(days=FIRST_DAYS)).isoformat()
        else:
            last = store.last_booked_day(uid)
            since = ((date.fromisoformat(last) if last else date.today() - timedelta(days=90))
                     - timedelta(days=OVERLAP_DAYS)).isoformat()
        raw = eb.transactions(uid, date_from=since, psu=psu, longest=first)
        res["new"] = store.save_transactions(uid, normalize(uid, raw), first=first)
        store.log_fetch(uid, attended=psu is not None, ok=True)
    except BankError as exc:
        store.log_fetch(uid, attended=psu is not None, ok=False, error=str(exc)[:300])
        if exc.expired:
            store.mark_link(account["session_id"], "expired", str(exc)[:300])
        res["error"] = str(exc)
    except Exception as exc:  # network trouble: log it, so the schedule doesn't retry every minute
        log.exception("read of %s failed", uid)
        store.log_fetch(uid, attended=psu is not None, ok=False, error=f"{type(exc).__name__}: {exc}"[:300])
        res["error"] = "The bank could not be reached."
    return res


_reading = threading.Lock()


def sync_all(psu: Psu | None = None, eb: EnableBanking | None = None) -> dict:
    """Read every account of every active bank login. One read at a time: a read asked for while
    another runs (the first read after logging in, the page opening, the schedule) waits for it
    and doesn't go to the bank again."""
    if not _reading.acquire(blocking=False):
        with _reading:
            return {"accounts": 0, "new": 0, "errors": [], "joined": True}
    try:
        return _sync_all(psu, eb)
    finally:
        _reading.release()


def _sync_all(psu: Psu | None, eb: EnableBanking | None) -> dict:
    accounts = [a for a in store.accounts() if a["link_status"] == "active"]
    if not accounts:
        return {"accounts": 0, "new": 0, "errors": []}
    eb = eb or EnableBanking()
    results = [sync_account(eb, a, psu) for a in accounts]
    return {"accounts": len(results), "new": sum(r["new"] for r in results),
            "errors": [r["error"] for r in results if r.get("error")]}


def expire_links(now: datetime | None = None) -> None:
    """A login past its valid_until is expired, without asking the bank."""
    now = now or datetime.now(TZ)
    for link in store.links():
        try:
            until = datetime.fromisoformat(link["valid_until"].replace("Z", "+00:00"))
        except ValueError:
            continue
        if until.tzinfo is None:
            until = until.replace(tzinfo=TZ)
        if link["status"] == "active" and until <= now:
            store.mark_link(link["session_id"], "expired", "The consent ended: log in at the bank again.")


# -- the schedule -----------------------------------------------------------------
def slots(day: date) -> list[datetime]:
    return [datetime.combine(day, datetime.strptime(s, "%H:%M").time(), TZ) for s in SCHEDULE]


def next_slot(now: datetime) -> datetime:
    for d in (now.date(), now.date() + timedelta(days=1)):
        for s in slots(d):
            if s > now:
                return s
    raise AssertionError("unreachable")


def due(now: datetime) -> bool:
    """A scheduled read is due when a slot of today has passed since the last scheduled read, and
    today's unattended reads are still under the bank's limit."""
    today = [s for s in slots(now.date()) if s <= now]
    if not today or not any(a["link_status"] == "active" for a in store.accounts()):
        return False
    start_of_day = datetime.combine(now.date(), datetime.min.time(), TZ).timestamp()
    done = store.fetches_since(start_of_day, attended=False)
    per_account: dict = {}
    for f in done:
        per_account[f["uid"]] = per_account.get(f["uid"], 0) + 1
    if max(per_account.values(), default=0) >= MAX_UNATTENDED:
        return False
    last = max((f["at"] for f in done), default=0)
    return last < today[-1].timestamp()


def run_if_due(now: datetime | None = None) -> dict | None:
    now = now or datetime.now(TZ)
    expire_links(now)
    if not due(now):
        return None
    log.info("scheduled read")
    return sync_all(psu=None)


def attended_gap_left() -> float:
    """Seconds until a read you ask for goes to the bank again (0: now)."""
    last = store.last_fetch(ok=True)
    if not last:
        return 0.0
    return max(0.0, last["at"] + ATTENDED_GAP - time.time())
