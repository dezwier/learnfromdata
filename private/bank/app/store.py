"""Where the bank data is kept: one SQLite file (`BANK_DB`, a Railway volume online).

- `links`: each bank login (an Enable Banking session) and until when it is valid.
- `accounts`: the accounts it gave, with the last balance read.
- `balances`: one balance per account per day it was read (the balance chart's recent part).
- `transactions`: booked and pending transactions; booked ones are kept for good, pending ones are
  replaced on every read.
- `rules`: categories you chose for a counterparty.
- `fetches`: every read from the bank, to stay within the bank's few unattended reads a day.
- `states`: the one-time `state` of a bank login that is under way.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from . import categories

SCHEMA = """
CREATE TABLE IF NOT EXISTS links (
    session_id TEXT PRIMARY KEY,
    aspsp TEXT NOT NULL,
    country TEXT NOT NULL,
    valid_until TEXT NOT NULL,
    created REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',   -- active | expired
    error TEXT
);
CREATE TABLE IF NOT EXISTS accounts (
    uid TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    iban TEXT,
    name TEXT,
    product TEXT,
    currency TEXT,
    kind TEXT,                                -- cash_account_type: CACC (current), SVGS (savings), ...
    balance REAL,
    balance_type TEXT,
    balance_date TEXT,
    synced REAL,
    hidden INTEGER NOT NULL DEFAULT 0,
    first_sync_done INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS balances (
    uid TEXT NOT NULL,
    day TEXT NOT NULL,
    amount REAL NOT NULL,
    PRIMARY KEY (uid, day)
);
CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,                      -- uid + the bank's id, or a hash of what it says
    uid TEXT NOT NULL,
    day TEXT NOT NULL,                        -- booking date (value date for pending ones)
    amount REAL NOT NULL,                     -- + in, - out
    currency TEXT,
    status TEXT NOT NULL,                     -- BOOK | PDNG
    counterparty TEXT,
    counterparty_iban TEXT,
    text TEXT,                                -- the message (remittance information)
    kind TEXT,                                -- the bank's description of the transaction type
    raw TEXT
);
CREATE INDEX IF NOT EXISTS tx_day ON transactions (day);
CREATE INDEX IF NOT EXISTS tx_uid ON transactions (uid, status);
CREATE TABLE IF NOT EXISTS rules (
    counterparty TEXT PRIMARY KEY,           -- categories.counterparty_key
    category TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS plans (
    year INTEGER NOT NULL,
    kind TEXT NOT NULL,                      -- in | out
    category TEXT NOT NULL,
    month INTEGER NOT NULL,                  -- 0: the whole year (a twelfth a month); 1-12: that month instead
    amount REAL NOT NULL,
    PRIMARY KEY (year, kind, category, month)
);
CREATE TABLE IF NOT EXISTS fetches (
    at REAL NOT NULL,
    uid TEXT,
    attended INTEGER NOT NULL,               -- 1: you asked (page opened, Refresh); 0: the schedule
    ok INTEGER NOT NULL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS states (
    state TEXT PRIMARY KEY,
    aspsp TEXT NOT NULL,
    country TEXT NOT NULL,
    created REAL NOT NULL
);
"""


def db_path() -> Path:
    return Path(os.getenv("BANK_DB", str(Path(__file__).resolve().parent.parent / "data" / "bank.db")))


@contextmanager
def connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def rows(sql: str, args: tuple = ()) -> list[dict]:
    with connect() as con:
        return [dict(r) for r in con.execute(sql, args)]


# -- links and login states -----------------------------------------------------
def save_state(state: str, aspsp: str, country: str) -> None:
    with connect() as con:
        con.execute("DELETE FROM states WHERE created < ?", (time.time() - 3600,))
        con.execute("INSERT INTO states VALUES (?, ?, ?, ?)", (state, aspsp, country, time.time()))


def take_state(state: str) -> dict | None:
    """The login this `state` belongs to, once only, and only within the hour."""
    with connect() as con:
        row = con.execute("SELECT * FROM states WHERE state = ? AND created > ?",
                          (state, time.time() - 3600)).fetchone()
        con.execute("DELETE FROM states WHERE state = ?", (state,))
        return dict(row) if row else None


is_business = categories.is_business


def save_link(session_id: str, aspsp: str, country: str, valid_until: str, accounts: list[dict]) -> None:
    """A new bank login: it replaces an earlier one at the same bank, keeping the history of the
    accounts it gives again (same account number) under their new id."""
    with connect() as con:
        old = [r["session_id"] for r in con.execute("SELECT session_id FROM links WHERE aspsp = ? AND country = ?",
                                                    (aspsp, country))]
        con.execute("INSERT OR REPLACE INTO links (session_id, aspsp, country, valid_until, created, status) "
                    "VALUES (?, ?, ?, ?, ?, 'active')", (session_id, aspsp, country, valid_until, time.time()))
        for a in accounts:
            prev = con.execute("SELECT uid, hidden FROM accounts WHERE iban = ? AND iban != '' AND uid != ?",
                               (a["iban"], a["uid"])).fetchone() if a.get("iban") else None
            con.execute(
                "INSERT INTO accounts (uid, session_id, iban, name, product, currency, kind, hidden) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(uid) DO UPDATE SET session_id = excluded.session_id, "
                "iban = excluded.iban, name = excluded.name, product = excluded.product, "
                "currency = excluded.currency, kind = excluded.kind",
                (a["uid"], session_id, a.get("iban") or "", a.get("name") or "", a.get("product") or "",
                 a.get("currency") or "EUR", a.get("kind") or "",
                 prev["hidden"] if prev else int(is_business(a))))
            if prev:  # the same account under a new id: its history moves along
                for table in ("balances", "transactions"):
                    con.execute(f"UPDATE OR IGNORE {table} SET uid = ? WHERE uid = ?", (a["uid"], prev["uid"]))
                    con.execute(f"DELETE FROM {table} WHERE uid = ?", (prev["uid"],))
                con.execute("UPDATE transactions SET id = ? || substr(id, length(?) + 1) WHERE id LIKE ? || ':%'",
                            (a["uid"], prev["uid"], prev["uid"]))
                con.execute("DELETE FROM accounts WHERE uid = ?", (prev["uid"],))
        for s in old:
            if s != session_id:
                con.execute("DELETE FROM accounts WHERE session_id = ?", (s,))
                con.execute("DELETE FROM links WHERE session_id = ?", (s,))


def links() -> list[dict]:
    return rows("SELECT * FROM links ORDER BY created")


def mark_link(session_id: str, status: str, error: str | None = None) -> None:
    with connect() as con:
        con.execute("UPDATE links SET status = ?, error = ? WHERE session_id = ?", (status, error, session_id))


def delete_link(session_id: str) -> None:
    """Forget a bank login and everything read with it."""
    with connect() as con:
        uids = [r["uid"] for r in con.execute("SELECT uid FROM accounts WHERE session_id = ?", (session_id,))]
        for uid in uids:
            for table in ("balances", "transactions", "accounts"):
                con.execute(f"DELETE FROM {table} WHERE uid = ?", (uid,))
        con.execute("DELETE FROM links WHERE session_id = ?", (session_id,))


# -- accounts, balances, transactions ------------------------------------------
def accounts(include_hidden: bool = True) -> list[dict]:
    sql = "SELECT a.*, l.aspsp, l.status AS link_status FROM accounts a JOIN links l USING (session_id)"
    return rows(sql + ("" if include_hidden else " WHERE a.hidden = 0") + " ORDER BY a.kind, a.iban")


def set_hidden(uid: str, hidden: bool) -> None:
    with connect() as con:
        con.execute("UPDATE accounts SET hidden = ? WHERE uid = ?", (1 if hidden else 0, uid))


def save_balance(uid: str, amount: float, balance_type: str, day: str) -> None:
    with connect() as con:
        con.execute("UPDATE accounts SET balance = ?, balance_type = ?, balance_date = ?, synced = ? WHERE uid = ?",
                    (amount, balance_type, day, time.time(), uid))
        con.execute("INSERT OR REPLACE INTO balances VALUES (?, ?, ?)", (uid, day, amount))


def save_transactions(uid: str, txs: list[dict], first: bool = False) -> int:
    """Booked ones are added (or updated); the pending ones replace every pending one of the account.
    Answers how many booked ones are new."""
    with connect() as con:
        before = con.execute("SELECT COUNT(*) FROM transactions WHERE uid = ? AND status = 'BOOK'", (uid,)).fetchone()[0]
        con.execute("DELETE FROM transactions WHERE uid = ? AND status != 'BOOK'", (uid,))
        for t in txs:
            con.execute(
                "INSERT OR REPLACE INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (t["id"], uid, t["day"], t["amount"], t.get("currency") or "EUR", t["status"],
                 t.get("counterparty") or "", t.get("counterparty_iban") or "", t.get("text") or "",
                 t.get("kind") or "", json.dumps(t.get("raw") or {}, separators=(",", ":"))))
        if first:
            con.execute("UPDATE accounts SET first_sync_done = 1 WHERE uid = ?", (uid,))
        after = con.execute("SELECT COUNT(*) FROM transactions WHERE uid = ? AND status = 'BOOK'", (uid,)).fetchone()[0]
        return after - before


def last_booked_day(uid: str) -> str | None:
    with connect() as con:
        row = con.execute("SELECT MAX(day) FROM transactions WHERE uid = ? AND status = 'BOOK'", (uid,)).fetchone()
        return row[0] if row else None


def transactions(date_from: str | None = None, date_to: str | None = None, uids: list[str] | None = None) -> list[dict]:
    sql = "SELECT id, uid, day, amount, currency, status, counterparty, counterparty_iban, text, kind FROM transactions WHERE 1=1"
    args: list = []
    if date_from:
        sql += " AND day >= ?"
        args.append(date_from)
    if date_to:
        sql += " AND day <= ?"
        args.append(date_to)
    if uids is not None:
        sql += f" AND uid IN ({','.join('?' * len(uids))})"
        args += uids
    return rows(sql + " ORDER BY day DESC, id", tuple(args))


def balance_points(uids: list[str]) -> list[dict]:
    if not uids:
        return []
    return rows(f"SELECT uid, day, amount FROM balances WHERE uid IN ({','.join('?' * len(uids))}) ORDER BY day",
                tuple(uids))


# -- rules ------------------------------------------------------------------------
def rules() -> dict[str, str]:
    return {r["counterparty"]: r["category"] for r in rows("SELECT * FROM rules")}


def plans(year: int | None = None) -> list[dict]:
    """Your plan: per year, kind and category the yearly amount (month 0) and the months set apart."""
    found = (rows("SELECT * FROM plans ORDER BY year, kind, category, month") if year is None else
             rows("SELECT * FROM plans WHERE year = ? ORDER BY kind, category, month", (year,)))
    return [p for p in found if p["category"] in categories.PLAN.get(p["kind"], [])]


def plan_years() -> list[int]:
    return [r["year"] for r in rows("SELECT DISTINCT year FROM plans ORDER BY year")]


def set_plan(year: int, kind: str, category: str, month: int, amount: float | None) -> None:
    """No amount: forget it (a month then goes back to a twelfth of the year)."""
    with connect() as con:
        if amount is None:
            con.execute("DELETE FROM plans WHERE year = ? AND kind = ? AND category = ? AND month = ?",
                        (year, kind, category, month))
        else:
            con.execute("INSERT OR REPLACE INTO plans VALUES (?, ?, ?, ?, ?)", (year, kind, category, month, amount))


def set_rule(counterparty: str, category: str | None) -> None:
    with connect() as con:
        if category:
            con.execute("INSERT OR REPLACE INTO rules VALUES (?, ?, ?)", (counterparty, category, time.time()))
        else:
            con.execute("DELETE FROM rules WHERE counterparty = ?", (counterparty,))


# -- reads from the bank ---------------------------------------------------------
def log_fetch(uid: str | None, attended: bool, ok: bool, error: str | None = None) -> None:
    with connect() as con:
        con.execute("DELETE FROM fetches WHERE at < ?", (time.time() - 90 * 86400,))
        con.execute("INSERT INTO fetches VALUES (?, ?, ?, ?, ?)", (time.time(), uid, int(attended), int(ok), error))


def fetches_since(since: float, attended: bool | None = None) -> list[dict]:
    sql = "SELECT * FROM fetches WHERE at >= ?"
    args: list = [since]
    if attended is not None:
        sql += " AND attended = ?"
        args.append(int(attended))
    return rows(sql + " ORDER BY at", tuple(args))


def last_fetch(ok: bool | None = None) -> dict | None:
    sql = "SELECT * FROM fetches" + ("" if ok is None else f" WHERE ok = {int(ok)}") + " ORDER BY at DESC LIMIT 1"
    found = rows(sql)
    return found[0] if found else None
