"""Each signed-in user's connection to their books: platform, encrypted secret, access level.

Stored in a small SQLite file (`ACCOUNTING_DB`, on a Railway volume online). The secret (a Yuki
access key, or Exact Online's OAuth tokens) is encrypted with `ACCOUNTING_SECRET` (a Fernet
key); without that secret, nothing can be saved.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

_lock = threading.Lock()


class ConnectionError_(RuntimeError):
    """Raised when connections cannot be stored (no secret configured)."""


@dataclass
class Connection:
    email: str
    platform: str  # "yuki" | "exact"
    secret: dict  # yuki: {"key"}; exact: {"access_token", "refresh_token", "expires"}
    region: str  # be | nl
    write: bool
    company: str
    ai: bool = False  # AI help switched on (app/ai.py); off until the user turns it on


def _db_path() -> Path:
    return Path(os.getenv("ACCOUNTING_DB", str(Path(__file__).resolve().parent.parent / "data" / "accounting.db")))


def _fernet() -> Fernet:
    secret = os.getenv("ACCOUNTING_SECRET", "").strip()
    if not secret:
        raise ConnectionError_("ACCOUNTING_SECRET is not set on the server, so keys cannot be stored safely")
    return Fernet(secret.encode())


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE IF NOT EXISTS connections ("
        " email TEXT PRIMARY KEY, key_enc BLOB NOT NULL, region TEXT NOT NULL,"
        " write INTEGER NOT NULL, company TEXT NOT NULL DEFAULT '', updated TEXT NOT NULL)"
    )
    columns = {row[1] for row in db.execute("PRAGMA table_info(connections)")}
    if "platform" not in columns:  # rows from before Exact Online are Yuki keys
        db.execute("ALTER TABLE connections ADD COLUMN platform TEXT NOT NULL DEFAULT 'yuki'")
    if "ai" not in columns:
        db.execute("ALTER TABLE connections ADD COLUMN ai INTEGER NOT NULL DEFAULT 0")
    # Dutch charts of accounts: the role of each account (app/chartmap.py), once the user confirmed it.
    db.execute(
        "CREATE TABLE IF NOT EXISTS chart_mappings ("
        " email TEXT NOT NULL, company TEXT NOT NULL, code TEXT NOT NULL, role TEXT NOT NULL,"
        " PRIMARY KEY (email, company, code))"
    )
    # What the director did with each item on the Checks page (app/checks.py's item keys): mailed
    # to the accountant (`sent`, a date), or answered ("paid", with an optional note).
    db.execute(
        "CREATE TABLE IF NOT EXISTS check_state ("
        " email TEXT NOT NULL, company TEXT NOT NULL, key TEXT NOT NULL, answer TEXT, note TEXT,"
        " sent TEXT, updated TEXT NOT NULL,"
        " PRIMARY KEY (email, company, key))"
    )
    # The last AI review of the bookings per year, so it stays on the page until run again.
    db.execute(
        "CREATE TABLE IF NOT EXISTS check_reviews ("
        " email TEXT NOT NULL, company TEXT NOT NULL, year INTEGER NOT NULL, result TEXT NOT NULL,"
        " updated TEXT NOT NULL, PRIMARY KEY (email, company, year))"
    )
    # Invoices the director uploaded for a payment (a bank line, or a booking without an invoice):
    # shown as "matched by you" until the accountant books it. `line` is the payment's id in the
    # app (a bank line's id, or a check item's key); `doc` is the platform's id for the document.
    db.execute(
        "CREATE TABLE IF NOT EXISTS payment_matches ("
        " email TEXT NOT NULL, company TEXT NOT NULL, line TEXT NOT NULL, file_name TEXT NOT NULL,"
        " doc TEXT NOT NULL, amount REAL NOT NULL, created TEXT NOT NULL,"
        " PRIMARY KEY (email, company, line))"
    )
    # how: "upload" (uploaded for it here), "document" (a document in the books not booked yet) or
    # "invoice" (a booked invoice still open: only the link is missing); for an invoice paid without
    # the company's bank: "private", "cash" or "card"; for a bank line that wasn't for the company:
    # "nobusiness" (no document).
    columns = {row[1] for row in db.execute("PRAGMA table_info(payment_matches)")}
    if "how" not in columns:
        db.execute("ALTER TABLE payment_matches ADD COLUMN how TEXT NOT NULL DEFAULT 'upload'")
    # The payment itself (day, amount, bank text), to show the link where the payment isn't listed.
    for column, kind in (("pay_date", "TEXT"), ("pay_amount", "REAL"), ("pay_text", "TEXT")):
        if column not in columns:
            db.execute(f"ALTER TABLE payment_matches ADD COLUMN {column} {kind}")
    # The VAT on a document the books don't have booked yet, as the director typed it or the AI read
    # it: what the invoice costs the company (its total less the VAT) counts in the director's numbers.
    db.execute(
        "CREATE TABLE IF NOT EXISTS document_vat ("
        " email TEXT NOT NULL, company TEXT NOT NULL, doc TEXT NOT NULL, vat REAL NOT NULL,"
        " source TEXT NOT NULL, updated TEXT NOT NULL, PRIMARY KEY (email, company, doc))"
    )
    return db


def _seal(secret: dict) -> bytes:
    return _fernet().encrypt(json.dumps(secret).encode())


def _open(token: bytes) -> dict:
    raw = _fernet().decrypt(token).decode()
    # Before Exact Online, the plain Yuki key was stored.
    return json.loads(raw) if raw.startswith("{") else {"key": raw}


def get(email: str) -> Connection | None:
    if not email:
        return None
    with _lock, _connect() as db:
        row = db.execute(
            "SELECT key_enc, region, write, company, platform, ai FROM connections WHERE email = ?", (email.lower(),)
        ).fetchone()
    if not row:
        return None
    try:
        secret = _open(row[0])
    except (InvalidToken, ConnectionError_, ValueError):
        return None
    return Connection(email.lower(), row[4], secret, row[1], bool(row[2]), row[3], bool(row[5]))


def save(email: str, platform: str, secret: dict, region: str, write: bool, company: str) -> None:
    token = _seal(secret)
    with _lock, _connect() as db:
        db.execute(
            "INSERT INTO connections (email, key_enc, region, write, company, updated, platform) VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(email) DO UPDATE SET key_enc = excluded.key_enc, region = excluded.region,"
            " write = excluded.write, company = excluded.company, updated = excluded.updated, platform = excluded.platform",
            (email.lower(), token, region, int(write), company, datetime.now(timezone.utc).isoformat(), platform),
        )


def update_secret(email: str, secret: dict) -> None:
    """Exact Online hands out a new refresh token on every refresh: keep the latest."""
    token = _seal(secret)
    with _lock, _connect() as db:
        db.execute(
            "UPDATE connections SET key_enc = ?, updated = ? WHERE email = ?",
            (token, datetime.now(timezone.utc).isoformat(), email.lower()),
        )


def set_ai(email: str, on: bool) -> None:
    with _lock, _connect() as db:
        db.execute("UPDATE connections SET ai = ? WHERE email = ?", (int(on), email.lower()))


def chart_mappings(email: str) -> dict[str, dict[str, str]]:
    """company -> account code -> role, for every company the user mapped."""
    with _lock, _connect() as db:
        rows = db.execute("SELECT company, code, role FROM chart_mappings WHERE email = ?", (email.lower(),)).fetchall()
    out: dict[str, dict[str, str]] = {}
    for company, code, role in rows:
        out.setdefault(company, {})[code] = role
    return out


def save_chart_mapping(email: str, company: str, mapping: dict[str, str]) -> None:
    with _lock, _connect() as db:
        db.execute("DELETE FROM chart_mappings WHERE email = ? AND company = ?", (email.lower(), company))
        db.executemany(
            "INSERT INTO chart_mappings (email, company, code, role) VALUES (?, ?, ?, ?)",
            [(email.lower(), company, code, role) for code, role in mapping.items()],
        )


def check_state(email: str, company: str) -> dict[str, dict]:
    """item key -> {answer, note, sent}, for one company."""
    with _lock, _connect() as db:
        rows = db.execute("SELECT key, answer, note, sent FROM check_state WHERE email = ? AND company = ?",
                          (email.lower(), company)).fetchall()
    return {k: {"answer": a, "note": n, "sent": s} for k, a, n, s in rows}


def set_check_state(email: str, company: str, keys: list[str], changes: dict) -> dict[str, dict]:
    """Changes the given fields for each key (None clears one); a key with nothing left is removed."""
    now = datetime.now(timezone.utc).isoformat()
    current = check_state(email, company)
    out = {}
    with _lock, _connect() as db:
        for k in keys:
            row = {**{"answer": None, "note": None, "sent": None}, **current.get(k, {}), **changes}
            if not (row["answer"] or row["note"] or row["sent"]):
                db.execute("DELETE FROM check_state WHERE email = ? AND company = ? AND key = ?", (email.lower(), company, k))
                continue
            db.execute(
                "INSERT INTO check_state (email, company, key, answer, note, sent, updated)"
                " VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(email, company, key) DO UPDATE SET"
                " answer = excluded.answer, note = excluded.note, sent = excluded.sent, updated = excluded.updated",
                (email.lower(), company, k, row["answer"], row["note"], row["sent"], now),
            )
            out[k] = row
    return out


def check_review(email: str, company: str, year: int) -> dict | None:
    with _lock, _connect() as db:
        row = db.execute("SELECT result, updated FROM check_reviews WHERE email = ? AND company = ? AND year = ?",
                         (email.lower(), company, year)).fetchone()
    return {**json.loads(row[0]), "at": row[1]} if row else None


def save_check_review(email: str, company: str, year: int, result: dict) -> str:
    now = datetime.now(timezone.utc).isoformat()
    with _lock, _connect() as db:
        db.execute(
            "INSERT INTO check_reviews (email, company, year, result, updated) VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT(email, company, year) DO UPDATE SET result = excluded.result, updated = excluded.updated",
            (email.lower(), company, year, json.dumps(result), now),
        )
    return now


def payment_matches(email: str, company: str) -> dict[str, dict]:
    """line -> {fileName, doc, amount, date, how, payment}, for one company. `fileName` names the
    document: the uploaded file, or the supplier and number of a document picked from the books;
    `payment` is {date, amount, text}, or None for links made before it was kept."""
    with _lock, _connect() as db:
        rows = db.execute("SELECT line, file_name, doc, amount, created, how, pay_date, pay_amount, pay_text"
                          " FROM payment_matches WHERE email = ? AND company = ?", (email.lower(), company)).fetchall()
    return {line: {"fileName": f, "doc": d, "amount": a, "date": c[:10], "how": h,
                   "payment": {"date": pd, "amount": pa, "text": pt or ""} if pd and pa is not None else None}
            for line, f, d, a, c, h, pd, pa, pt in rows}


def save_payment_match(email: str, company: str, line: str, file_name: str, doc: str, amount: float,
                       how: str = "upload", payment: dict | None = None) -> None:
    now = datetime.now(timezone.utc).isoformat()
    pay = payment or {}
    with _lock, _connect() as db:
        if doc and how != "currency":  # one way of paying per invoice: a new one replaces the last
            # (a wrong currency, fx:, is no way of paying: it stays next to one)
            db.execute("DELETE FROM payment_matches WHERE email = ? AND company = ? AND doc = ? AND line != ?"
                       " AND line NOT LIKE 'fx:%'", (email.lower(), company, doc, line))
        db.execute(
            "INSERT INTO payment_matches (email, company, line, file_name, doc, amount, created, how,"
            " pay_date, pay_amount, pay_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(email, company, line) DO UPDATE SET"
            " file_name = excluded.file_name, doc = excluded.doc, amount = excluded.amount,"
            " created = excluded.created, how = excluded.how, pay_date = excluded.pay_date,"
            " pay_amount = excluded.pay_amount, pay_text = excluded.pay_text",
            (email.lower(), company, line, file_name, doc, amount, now, how,
             pay.get("date"), pay.get("amount"), pay.get("text")),
        )


def set_payment_match_doc(email: str, company: str, line: str, doc: str) -> None:
    """Names the invoice of a saved way of paying (older ones were saved without it)."""
    with _lock, _connect() as db:
        db.execute("UPDATE payment_matches SET doc = ? WHERE email = ? AND company = ? AND line = ?",
                   (doc, email.lower(), company, line))


def delete_payment_match(email: str, company: str, line: str) -> None:
    with _lock, _connect() as db:
        db.execute("DELETE FROM payment_matches WHERE email = ? AND company = ? AND line = ?",
                   (email.lower(), company, line))


def document_vats(email: str, company: str) -> dict[str, dict]:
    """doc -> {vat, source}: source "you" (typed) or "ai" (read from the document)."""
    with _lock, _connect() as db:
        rows = db.execute("SELECT doc, vat, source FROM document_vat WHERE email = ? AND company = ?",
                          (email.lower(), company)).fetchall()
    return {d: {"vat": v, "source": src} for d, v, src in rows}


def save_document_vat(email: str, company: str, doc: str, vat: float | None, source: str = "you") -> None:
    """`vat` None forgets it (the invoice then counts in full)."""
    with _lock, _connect() as db:
        if vat is None:
            db.execute("DELETE FROM document_vat WHERE email = ? AND company = ? AND doc = ?",
                       (email.lower(), company, doc))
            return
        db.execute(
            "INSERT INTO document_vat (email, company, doc, vat, source, updated) VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(email, company, doc) DO UPDATE SET vat = excluded.vat, source = excluded.source,"
            " updated = excluded.updated",
            (email.lower(), company, doc, vat, source, datetime.now(timezone.utc).isoformat()),
        )


def user_layer_counts(email: str, company: str) -> dict[str, int]:
    """How much the director added for one company: links and ways of paying by kind, VATs, answers."""
    with _lock, _connect() as db:
        hows = dict(db.execute("SELECT how, count(*) FROM payment_matches WHERE email = ? AND company = ? GROUP BY how",
                               (email.lower(), company)).fetchall())
        vats = db.execute("SELECT count(*) FROM document_vat WHERE email = ? AND company = ?", (email.lower(), company)).fetchone()[0]
        answers = db.execute("SELECT count(*) FROM check_state WHERE email = ? AND company = ? AND (answer IS NOT NULL OR note IS NOT NULL)",
                             (email.lower(), company)).fetchone()[0]
    return {"links": sum(n for h, n in hows.items() if h in ("upload", "document", "invoice")),
            "currency": hows.get("currency", 0),
            "paid": sum(n for h, n in hows.items() if h in ("private", "cash", "card")),
            "private": hows.get("nobusiness", 0), "dropped": hows.get("drop", 0), "vat": vats, "answers": answers}


def clear_user_layer(email: str, company: str) -> None:
    """Forgets everything the director added for one company: links, ways of paying, private bank
    lines, dropped invoices, VATs and answers. What was mailed stays marked as mailed."""
    with _lock, _connect() as db:
        args = (email.lower(), company)
        db.execute("DELETE FROM payment_matches WHERE email = ? AND company = ?", args)
        db.execute("DELETE FROM document_vat WHERE email = ? AND company = ?", args)
        db.execute("UPDATE check_state SET answer = NULL, note = NULL WHERE email = ? AND company = ?", args)
        db.execute("DELETE FROM check_state WHERE email = ? AND company = ? AND sent IS NULL", args)


def delete(email: str) -> None:
    """Disconnect: the stored secret and everything kept for this user's books go."""
    with _lock, _connect() as db:
        db.execute("DELETE FROM connections WHERE email = ?", (email.lower(),))
        db.execute("DELETE FROM chart_mappings WHERE email = ?", (email.lower(),))
        db.execute("DELETE FROM check_state WHERE email = ?", (email.lower(),))
        db.execute("DELETE FROM check_reviews WHERE email = ?", (email.lower(),))
        db.execute("DELETE FROM payment_matches WHERE email = ?", (email.lower(),))
        db.execute("DELETE FROM document_vat WHERE email = ?", (email.lower(),))
        # What the books answered (app/books_cache.py), if anything was kept.
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'books_cache'").fetchone():
            db.execute("DELETE FROM books_cache WHERE email = ?", (email.lower(),))
