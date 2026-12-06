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


def delete(email: str) -> None:
    """Disconnect: the stored secret and everything kept for this user's books go."""
    with _lock, _connect() as db:
        db.execute("DELETE FROM connections WHERE email = ?", (email.lower(),))
        db.execute("DELETE FROM chart_mappings WHERE email = ?", (email.lower(),))
