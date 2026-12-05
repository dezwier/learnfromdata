"""Each signed-in user's Yuki connection: their access key, encrypted, and the access level.

Stored in a small SQLite file (`ACCOUNTING_DB`, on a Railway volume online). The access key
is encrypted with `ACCOUNTING_SECRET` (a Fernet key); without that secret, nothing can be saved.
"""

from __future__ import annotations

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
    access_key: str
    region: str
    write: bool
    company: str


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
    return db


def get(email: str) -> Connection | None:
    if not email:
        return None
    with _lock, _connect() as db:
        row = db.execute("SELECT key_enc, region, write, company FROM connections WHERE email = ?", (email.lower(),)).fetchone()
    if not row:
        return None
    try:
        key = _fernet().decrypt(row[0]).decode()
    except (InvalidToken, ConnectionError_):
        return None
    return Connection(email.lower(), key, row[1], bool(row[2]), row[3])


def save(email: str, access_key: str, region: str, write: bool, company: str) -> None:
    token = _fernet().encrypt(access_key.encode())
    with _lock, _connect() as db:
        db.execute(
            "INSERT INTO connections (email, key_enc, region, write, company, updated) VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(email) DO UPDATE SET key_enc = excluded.key_enc, region = excluded.region,"
            " write = excluded.write, company = excluded.company, updated = excluded.updated",
            (email.lower(), token, region, int(write), company, datetime.now(timezone.utc).isoformat()),
        )


def set_write(email: str, write: bool) -> None:
    with _lock, _connect() as db:
        db.execute("UPDATE connections SET write = ? WHERE email = ?", (int(write), email.lower()))


def delete(email: str) -> None:
    with _lock, _connect() as db:
        db.execute("DELETE FROM connections WHERE email = ?", (email.lower(),))
