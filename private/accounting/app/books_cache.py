"""What the books platform answered, kept on disk (the same SQLite file as connections.py).

The cache in main.py lives in memory, so every deploy used to fetch everything again, and a
platform with a daily limit (Yuki: 1000 calls per domain) can run out. Kept here, a restart
starts from the last answers, and when the platform refuses the app can still show them.
Encrypted with `ACCOUNTING_SECRET` like the keys; without that secret nothing is kept on disk.
"""

from __future__ import annotations

import pickle

from . import connections


def _key(key: tuple) -> str:
    return repr(key)


def _ready() -> bool:
    try:
        connections._fernet()
        return True
    except connections.ConnectionError_:
        return False


def _table(db) -> None:
    db.execute(
        "CREATE TABLE IF NOT EXISTS books_cache ("
        " key TEXT PRIMARY KEY, scope TEXT NOT NULL, email TEXT NOT NULL, at REAL NOT NULL, value BLOB NOT NULL)"
    )


def get(key: tuple) -> tuple[float, object, bool] | None:
    """(time.time() it was fetched, value, still fresh), or None. A negative time on disk marks
    an answer that was expired (clear_cache after a change): kept to fall back on only."""
    if not _ready():
        return None
    try:
        with connections._lock, connections._connect() as db:
            _table(db)
            row = db.execute("SELECT at, value FROM books_cache WHERE key = ?", (_key(key),)).fetchone()
        if not row:
            return None
        return abs(row[0]), pickle.loads(connections._fernet().decrypt(row[1])), row[0] > 0
    except Exception:  # an unreadable entry is just a miss
        return None


def put(key: tuple, email: str, at: float, value: object) -> None:
    if not _ready():
        return
    try:
        blob = connections._fernet().encrypt(pickle.dumps(value))
        with connections._lock, connections._connect() as db:
            _table(db)
            db.execute(
                "INSERT OR REPLACE INTO books_cache (key, scope, email, at, value) VALUES (?, ?, ?, ?, ?)",
                (_key(key), key[0], email.lower(), at, blob),
            )
    except Exception:  # the disk copy is a help, never a reason to fail
        pass


def expire(scope: str) -> None:
    """Mark one scope's answers as to be fetched again, keeping them to fall back on."""
    if not _ready():
        return
    with connections._lock, connections._connect() as db:
        _table(db)
        db.execute("UPDATE books_cache SET at = -abs(at) WHERE scope = ?", (scope,))


def forget_all() -> None:
    if not _ready():
        return
    with connections._lock, connections._connect() as db:
        _table(db)
        db.execute("DELETE FROM books_cache")
