"""Where the journals are kept: one SQLite file (`BABY_DB`) and a folder of photos
(`BABY_PHOTOS`), both on a Railway volume online.

- `journals`: one per family: due date, birth date once known, the baby's name.
- `members`: who may open a journal, by the email of their site login. One journal per email.
- `entries`: what they add: notes, to-dos, measurements, photos (the picture itself is a file,
  `<journal>/<entry>.jpg`) and ticks on the page's own preparation items.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS journals (
    id TEXT PRIMARY KEY,
    due TEXT NOT NULL,
    birth TEXT,
    name TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS members (
    email TEXT PRIMARY KEY,
    journal TEXT NOT NULL,
    added REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS entries (
    id TEXT PRIMARY KEY,
    journal TEXT NOT NULL,
    kind TEXT NOT NULL,
    day TEXT NOT NULL,
    data TEXT NOT NULL,
    by TEXT NOT NULL,
    at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS entries_journal ON entries (journal, day);
"""


def db_path() -> Path:
    return Path(os.getenv("BABY_DB", "baby.db"))


def photos_dir() -> Path:
    return Path(os.getenv("BABY_PHOTOS", "photos"))


@contextmanager
def conn():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    try:
        c.executescript(SCHEMA)
        yield c
        c.commit()
    finally:
        c.close()


def _entry(row: sqlite3.Row) -> dict:
    return {"id": row["id"], "kind": row["kind"], "day": row["day"], "data": json.loads(row["data"]),
            "by": row["by"], "at": row["at"]}


def journal_id(email: str) -> str | None:
    with conn() as c:
        row = c.execute("SELECT journal FROM members WHERE email = ?", (email,)).fetchone()
    return row["journal"] if row else None


def journal(jid: str) -> dict | None:
    with conn() as c:
        j = c.execute("SELECT * FROM journals WHERE id = ?", (jid,)).fetchone()
        if not j:
            return None
        members = [r["email"] for r in c.execute("SELECT email FROM members WHERE journal = ? ORDER BY added, rowid", (jid,))]
        entries = [_entry(r) for r in c.execute("SELECT * FROM entries WHERE journal = ? ORDER BY day, at", (jid,))]
    return {"id": j["id"], "due": j["due"], "birth": j["birth"], "name": j["name"], "members": members, "entries": entries}


def create(members: list[str], due: str, birth: str | None = None, name: str = "") -> str:
    jid = uuid.uuid4().hex
    now = time.time()
    with conn() as c:
        c.execute("INSERT INTO journals (id, due, birth, name, created) VALUES (?, ?, ?, ?, ?)", (jid, due, birth, name, now))
        for i, email in enumerate(members):
            c.execute("INSERT INTO members (email, journal, added) VALUES (?, ?, ?)", (email, jid, now + i * 1e-3))
    return jid


def update(jid: str, fields: dict) -> None:
    keep = {k: v for k, v in fields.items() if k in ("due", "birth", "name")}
    if not keep:
        return
    with conn() as c:
        c.execute(f"UPDATE journals SET {', '.join(k + ' = ?' for k in keep)} WHERE id = ?", (*keep.values(), jid))


def delete(jid: str) -> None:
    with conn() as c:
        c.execute("DELETE FROM entries WHERE journal = ?", (jid,))
        c.execute("DELETE FROM members WHERE journal = ?", (jid,))
        c.execute("DELETE FROM journals WHERE id = ?", (jid,))
    shutil.rmtree(photos_dir() / jid, ignore_errors=True)


def add_member(jid: str, email: str) -> bool:
    """False when that email already has a journal (this one or another)."""
    with conn() as c:
        if c.execute("SELECT 1 FROM members WHERE email = ?", (email,)).fetchone():
            return False
        c.execute("INSERT INTO members (email, journal, added) VALUES (?, ?, ?)", (email, jid, time.time()))
    return True


def remove_member(jid: str, email: str) -> int:
    """Members left afterwards."""
    with conn() as c:
        c.execute("DELETE FROM members WHERE journal = ? AND email = ?", (jid, email))
        return c.execute("SELECT COUNT(*) AS n FROM members WHERE journal = ?", (jid,)).fetchone()["n"]


def entry(jid: str, eid: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM entries WHERE id = ? AND journal = ?", (eid, jid)).fetchone()
    return _entry(row) if row else None


def add_entry(jid: str, kind: str, day: str, data: dict, by: str, eid: str | None = None) -> dict:
    with conn() as c:
        if kind == "tick":  # one tick per item of the page's list: the newest replaces it
            for row in c.execute("SELECT id, data FROM entries WHERE journal = ? AND kind = 'tick'", (jid,)).fetchall():
                if json.loads(row["data"]).get("key") == data.get("key"):
                    c.execute("UPDATE entries SET day = ?, data = ?, by = ?, at = ? WHERE id = ?",
                              (day, json.dumps(data), by, time.time(), row["id"]))
                    eid = row["id"]
                    break
            else:
                eid = None
        if kind != "tick" or eid is None:
            eid = eid or uuid.uuid4().hex
            c.execute("INSERT INTO entries (id, journal, kind, day, data, by, at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (eid, jid, kind, day, json.dumps(data), by, time.time()))
        return _entry(c.execute("SELECT * FROM entries WHERE id = ?", (eid,)).fetchone())


def update_entry(jid: str, eid: str, day: str | None, data: dict | None) -> dict | None:
    with conn() as c:
        if not c.execute("SELECT 1 FROM entries WHERE id = ? AND journal = ?", (eid, jid)).fetchone():
            return None
        if day is not None:
            c.execute("UPDATE entries SET day = ? WHERE id = ?", (day, eid))
        if data is not None:
            c.execute("UPDATE entries SET data = ? WHERE id = ?", (json.dumps(data), eid))
        return _entry(c.execute("SELECT * FROM entries WHERE id = ?", (eid,)).fetchone())


def count_entries(jid: str) -> int:
    with conn() as c:
        return c.execute("SELECT COUNT(*) AS n FROM entries WHERE journal = ?", (jid,)).fetchone()["n"]


def delete_entry(jid: str, eid: str) -> bool:
    with conn() as c:
        done = c.execute("DELETE FROM entries WHERE id = ? AND journal = ?", (eid, jid)).rowcount > 0
    if done:
        photo_path(jid, eid).unlink(missing_ok=True)
    return done


def photo_path(jid: str, eid: str) -> Path:
    return photos_dir() / jid / f"{eid}.jpg"
