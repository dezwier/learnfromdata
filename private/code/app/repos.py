"""The repos each signed-in user added: GitHub owner/name, and for a private repo their token.

Stored in a small SQLite file (`CODE_DB`, on a Railway volume online). Tokens are encrypted with
`CODE_SECRET` (a Fernet key) and never sent back to the browser. A public repo needs no token.
Before a repo is saved, GitHub is asked with the user's own token (never the studio's), so nobody
can add a private repo they cannot read themselves.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

_lock = threading.Lock()
MAX_REPOS = int(os.getenv("CODE_MAX_REPOS", "10"))
MAX_REPO_MB = int(os.getenv("CODE_MAX_REPO_MB", "1000"))
GITHUB_API = os.getenv("CODE_GITHUB_API", "https://api.github.com")
_REPO = re.compile(r"^(?:https?://)?(?:www\.)?(?:github\.com[/:])?([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/([A-Za-z0-9._-]{1,100}?)(?:\.git)?/?$")


class RepoError(ValueError):
    """Shown to the user as is."""


@dataclass
class UserRepo:
    id: int
    github: str  # owner/name
    token: str  # "" for a public repo
    private: bool


def parse(text: str) -> str:
    """'owner/name', or a github.com URL -> 'owner/name'."""
    m = _REPO.match(text.strip())
    if not m or m.group(2) in (".", ".."):
        raise RepoError("Enter a GitHub repo as owner/name, or its github.com link")
    return f"{m.group(1)}/{m.group(2)}"


def check_on_github(github: str, token: str) -> dict:
    """GitHub's view of the repo, read with the user's token (or none): private, size, full name."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "learnfromdata-code-analysis",
               "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{GITHUB_API}/repos/{github}", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as res:  # noqa: S310 - fixed https host
            data = json.loads(res.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise RepoError("GitHub did not accept this token") from exc
        if exc.code in (403, 404):
            raise RepoError("GitHub has no repo by that name that this token can read. For a private repo, "
                            "add a token with read access to its contents.") from exc
        raise RepoError(f"GitHub answered HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RepoError("GitHub could not be reached just now") from exc
    if (data.get("size") or 0) > MAX_REPO_MB * 1024:
        raise RepoError(f"This repo is over {MAX_REPO_MB} MB on GitHub, too big to analyse here")
    return {"github": str(data.get("full_name") or github), "private": bool(data.get("private"))}


def _db_path() -> Path:
    return Path(os.getenv("CODE_DB", str(Path(__file__).resolve().parent.parent / "data" / "code.db")))


def _fernet() -> Fernet:
    secret = os.getenv("CODE_SECRET", "").strip()
    if not secret:
        raise RepoError("Private repos cannot be added yet: the server has no key to store tokens safely")
    return Fernet(secret.encode())


def can_store_tokens() -> bool:
    return bool(os.getenv("CODE_SECRET", "").strip())


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE IF NOT EXISTS repos (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT NOT NULL,"
        " github TEXT NOT NULL, token_enc BLOB, private INTEGER NOT NULL DEFAULT 0, added TEXT NOT NULL,"
        " UNIQUE(email, github))"
    )
    return db


def _connect_studio() -> sqlite3.Connection:
    db = _connect()
    db.execute("CREATE TABLE IF NOT EXISTS studio_off (slug TEXT PRIMARY KEY, since TEXT NOT NULL)")
    return db


def studio_off() -> set[str]:
    """The studio's apps the owner disconnected: not read, not shown, until connected again."""
    try:
        with _lock, _connect_studio() as db:
            return {slug for (slug,) in db.execute("SELECT slug FROM studio_off")}
    except sqlite3.Error:
        return set()


def set_studio(slug: str, on: bool) -> None:
    with _lock, _connect_studio() as db:
        if on:
            db.execute("DELETE FROM studio_off WHERE slug = ?", (slug,))
        else:
            db.execute("INSERT OR IGNORE INTO studio_off (slug, since) VALUES (?, ?)",
                       (slug, datetime.now(timezone.utc).isoformat()))


def list_for(email: str) -> list[UserRepo]:
    if not email:
        return []
    with _lock, _connect() as db:
        rows = db.execute("SELECT id, github, token_enc, private FROM repos WHERE email = ? ORDER BY id",
                          (email.lower(),)).fetchall()
    out = []
    for rid, github, enc, private in rows:
        token = ""
        if enc:
            try:
                token = _fernet().decrypt(enc).decode()
            except (InvalidToken, RepoError, ValueError):
                continue  # the key changed: the repo has to be added again
        out.append(UserRepo(rid, github, token, bool(private)))
    return out


def add(email: str, github: str, token: str, private: bool) -> int:
    enc = _fernet().encrypt(token.encode()) if token else None
    with _lock, _connect() as db:
        (count,) = db.execute("SELECT COUNT(*) FROM repos WHERE email = ?", (email.lower(),)).fetchone()
        exists = db.execute("SELECT id FROM repos WHERE email = ? AND lower(github) = lower(?)",
                            (email.lower(), github)).fetchone()
        if exists:
            db.execute("UPDATE repos SET token_enc = ?, private = ? WHERE id = ?", (enc, int(private), exists[0]))
            return int(exists[0])
        if count >= MAX_REPOS:
            raise RepoError(f"Up to {MAX_REPOS} repos each: remove one first")
        cur = db.execute("INSERT INTO repos (email, github, token_enc, private, added) VALUES (?, ?, ?, ?, ?)",
                         (email.lower(), github, enc, int(private), datetime.now(timezone.utc).isoformat()))
        return int(cur.lastrowid)


def remove(email: str, repo_id: int) -> bool:
    with _lock, _connect() as db:
        cur = db.execute("DELETE FROM repos WHERE email = ? AND id = ?", (email.lower(), repo_id))
        return cur.rowcount > 0
