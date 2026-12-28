"""The journal behind the Baby page (artifacts/pregnancy, shown at private.learnfromdata.ai/baby/).

Anyone who is signed in to the site can keep one journal and share it with a partner: a due date,
and what they add along the way (notes, to-dos, measurements, photos, ticks). The page itself is
static and generic; this service only holds what people add.

Online it has no public domain. The website's nginx forwards /baby/app/api/ here with the
signed-in email in X-User-Email ("" for visitors) and a header only nginx knows.
"""

from __future__ import annotations

import hmac
import io
import json
import logging
import os
import re
import uuid
from datetime import date

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, field_validator

from . import store

log = logging.getLogger("baby")
app = FastAPI(title="Baby journal", docs_url=None, redoc_url=None, openapi_url=None)

# Locally (no PRIVATE_GATE_SECRET) the service is open on 127.0.0.1 as one user, "local".
GATE_SECRET = os.getenv("PRIVATE_GATE_SECRET", "")
PRIVATE_ORIGIN = os.getenv("PRIVATE_ORIGIN", "https://private.learnfromdata.ai")
KINDS = ("note", "todo", "measure", "tick")  # "photo" entries are made by /api/photos only
MAX_DATA = 20_000          # bytes of an entry's JSON
MAX_UPLOAD = 15 * 1024 * 1024
MAX_SIDE = 1600
MAX_ENTRIES = 5000        # per journal, photos included: anyone signed in can start one
MAX_MEMBERS = 6
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@app.middleware("http")
async def require_gate(request: Request, call_next):
    if request.url.path == "/health":
        return PlainTextResponse("ok")
    if GATE_SECRET:
        if not hmac.compare_digest(request.headers.get("x-private-gate", ""), GATE_SECRET):
            return PlainTextResponse("Forbidden", status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("origin") != PRIVATE_ORIGIN:
            return PlainTextResponse("Forbidden", status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def seed() -> None:
    """The journal named in BABY_SEED ({"members": [...], "due": "YYYY-MM-DD", "name": ""}),
    made once: later starts leave it, and whatever its members changed, alone."""
    raw = os.getenv("BABY_SEED", "").strip()
    if not raw:
        return
    try:
        spec = json.loads(raw)
        members = [str(m).strip().lower() for m in spec["members"]]
        due = _day(spec["due"])
        if not members or any(store.journal_id(m) for m in members):
            return
        store.create(members, due, name=str(spec.get("name", ""))[:80])
    except Exception:  # a typo in the variable must not keep the service down
        log.exception("BABY_SEED could not be used")


def _day(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("a day is YYYY-MM-DD")
    date.fromisoformat(value)
    return value


seed()


# -- who is asking -----------------------------------------------------------
def viewer(request: Request) -> str:
    if not GATE_SECRET:
        return "local"
    return request.headers.get("x-user-email", "").strip().lower()


def signed_in(request: Request) -> str:
    email = viewer(request)
    if not email:
        raise HTTPException(401, "Log in first")
    return email


def my_journal(request: Request) -> tuple[str, str]:
    """(email, journal id); 404 when this user has no journal, as for anything not theirs."""
    email = signed_in(request)
    jid = store.journal_id(email)
    if not jid:
        raise HTTPException(404, "Not found")
    return email, jid


# -- journal -----------------------------------------------------------------
class JournalIn(BaseModel):
    due: str
    birth: str | None = None
    name: str = ""

    @field_validator("due")
    @classmethod
    def _due(cls, v):
        return _day(v)

    @field_validator("birth")
    @classmethod
    def _birth(cls, v):
        return _day(v) if v else None

    @field_validator("name")
    @classmethod
    def _name(cls, v):
        return v.strip()[:80]


class JournalPatch(BaseModel):
    due: str | None = None
    birth: str | None = None
    name: str | None = None

    @field_validator("due", "birth")
    @classmethod
    def _d(cls, v):
        return _day(v) if v else None

    @field_validator("name")
    @classmethod
    def _name(cls, v):
        return v.strip()[:80] if v is not None else None


@app.get("/api/me")
def me(request: Request) -> dict:
    email = viewer(request)
    jid = store.journal_id(email) if email else None
    return {"email": email, "journal": store.journal(jid) if jid else None}


@app.post("/api/journal")
def create_journal(body: JournalIn, request: Request) -> dict:
    email = signed_in(request)
    if store.journal_id(email):
        raise HTTPException(409, "You already have a journal")
    return store.journal(store.create([email], body.due, body.birth, body.name))


@app.patch("/api/journal")
def patch_journal(body: JournalPatch, request: Request) -> dict:
    _, jid = my_journal(request)
    fields = body.model_dump(exclude_unset=True)
    if "due" in fields and not fields["due"]:
        raise HTTPException(422, "A journal needs a due date")
    if fields.get("name") is None:
        fields.pop("name", None)
    store.update(jid, fields)
    return store.journal(jid)


@app.delete("/api/journal", status_code=204)
def delete_journal(request: Request) -> Response:
    _, jid = my_journal(request)
    store.delete(jid)
    return Response(status_code=204)


class MemberIn(BaseModel):
    email: str

    @field_validator("email")
    @classmethod
    def _email(cls, v):
        v = v.strip().lower()
        if not EMAIL.fullmatch(v) or len(v) > 200:
            raise ValueError("not an email address")
        return v


@app.post("/api/journal/members")
def add_member(body: MemberIn, request: Request) -> dict:
    _, jid = my_journal(request)
    if len(store.journal(jid)["members"]) >= MAX_MEMBERS:
        raise HTTPException(409, f"A journal has at most {MAX_MEMBERS} people")
    if not store.add_member(jid, body.email):
        raise HTTPException(409, "That address already has a journal")
    return store.journal(jid)


@app.delete("/api/journal/members/{email}")
def remove_member(email: str, request: Request):
    _, jid = my_journal(request)
    if store.remove_member(jid, email.strip().lower()) == 0:
        store.delete(jid)  # nobody left to open it
        return Response(status_code=204)
    return store.journal(jid)


# -- entries -----------------------------------------------------------------
class EntryIn(BaseModel):
    kind: str
    day: str
    data: dict

    @field_validator("kind")
    @classmethod
    def _kind(cls, v):
        if v not in KINDS:
            raise ValueError("unknown kind")
        return v

    @field_validator("day")
    @classmethod
    def _d(cls, v):
        return _day(v)


class EntryPatch(BaseModel):
    day: str | None = None
    data: dict | None = None

    @field_validator("day")
    @classmethod
    def _d(cls, v):
        return _day(v) if v else None


def _room(jid: str) -> None:
    if store.count_entries(jid) >= MAX_ENTRIES:
        raise HTTPException(409, "This journal is full")


def _fits(data: dict | None) -> None:
    if data is not None and len(json.dumps(data)) > MAX_DATA:
        raise HTTPException(413, "Too long")


@app.post("/api/entries")
def add_entry(body: EntryIn, request: Request) -> dict:
    email, jid = my_journal(request)
    _fits(body.data)
    _room(jid)
    if body.kind == "tick" and not isinstance(body.data.get("key"), str):
        raise HTTPException(422, "A tick names its item")
    return store.add_entry(jid, body.kind, body.day, body.data, email)


@app.patch("/api/entries/{eid}")
def patch_entry(eid: str, body: EntryPatch, request: Request) -> dict:
    _, jid = my_journal(request)
    _fits(body.data)
    current = store.entry(jid, eid)
    if not current:
        raise HTTPException(404, "Not found")
    data = body.data
    if data is not None and current["kind"] == "photo":  # only the caption is theirs to change
        data = {**current["data"], "caption": str(data.get("caption", ""))[:500]}
    return store.update_entry(jid, eid, body.day, data)


@app.delete("/api/entries/{eid}", status_code=204)
def delete_entry(eid: str, request: Request) -> Response:
    _, jid = my_journal(request)
    if not store.delete_entry(jid, eid):
        raise HTTPException(404, "Not found")
    return Response(status_code=204)


# -- photos ------------------------------------------------------------------
@app.post("/api/photos")
async def add_photo(request: Request, file: UploadFile = File(...), day: str = Form(...), caption: str = Form("")) -> dict:
    email, jid = my_journal(request)
    try:
        day = _day(day)
    except ValueError:
        raise HTTPException(422, "a day is YYYY-MM-DD")
    _room(jid)
    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Photos can be up to 15 MB")
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img).convert("RGB")  # upright, then no EXIF (location) kept
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "That file is not a picture this can read")
    eid = uuid.uuid4().hex
    path = store.photo_path(jid, eid)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=85, optimize=True)
    return store.add_entry(jid, "photo", day, {"caption": caption.strip()[:500], "w": img.width, "h": img.height}, email, eid)


@app.get("/api/photos/{eid}")
def photo(eid: str, request: Request) -> FileResponse:
    email = viewer(request)
    jid = store.journal_id(email) if email else None
    if not jid or not re.fullmatch(r"[0-9a-f]{32}", eid) or not store.entry(jid, eid):
        raise HTTPException(404, "Not found")
    path = store.photo_path(jid, eid)
    if not path.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


# Locally only: serve the page itself (artifacts/pregnancy) next to the API, as nginx does online.
if not GATE_SECRET and os.getenv("BABY_PAGE"):
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=os.environ["BABY_PAGE"], html=True), name="page")
