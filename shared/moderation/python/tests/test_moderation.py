import io
from datetime import datetime
from typing import Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import DateTime, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool

from lfd_moderation import (
    AlreadyPending,
    Filters,
    NotFound,
    ReportError,
    Reports,
    Screenshots,
    Target,
    prepare,
    user_target,
)
from lfd_moderation.fastapi import admin_router, user_router


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "user"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String)


class Card(Base):
    __tablename__ = "card"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("user.id"))
    term: Mapped[str] = mapped_column(String)


class Report(Base):
    __tablename__ = "content_report"
    id: Mapped[int] = mapped_column(primary_key=True)
    target_type: Mapped[str] = mapped_column(String(16))
    target_id: Mapped[int] = mapped_column(Integer)
    reported_by_user_id: Mapped[int] = mapped_column(Integer)
    owned_by_user_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    reason_code: Mapped[str] = mapped_column(String(64))
    reason_text: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="new")
    priority: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    image_url: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    side: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)


class MemoryStore:
    def __init__(self):
        self.objects = {}

    def put(self, key, data, content_type=None):
        self.objects[key] = data
        return key

    def get(self, key):
        return self.objects.get(key)


def card_owner(session, target_id, fields):
    card = session.get(Card, target_id)
    if card is None:
        raise NotFound("card not found")
    if fields.get("side") not in (None, 1, 2):
        raise ReportError("side does not belong to this card")
    return card.user_id


def card_labels(session, ids):
    return {c.id: c.term for c in session.query(Card).filter(Card.id.in_(ids))}


@pytest.fixture
def env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.add_all([User(id=1, username="ann"), User(id=2, username="bob"), Card(id=10, user_id=2, term="tree")])
        s.commit()
    store = MemoryStore()
    reports = Reports(
        Report,
        [Target("card", card_owner, card_labels, extra=("side",)), user_target(User)],
        screenshots=Screenshots(store, fallback=lambda ref: b"legacy" if ref.startswith("/assets/") else None),
    )
    return engine, reports, store


def png(w=20, h=10) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "red").save(buf, format="JPEG")
    return buf.getvalue()


def test_create_owner_duplicate_and_cancel(env):
    engine, reports, store = env
    with Session(engine) as s:
        row = reports.create(s, reporter_id=1, target_type="card", target_id=10, reason_code="spam",
                             reason_text="  bad  ", screenshot=png(), fields={"side": 2})
        assert (row.owned_by_user_id, row.reason_text, row.side, row.status) == (2, "bad", 2, "new")
        assert row.image_url in store.objects and store.objects[row.image_url][:4] == b"\x89PNG"
        with pytest.raises(AlreadyPending):
            reports.create(s, reporter_id=1, target_type="card", target_id=10, reason_code="spam")
        assert reports.latest(s, 1, "card", 10).id == row.id
        assert reports.screenshot(s, row.id, reporter_id=2) is None
        assert reports.screenshot(s, row.id, reporter_id=1)[:4] == b"\x89PNG"
        reports.update(s, row.id, status="in_review")
        with pytest.raises(ReportError):
            reports.cancel(s, row.id, 1)
        reports.update(s, row.id, status="resolved")
        again = reports.create(s, reporter_id=1, target_type="card", target_id=10, reason_code="other")
        assert not reports.cancel(s, again.id, 2)
        assert reports.cancel(s, again.id, 1)


def test_validation(env):
    engine, reports, _ = env
    with Session(engine) as s:
        for kwargs, error in [
            (dict(target_type="nope", target_id=1, reason_code="spam"), ReportError),
            (dict(target_type="card", target_id=10, reason_code="rude"), ReportError),
            (dict(target_type="card", target_id=99, reason_code="spam"), NotFound),
            (dict(target_type="user", target_id=1, reason_code="spam"), ReportError),
            (dict(target_type="user", target_id=99, reason_code="spam"), NotFound),
            (dict(target_type="card", target_id=10, reason_code="spam", fields={"side": 7}), ReportError),
        ]:
            with pytest.raises(error):
                reports.create(s, reporter_id=1, **kwargs)
        with pytest.raises(ReportError):
            reports.create(s, reporter_id=1, target_type="card", target_id=10, reason_code="spam", screenshot=b"x")


def test_queue_labels_per_day_and_delete_for_user(env):
    engine, reports, _ = env
    with Session(engine) as s:
        a = reports.create(s, reporter_id=1, target_type="user", target_id=2, reason_code="spam")
        b = reports.create(s, reporter_id=1, target_type="card", target_id=10, reason_code="other")
        reports.update(s, b.id, priority=5)
        s.add(Report(target_type="card", target_id=11, reported_by_user_id=1, owned_by_user_id=1,
                     reason_code="old_code", status="new", created_at=datetime.utcnow()))
        s.commit()
        rows, total = reports.queue(s, Filters())
        assert total == 3
        assert [(r.id, label) for r, label in rows][:2] == [(b.id, "tree"), (a.id, "@bob")]
        assert rows[2][1] == "card 11 (deleted)"
        assert reports.queue(s, Filters(target_types=["user"]))[1] == 1
        assert reports.per_day(s, Filters()) == [(datetime.utcnow().strftime("%Y-%m-%d"), 3)]
        assert "old_code" in reports.dimensions(s)["reason_codes"]
        with pytest.raises(ReportError):
            reports.queue(s, Filters(statuses=["gone"]))
        with pytest.raises(ReportError):
            reports.queue(s, Filters(from_day="2026-02-01", to_day="2026-01-01"))
        reports.delete_for_user(s, 2)  # reported user and owner of the card
        s.commit()
        assert reports.queue(s, Filters())[1] == 1


def test_prepare_keeps_size_and_limits_large():
    img = Image.open(io.BytesIO(prepare(png(30, 10))))
    assert img.size == (30, 10) and img.format == "PNG"
    img = Image.open(io.BytesIO(prepare(png(400, 100), max_side=200)))
    assert img.size == (200, 50)
    with pytest.raises(ValueError):
        prepare(b"not an image")


def test_routers_with_legacy_field_names(env):
    engine, reports, _ = env
    current = {"id": 1}

    class U:
        def __init__(self, uid):
            self.id = uid

    def get_session():
        with Session(engine) as s:
            yield s

    app = FastAPI()
    app.include_router(
        user_router(reports, current_user=lambda: U(current["id"]), get_session=get_session,
                    aliases={"report_target_type": "target_type", "concept_id": "target_id",
                             "reported_user_id": "target_id"}, default_type="card"),
        prefix="/content-reports",
    )
    app.include_router(admin_router(reports, admin_user=lambda: U(1), get_session=get_session),
                       prefix="/admin/content-reports")
    c = TestClient(app)

    assert c.get("/content-reports/me", params={"concept_id": 10}).json() is None
    r = c.post("/content-reports", data={"concept_id": "10", "side": "1", "reason_code": "spam"},
               files={"screenshot": ("s.jpg", png(), "image/jpeg")})
    assert r.status_code == 201, r.text
    rid = r.json()["id"]
    me = c.get("/content-reports/me", params={"target_type": "card", "target_id": 10}).json()
    assert me["id"] == rid and me["has_screenshot"] and "image_url" not in me
    assert c.get("/content-reports/me/screenshot", params={"report_id": rid}).headers["content-type"] == "image/png"
    assert c.post("/content-reports", data={"concept_id": "10", "reason_code": "spam"}).status_code == 409
    r = c.post("/content-reports", data={"report_target_type": "user", "reported_user_id": "2",
                                         "concept_id": "", "reason_code": "spam"})
    assert r.status_code == 201, r.text
    assert c.post("/content-reports", data={"target_type": "card", "target_id": "99",
                                            "reason_code": "spam"}).status_code == 404
    assert c.post("/content-reports", data={"target_type": "card", "reason_code": "spam"}).status_code == 400

    q = c.get("/admin/content-reports", params={"target_type": "card"}).json()
    assert q["total"] == 1 and q["items"][0]["target_label"] == "tree" and q["items"][0]["extra"] == {"side": 1}
    assert c.get("/admin/content-reports/over-time").json()["buckets"][0]["count"] == 2
    assert c.get("/admin/content-reports/dimensions").json()["target_types"] == ["card", "user"]
    assert c.get(f"/admin/content-reports/{rid}/screenshot").status_code == 200
    assert c.patch(f"/admin/content-reports/{rid}", json={"status": "bogus"}).status_code == 400
    assert c.patch(f"/admin/content-reports/{rid}", json={"status": "in_review"}).json()["status"] == "in_review"
    assert c.delete("/content-reports/me", params={"report_id": rid}).status_code == 400
    current["id"] = 2
    assert c.delete("/content-reports/me", params={"report_id": rid}).status_code == 404
