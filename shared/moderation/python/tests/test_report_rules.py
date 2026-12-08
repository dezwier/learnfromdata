"""Edge rules of SPEC.md (What users can report, Backend): duplicates while open, self-reports,
withdrawing, who sees screenshots, the admin queue's order, filters and windows, account deletion,
and the routes' error shapes and permissions."""

import io
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import pytest
from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient
from lfd_moderation import (
    PENDING,
    STATUSES,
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
from lfd_moderation import reports as reports_module
from lfd_moderation.fastapi import admin_router, user_router
from PIL import Image
from sqlalchemy import DateTime, ForeignKey, Integer, String, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool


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
        if key.startswith("bad:"):
            raise ValueError("not a key of this store")
        return self.objects.get(key)

    def delete(self, key):
        return self.objects.pop(key, None) is not None


def card_owner(session, target_id, fields):
    card = session.get(Card, target_id)
    if card is None:
        raise NotFound("card not found")
    if fields.get("side") not in (None, 1, 2):
        raise ReportError("side does not belong to this card")
    return card.user_id


def card_labels(session, ids):
    return {c.id: c.term for c in session.query(Card).filter(Card.id.in_(ids))}


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


@pytest.fixture
def env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.add_all([
            User(id=1, username="ann"), User(id=2, username="bob"), User(id=3, username="cid"),
            Card(id=10, user_id=2, term="tree"), Card(id=11, user_id=1, term="leaf"),
            Card(id=2, user_id=3, term="two"),  # a card whose id is also a user id
        ])
        s.commit()
    store = MemoryStore()
    reports = Reports(Report, [Target("card", card_owner, card_labels, extra=("side",)), user_target(User)],
                      screenshots=Screenshots(store))
    with Session(engine) as s:
        yield s, reports, store, engine


def image(w=20, h=10, fmt="JPEG", mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (w, h), "red" if mode != "P" else 1).save(buf, format=fmt)
    return buf.getvalue()


def file(reports, s, reporter=1, target_type="card", target_id=10, reason="spam", **kw):
    return reports.create(s, reporter_id=reporter, target_type=target_type, target_id=target_id, reason_code=reason, **kw)


def add(s, *, created_at, reporter=1, target_type="card", target_id=10, status="new", priority=None, reason="spam"):
    row = Report(target_type=target_type, target_id=target_id, reported_by_user_id=reporter, owned_by_user_id=2,
                 reason_code=reason, status=status, priority=priority, created_at=created_at)
    s.add(row)
    s.commit()
    return row


def count(s):
    return s.execute(select(func.count()).select_from(Report)).scalar()


# --- one open report per user and target --------------------------------------------------------


def test_pending_statuses():
    assert PENDING == {"new", "in_review"}
    assert set(STATUSES) == {"new", "in_review", "resolved", "dismissed"}


@pytest.mark.parametrize("status, refused", [("new", True), ("in_review", True), ("resolved", False),
                                             ("dismissed", False)])
def test_second_report_only_after_the_first_is_done(env, status, refused):
    s, reports, _, _ = env
    first = file(reports, s)
    reports.update(s, first.id, status=status)
    if refused:
        with pytest.raises(AlreadyPending):
            file(reports, s, reason="other")
        assert count(s) == 1
    else:
        assert file(reports, s, reason="other").id != first.id


def test_duplicate_refused_whatever_the_reason_or_screenshot(env):
    s, reports, store, _ = env
    file(reports, s)
    with pytest.raises(AlreadyPending) as caught:
        file(reports, s, reason="harassment_or_abuse", reason_text="again", screenshot=image())
    assert caught.value.status == 409
    assert store.objects == {}  # the refused report stored no screenshot


def test_other_reporters_may_report_the_same_target(env):
    s, reports, _, _ = env
    file(reports, s, reporter=1)
    file(reports, s, reporter=3)
    assert count(s) == 2


def test_same_id_of_another_type_is_another_target(env):
    s, reports, _, _ = env
    file(reports, s, target_type="card", target_id=2)
    file(reports, s, target_type="user", target_id=2)
    assert count(s) == 2


def test_after_resolved_then_new_the_new_one_blocks(env):
    s, reports, _, _ = env
    reports.update(s, file(reports, s).id, status="resolved")
    file(reports, s)
    with pytest.raises(AlreadyPending):
        file(reports, s)


# --- self-reports and targets ------------------------------------------------------------------


def test_cannot_report_yourself(env):
    s, reports, _, _ = env
    with pytest.raises(ReportError, match="yourself") as caught:
        file(reports, s, reporter=2, target_type="user", target_id=2)
    assert caught.value.status == 400 and count(s) == 0


def test_may_report_your_own_card(env):
    # Only user targets are not_self; content is the app's call.
    s, reports, _, _ = env
    assert file(reports, s, reporter=1, target_id=11).owned_by_user_id == 1


def test_owner_is_recorded(env):
    s, reports, _, _ = env
    assert file(reports, s, target_type="user", target_id=3).owned_by_user_id == 3
    assert file(reports, s, target_id=10).owned_by_user_id == 2


@pytest.mark.parametrize("reason", ["", "  ", None, "SPAM", "rude"])
def test_reason_must_be_one_of_the_list(env, reason):
    s, reports, _, _ = env
    with pytest.raises(ReportError, match="reason_code"):
        file(reports, s, reason=reason)


def test_reason_code_is_trimmed_and_blank_text_dropped(env):
    s, reports, _, _ = env
    row = file(reports, s, reason="  other ", reason_text="   ")
    assert row.reason_code == "other" and row.reason_text is None


def test_missing_target_id_is_refused(env):
    s, reports, _, _ = env
    with pytest.raises(ReportError, match="target_id"):
        file(reports, s, target_id=None)


def test_unknown_target_type_names_the_allowed(env):
    s, reports, _, _ = env
    with pytest.raises(ReportError, match=r"\['card', 'user'\]"):
        file(reports, s, target_type="comment")


def test_bad_screenshot_is_refused_and_nothing_is_saved(env):
    s, reports, store, _ = env
    with pytest.raises(ReportError, match="Invalid image file"):
        file(reports, s, screenshot=b"\x89PNG not really")
    assert count(s) == 0 and store.objects == {}


def test_screenshot_without_a_store_is_refused(env):
    s, _, _, _ = env
    bare = Reports(Report, [user_target(User)])
    with pytest.raises(ReportError, match="not accepted"):
        bare.create(s, reporter_id=1, target_type="user", target_id=2, reason_code="spam", screenshot=image())


def test_empty_screenshot_is_no_screenshot(env):
    s, reports, _, _ = env
    assert file(reports, s, screenshot=b"").image_url is None


def test_screenshot_is_stored_under_the_prefix_as_png(env):
    s, reports, store, _ = env
    row = file(reports, s, screenshot=image())
    assert row.image_url.startswith("report-screenshots/") and row.image_url.endswith(".png")
    assert store.objects[row.image_url][:8] == b"\x89PNG\r\n\x1a\n"


def test_created_at_is_naive_utc(env):
    s, reports, _, _ = env
    row = file(reports, s)
    assert row.created_at.tzinfo is None
    assert abs(row.created_at - utcnow()) < timedelta(seconds=5)


# --- withdrawing --------------------------------------------------------------------------------


def test_withdraw_then_report_again(env):
    s, reports, _, _ = env
    row = file(reports, s)
    assert reports.cancel(s, row.id, 1)
    assert count(s) == 0
    file(reports, s)


@pytest.mark.parametrize("status", ["in_review", "resolved", "dismissed"])
def test_only_new_reports_can_be_withdrawn(env, status):
    s, reports, _, _ = env
    row = file(reports, s)
    reports.update(s, row.id, status=status)
    with pytest.raises(ReportError, match="new"):
        reports.cancel(s, row.id, 1)
    assert count(s) == 1


def test_withdraw_someone_elses_or_missing_report_is_false(env):
    s, reports, _, _ = env
    row = file(reports, s)
    assert reports.cancel(s, row.id, 2) is False
    assert reports.cancel(s, 999, 1) is False
    assert count(s) == 1


def test_withdraw_twice(env):
    s, reports, _, _ = env
    row = file(reports, s)
    assert reports.cancel(s, row.id, 1) is True
    assert reports.cancel(s, row.id, 1) is False


# --- screenshots: reporter and admins only ------------------------------------------------------


def test_screenshot_visibility(env):
    s, reports, _, _ = env
    row = file(reports, s, screenshot=image())
    assert reports.screenshot(s, row.id, reporter_id=1)[:4] == b"\x89PNG"
    assert reports.screenshot(s, row.id, reporter_id=2) is None  # the owner of the card
    assert reports.screenshot(s, row.id)[:4] == b"\x89PNG"  # admin
    assert reports.screenshot(s, 999) is None


def test_screenshot_of_report_without_one(env):
    s, reports, _, _ = env
    assert reports.screenshot(s, file(reports, s).id) is None


def test_screenshot_load_refused_by_the_store_is_none():
    assert Screenshots(MemoryStore()).load("bad:key") is None


def test_screenshot_fallback_then_store():
    store = MemoryStore()
    store.objects["k"] = b"from-store"
    shots = Screenshots(store, fallback=lambda ref: b"old" if ref.startswith("/assets/") else None)
    assert shots.load("/assets/x.png") == b"old"
    assert shots.load("k") == b"from-store"


def test_prepare_applies_exif_orientation():
    img = Image.new("RGB", (40, 20), "red")
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 CW on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    assert Image.open(io.BytesIO(prepare(buf.getvalue()))).size == (20, 40)


@pytest.mark.parametrize("mode, out", [("P", "RGBA"), ("L", "RGB"), ("RGBA", "RGBA"), ("CMYK", "RGB")])
def test_prepare_modes(mode, out):
    fmt = "JPEG" if mode == "CMYK" else "PNG"
    assert Image.open(io.BytesIO(prepare(image(8, 8, fmt=fmt, mode=mode)))).mode == out


def test_prepare_scales_only_past_the_limit():
    assert Image.open(io.BytesIO(prepare(image(200, 50), max_side=200))).size == (200, 50)  # exactly at
    assert Image.open(io.BytesIO(prepare(image(201, 50), max_side=200))).size == (200, 50)  # just over
    assert Image.open(io.BytesIO(prepare(image(1000, 1), max_side=200))).size == (200, 1)  # never 0 px


# --- the queue ------------------------------------------------------------------------------------


def test_queue_order_priority_then_oldest_with_null_last(env):
    s, reports, _, _ = env
    now = utcnow()
    a = add(s, created_at=now - timedelta(hours=3))
    b = add(s, created_at=now - timedelta(hours=2), priority=1)
    c = add(s, created_at=now - timedelta(hours=1), priority=5)
    d = add(s, created_at=now - timedelta(hours=4), priority=5)
    e = add(s, created_at=now - timedelta(hours=5), priority=0)
    rows, total = reports.queue(s, Filters())
    assert [r.id for r, _ in rows] == [d.id, c.id, b.id, e.id, a.id] and total == 5


def test_queue_pages_and_total(env):
    s, reports, _, _ = env
    now = utcnow()
    ids = [add(s, created_at=now - timedelta(minutes=10 - i)).id for i in range(5)]
    rows, total = reports.queue(s, Filters(), skip=2, limit=2)
    assert [r.id for r, _ in rows] == ids[2:4] and total == 5
    rows, total = reports.queue(s, Filters(), skip=10, limit=2)
    assert rows == [] and total == 5


def test_default_window_is_the_last_90_days(env):
    s, reports, _, _ = env
    today = date.today()
    start = datetime(today.year, today.month, today.day)
    inside = add(s, created_at=start - timedelta(days=89))
    add(s, created_at=start - timedelta(days=89, microseconds=1))
    rows, total = reports.queue(s, Filters())
    assert [r.id for r, _ in rows] == [inside.id] and total == 1


def test_from_and_to_are_inclusive_days(env):
    s, reports, _, _ = env
    first = add(s, created_at=datetime(2026, 3, 1, 0, 0, 0))
    last = add(s, created_at=datetime(2026, 3, 2, 23, 59, 59, 999999))
    add(s, created_at=datetime(2026, 2, 28, 23, 59, 59))
    add(s, created_at=datetime(2026, 3, 3, 0, 0, 0))
    rows, total = reports.queue(s, Filters(from_day="2026-03-01", to_day="2026-03-02"))
    assert {r.id for r, _ in rows} == {first.id, last.id} and total == 2
    assert reports.queue(s, Filters(from_day="2026-03-01", to_day="2026-03-01"))[1] == 1


def test_day_filters_accept_a_full_timestamp(env):
    s, reports, _, _ = env
    add(s, created_at=datetime(2026, 3, 1, 12))
    assert reports.queue(s, Filters(from_day=" 2026-03-01T00:00:00Z", to_day="2026-03-01T23:00"))[1] == 1


@pytest.mark.parametrize("f", [
    Filters(from_day="2026-13-01"), Filters(to_day="yesterday"), Filters(from_day="2026-03-02", to_day="2026-03-01"),
    Filters(statuses=["open"]), Filters(target_types=["comment"]), Filters(priority_min=5, priority_max=4),
])
def test_bad_filters_are_400(env, f):
    s, reports, _, _ = env
    with pytest.raises(ReportError) as caught:
        reports.queue(s, f)
    assert caught.value.status == 400


def test_priority_filters_skip_reports_without_priority(env):
    s, reports, _, _ = env
    now = utcnow()
    add(s, created_at=now)
    add(s, created_at=now, priority=3)
    add(s, created_at=now, priority=7)
    assert reports.queue(s, Filters(priority_min=3))[1] == 2
    assert reports.queue(s, Filters(priority_max=3))[1] == 1
    assert reports.queue(s, Filters(priority_min=3, priority_max=3))[1] == 1


def test_status_reason_and_type_filters_combine(env):
    s, reports, _, _ = env
    now = utcnow()
    add(s, created_at=now, status="new", reason="spam")
    add(s, created_at=now, status="resolved", reason="spam")
    add(s, created_at=now, status="resolved", reason="other")
    add(s, created_at=now, status="resolved", reason="spam", target_type="user", target_id=2)
    f = Filters(statuses=["resolved", "dismissed"], reasons=["spam"], target_types=["card"])
    assert reports.queue(s, f)[1] == 1
    assert reports.queue(s, Filters(statuses=["new", "resolved"]))[1] == 4


def test_labels_of_deleted_users_and_types_without_label(env):
    s, reports, _, _ = env
    add(s, created_at=utcnow(), target_type="user", target_id=77)
    unlabeled = Reports(Report, [Target("card", card_owner), user_target(User)])
    add(s, created_at=utcnow(), target_type="card", target_id=10)
    labels = sorted(label for _, label in unlabeled.queue(s, Filters())[0])
    assert labels == ["card 10 (deleted)", "user 77 (deleted)"]


def test_per_day_counts(env):
    s, reports, _, _ = env
    add(s, created_at=datetime(2026, 3, 1, 23, 59))
    add(s, created_at=datetime(2026, 3, 2, 0, 0))
    add(s, created_at=datetime(2026, 3, 2, 12, 0))
    assert reports.per_day(s, Filters(from_day="2026-03-01", to_day="2026-03-03")) == [
        ("2026-03-01", 1), ("2026-03-02", 2)]


def test_dimensions(env):
    s, reports, _, _ = env
    add(s, created_at=utcnow(), reason="legacy_reason")
    dims = reports.dimensions(s)
    assert dims["statuses"] == list(STATUSES) and dims["target_types"] == ["card", "user"]
    assert "legacy_reason" in dims["reason_codes"] and "spam" in dims["reason_codes"]
    assert dims["reason_codes"] == sorted(dims["reason_codes"])


def test_default_window_includes_reports_just_made_on_a_server_behind_utc(env, monkeypatch):
    s, reports, _, _ = env

    class BehindUtc(date):
        @classmethod
        def today(cls):
            return (datetime.now(timezone.utc) - timedelta(days=1)).date()

    monkeypatch.setattr(reports_module, "date", BehindUtc)
    row = file(reports, s)
    assert [r.id for r, _ in reports.queue(s, Filters())[0]] == [row.id]


# --- update ---------------------------------------------------------------------------------------


def test_update_needs_something(env):
    s, reports, _, _ = env
    with pytest.raises(ReportError):
        reports.update(s, file(reports, s).id)


def test_update_missing_report_is_none(env):
    s, reports, _, _ = env
    assert reports.update(s, 999, status="resolved") is None


def test_update_priority_zero_and_negative(env):
    s, reports, _, _ = env
    row = file(reports, s)
    assert reports.update(s, row.id, priority=0).priority == 0
    assert reports.update(s, row.id, priority=-1).priority == -1


def test_update_status_only_keeps_priority(env):
    s, reports, _, _ = env
    row = file(reports, s)
    reports.update(s, row.id, priority=4)
    assert reports.update(s, row.id, status="in_review").priority == 4


# --- account deletion -----------------------------------------------------------------------------


def test_delete_for_user_by_about_and_owned(env):
    s, reports, _, _ = env
    by = file(reports, s, reporter=3, target_type="card", target_id=11)  # about ann's card, owned by ann
    about = file(reports, s, reporter=3, target_type="user", target_id=1)
    mine = file(reports, s, reporter=1, target_type="card", target_id=10)
    keep = file(reports, s, reporter=3, target_type="card", target_id=10)
    keep_other = file(reports, s, reporter=2, target_type="card", target_id=2)  # by bob, owned by cid
    gone = {by.id, about.id, mine.id}
    kept = {keep.id, keep_other.id}
    reports.delete_for_user(s, 1)
    s.commit()
    left = set(s.execute(select(Report.id)).scalars())
    assert left == kept and not gone & left


def test_delete_for_user_does_not_match_a_card_with_the_users_id(env):
    s, reports, _, _ = env
    row = file(reports, s, reporter=1, target_type="card", target_id=2)  # card 2 belongs to user 3
    reports.delete_for_user(s, 2)
    s.commit()
    assert s.get(Report, row.id) is not None


def test_delete_for_user_does_not_commit(env):
    s, reports, _, engine = env
    file(reports, s, reporter=1)
    reports.delete_for_user(s, 1)
    s.rollback()
    assert count(s) == 1


# --- the routes -----------------------------------------------------------------------------------


class U:
    def __init__(self, uid, admin=False):
        self.id, self.is_admin = uid, admin


@pytest.fixture
def api(env):
    s, reports, store, engine = env

    def get_session():
        with Session(engine) as session:
            yield session

    def current_user(authorization: Optional[str] = Header(None)):
        if not authorization:
            raise HTTPException(status_code=401, detail="Not authenticated")
        return U(int(authorization))

    def admin_user(authorization: Optional[str] = Header(None)):
        user = current_user(authorization)
        if user.id != 1:
            raise HTTPException(status_code=403, detail="Admin only")
        return user

    app = FastAPI()
    app.include_router(user_router(reports, current_user=current_user, get_session=get_session), prefix="/r")
    app.include_router(admin_router(reports, admin_user=admin_user, get_session=get_session), prefix="/admin/r")
    return TestClient(app), s, reports


def as_user(uid):
    return {"Authorization": str(uid)}


def post(client, uid=3, files=None, **data):
    data.setdefault("target_type", "card")
    data.setdefault("target_id", "10")
    data.setdefault("reason_code", "spam")
    return client.post("/r", data=data, files=files, headers=as_user(uid))


def test_route_error_shapes(api):
    client, _, _ = api
    assert post(client).status_code == 201
    dup = post(client)
    assert dup.status_code == 409 and dup.json() == {"detail": "A report for this content is already being reviewed."}
    missing = post(client, target_id="99")
    assert missing.status_code == 404 and missing.json() == {"detail": "card not found"}
    me = post(client, target_type="user", target_id="3")
    assert me.status_code == 400 and me.json() == {"detail": "cannot report yourself"}
    assert post(client, target_id="abc").json() == {"detail": "invalid target_id"}
    assert post(client, side="x").json() == {"detail": "invalid side"}
    assert post(client, reason_code="rude", target_id="11").status_code == 400


def test_route_screenshot_garbage_is_400(api):
    client, _, _ = api
    r = post(client, files={"screenshot": ("s.png", b"nope", "image/png")})
    assert r.status_code == 400 and r.json()["detail"].startswith("Invalid image file")


def test_routes_need_a_user(api):
    client, _, _ = api
    assert client.post("/r", data={"target_type": "card", "target_id": "10", "reason_code": "spam"}).status_code == 401
    assert client.get("/r/me", params={"target_type": "card", "target_id": 10}).status_code == 401
    assert client.delete("/r/me", params={"report_id": 1}).status_code == 401
    assert client.get("/r/me/screenshot", params={"report_id": 1}).status_code == 401


def test_me_shows_only_your_own_report_without_admin_fields(api):
    client, _, _ = api
    rid = post(client, uid=3).json()["id"]
    params = {"target_type": "card", "target_id": 10}
    mine = client.get("/r/me", params=params, headers=as_user(3)).json()
    assert set(mine) == {"id", "target_type", "target_id", "status", "reason_code", "reason_text", "created_at",
                         "has_screenshot"}
    assert mine["id"] == rid and mine["has_screenshot"] is False
    assert client.get("/r/me", params=params, headers=as_user(2)).json() is None  # the card's owner


@pytest.mark.parametrize("params, detail", [
    ({"target_id": 10}, "target_type is required"),
    ({"target_type": "card"}, "target_id is required"),
    ({"target_type": "card", "target_id": "x"}, "invalid target_id"),
    ({"target_type": "nope", "target_id": 1}, "invalid target_type"),
])
def test_me_needs_a_valid_target(api, params, detail):
    client, _, _ = api
    r = client.get("/r/me", params=params, headers=as_user(3))
    assert r.status_code == 400 and r.json()["detail"].startswith(detail)


def test_screenshot_routes_permissions(api):
    client, _, _ = api
    rid = post(client, uid=3, files={"screenshot": ("s.jpg", image(), "image/jpeg")}).json()["id"]
    assert client.get("/r/me/screenshot", params={"report_id": rid}, headers=as_user(3)).status_code == 200
    other = client.get("/r/me/screenshot", params={"report_id": rid}, headers=as_user(2))
    assert other.status_code == 404 and other.json() == {"detail": "Screenshot not found"}
    assert client.get(f"/admin/r/{rid}/screenshot", headers=as_user(1)).headers["content-type"] == "image/png"
    assert client.get(f"/admin/r/{rid}/screenshot", headers=as_user(2)).status_code == 403
    assert client.get("/admin/r/999/screenshot", headers=as_user(1)).status_code == 404
    assert client.get("/r/me/screenshot", params={"report_id": 0}, headers=as_user(3)).status_code == 422


def test_withdraw_route(api):
    client, _, reports = api
    rid = post(client, uid=3).json()["id"]
    assert client.delete("/r/me", params={"report_id": rid}, headers=as_user(2)).status_code == 404
    r = client.delete("/r/me", params={"report_id": rid}, headers=as_user(3))
    assert r.status_code == 204 and r.content == b""
    assert client.delete("/r/me", params={"report_id": rid}, headers=as_user(3)).status_code == 404
    assert post(client, uid=3).status_code == 201  # may report again


def test_withdraw_route_after_review_started_is_400(api):
    client, _, _ = api
    rid = post(client, uid=3).json()["id"]
    client.patch(f"/admin/r/{rid}", json={"status": "in_review"}, headers=as_user(1))
    r = client.delete("/r/me", params={"report_id": rid}, headers=as_user(3))
    assert r.status_code == 400 and "new" in r.json()["detail"]


@pytest.mark.parametrize("method, path", [
    ("get", "/admin/r"), ("get", "/admin/r/over-time"), ("get", "/admin/r/dimensions"),
    ("get", "/admin/r/1/screenshot"), ("patch", "/admin/r/1"),
])
def test_admin_routes_refuse_non_admins(api, method, path):
    client, _, _ = api
    post(client, uid=3)
    kwargs = {"json": {"status": "dismissed"}} if method == "patch" else {}
    assert getattr(client, method)(path, headers=as_user(3), **kwargs).status_code == 403
    assert getattr(client, method)(path, **kwargs).status_code == 401


def test_reporter_cannot_change_status_through_admin_route(api):
    client, s, _ = api
    rid = post(client, uid=3).json()["id"]
    client.patch(f"/admin/r/{rid}", json={"status": "resolved"}, headers=as_user(3))
    s.expire_all()
    assert s.get(Report, rid).status == "new"


def test_admin_patch_answers(api):
    client, _, _ = api
    rid = post(client, uid=3).json()["id"]
    admin = as_user(1)
    assert client.patch(f"/admin/r/{rid}", json={}, headers=admin).status_code == 400
    assert client.patch("/admin/r/999", json={"status": "resolved"}, headers=admin).status_code == 404
    assert client.patch(f"/admin/r/{rid}", json={"priority": "high"}, headers=admin).status_code == 422
    assert client.patch(f"/admin/r/{rid}", json={"priority": 3}, headers=admin).json() == {
        "id": rid, "status": "new", "priority": 3}


def test_admin_list_items_and_bounds(api):
    client, _, _ = api
    post(client, uid=3)
    admin = as_user(1)
    body = client.get("/admin/r", headers=admin).json()
    assert body["total"] == 1
    item = body["items"][0]
    assert (item["reported_by_user_id"], item["owned_by_user_id"], item["target_label"]) == (3, 2, "tree")
    assert item["extra"] == {"side": None}
    assert client.get("/admin/r", params={"limit": 0}, headers=admin).status_code == 422
    assert client.get("/admin/r", params={"limit": 201}, headers=admin).status_code == 422
    assert client.get("/admin/r", params={"skip": -1}, headers=admin).status_code == 422
    assert client.get("/admin/r", params={"limit": 200}, headers=admin).status_code == 200


def test_admin_filters_are_repeatable_and_checked(api):
    client, _, _ = api
    post(client, uid=3)
    post(client, uid=3, target_type="user", target_id="2")
    admin = as_user(1)
    assert client.get("/admin/r", params=[("target_type", "card"), ("target_type", "user")],
                      headers=admin).json()["total"] == 2
    bad = client.get("/admin/r", params={"status": "open"}, headers=admin)
    assert bad.status_code == 400 and bad.json()["detail"].startswith("invalid status")
    assert client.get("/admin/r/over-time", params={"from": "2026-01-02", "to": "2026-01-01"},
                      headers=admin).status_code == 400
    assert client.get("/admin/r", params={"from": "01/02/2026"}, headers=admin).status_code == 400


# --- a report's screenshot goes with the report ------------------------------------------------


def test_withdrawing_deletes_the_screenshot(env):
    s, reports, store, _ = env
    row = file(reports, s, screenshot=image())
    assert list(store.objects) == [row.image_url]
    assert reports.cancel(s, row.id, reporter_id=1)
    assert store.objects == {}


def test_account_deletion_deletes_screenshots_once_committed(env):
    s, reports, store, _ = env
    by = file(reports, s, screenshot=image())                                # by user 1
    about = file(reports, s, reporter=3, target_type="user", target_id=1, screenshot=image())
    other = file(reports, s, reporter=3, target_id=10, screenshot=image())  # neither by nor about 1
    kept, gone = other.image_url, {by.image_url, about.image_url}
    reports.delete_for_user(s, 1)
    assert len(store.objects) == 3  # nothing gone before the deletion is committed
    s.commit()
    assert set(store.objects) == {kept}
    assert not gone & set(store.objects)


def test_rolled_back_account_deletion_keeps_the_screenshots(env):
    s, reports, store, _ = env
    file(reports, s, screenshot=image())
    reports.delete_for_user(s, 1)
    s.rollback()
    s.commit()  # a later commit on the same session deletes nothing either
    assert len(store.objects) == 1
    assert count(s) == 1


def test_a_store_without_delete_still_withdraws(env):
    s, _, _, _ = env

    class OldStore(MemoryStore):
        delete = None

    old = OldStore()
    reports = Reports(Report, [user_target(User)], screenshots=Screenshots(old))
    row = reports.create(s, reporter_id=1, target_type="user", target_id=2, reason_code="spam", screenshot=image())
    assert reports.cancel(s, row.id, reporter_id=1)
    assert count(s) == 0


def test_a_failing_store_does_not_fail_the_withdrawal(env):
    s, reports, store, _ = env
    row = file(reports, s, screenshot=image())

    def broken(key):
        raise RuntimeError("R2 is down")

    store.delete = broken
    assert reports.cancel(s, row.id, reporter_id=1)
    assert count(s) == 0
