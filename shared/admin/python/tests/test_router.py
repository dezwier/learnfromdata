from datetime import datetime, timedelta, timezone
from typing import Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from lfd_admin import AdminApp, admin_router
from lfd_jobs import JobDef
from lfd_jobs.queue import JobQueue
from lfd_jobs.runlog import SqlRunLog
from sqlalchemy import Boolean, DateTime, String, create_engine, update
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool

KEY = "gateway-secret"
ADMIN = "boss@example.com"
NOW = datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "user"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String)
    username: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    full_name: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    lang: Mapped[Optional[str]] = mapped_column(String, nullable=True)


def make_engine():
    return create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)


def seed(engine):
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.add_all([
            User(id=1, email=ADMIN, username="boss", full_name="The Boss", is_admin=True, created_at=NOW - timedelta(days=40), lang="nl"),
            User(id=2, email="ann@example.com", username="ann", full_name="Ann Lee", created_at=NOW - timedelta(days=2), lang="fr"),
            User(id=3, email="bob_1@example.com", username="bob", full_name=None, created_at=NOW - timedelta(days=2), lang="de"),
            User(id=4, email="cleo@example.com", username="cleo%", full_name="Cleo", created_at=NOW, lang=None),
        ])
        s.commit()


def client_for(**overrides) -> tuple[TestClient, dict]:
    engine = overrides.pop("engine", None) or make_engine()
    seed(engine)
    deleted: list[int] = []

    def get_session():
        with Session(engine) as s:
            yield s

    def delete_user(session, user_id):
        deleted.append(user_id)
        session.delete(session.get(User, user_id))
        session.commit()

    app_config = dict(
        session=get_session,
        user_model=User,
        name_fields=("full_name", "username"),
        delete_user=delete_user,
        gateway_key=KEY,
        gateway_user_email=ADMIN,
    )
    app_config.update(overrides)
    app = FastAPI()
    app.include_router(admin_router(AdminApp(**app_config)), prefix="/admin/lfd")
    client = TestClient(app)
    client.headers["X-Admin-Gateway-Key"] = KEY
    return client, {"engine": engine, "deleted": deleted}


# ---- gateway

def test_no_gateway_key_is_refused():
    client, _ = client_for()
    del client.headers["X-Admin-Gateway-Key"]
    assert client.get("/admin/lfd/users").status_code == 401


def test_wrong_gateway_key_is_refused():
    client, _ = client_for()
    assert client.get("/admin/lfd/users", headers={"X-Admin-Gateway-Key": "nope"}).status_code == 401


def test_empty_gateway_key_disables_the_admin():
    client, _ = client_for(gateway_key="")
    assert client.get("/admin/lfd/users", headers={"X-Admin-Gateway-Key": ""}).status_code == 401


def test_gateway_user_must_be_an_admin():
    client, _ = client_for(gateway_user_email="ann@example.com")
    assert client.get("/admin/lfd/users").status_code == 401


# ---- users

def test_list_newest_first_with_total_and_names():
    client, _ = client_for()
    body = client.get("/admin/lfd/users").json()
    assert body["total"] == 4
    assert [u["id"] for u in body["items"]] == [4, 3, 2, 1]  # ties: newest id first
    first = body["items"][0]
    assert first["email"] == "cleo@example.com" and first["name"] == "Cleo"
    assert first["is_premium"] is None and first["columns"] == {}
    bob = next(u for u in body["items"] if u["id"] == 3)
    assert bob["name"] == "bob"  # falls back to the next name field


def test_search_matches_email_and_names_case_insensitively():
    client, _ = client_for()
    assert [u["id"] for u in client.get("/admin/lfd/users", params={"search": "LEE"}).json()["items"]] == [2]
    assert [u["id"] for u in client.get("/admin/lfd/users", params={"search": "ann@"}).json()["items"]] == [2]


def test_search_wildcards_match_literally():
    client, _ = client_for()
    assert [u["id"] for u in client.get("/admin/lfd/users", params={"search": "%"}).json()["items"]] == [4]
    assert [u["id"] for u in client.get("/admin/lfd/users", params={"search": "b_1"}).json()["items"]] == [3]


def test_sort_and_pages():
    client, _ = client_for()
    body = client.get("/admin/lfd/users", params={"sort": "email", "dir": "asc", "skip": 1, "limit": 2}).json()
    assert [u["email"] for u in body["items"]] == ["bob_1@example.com", ADMIN]
    assert body["total"] == 4
    assert client.get("/admin/lfd/users", params={"sort": "password"}).status_code == 422
    assert client.get("/admin/lfd/users", params={"limit": 500}).status_code == 422


def test_premium_and_app_columns():
    client, _ = client_for(
        premium_ids=lambda session, ids: {2},
        user_columns=lambda session, users: {u.id: {"Language": u.lang} for u in users},
    )
    body = client.get("/admin/lfd/users").json()
    assert body["columns"] == ["Language"]
    ann = next(u for u in body["items"] if u["id"] == 2)
    assert ann["is_premium"] is True and ann["columns"] == {"Language": "fr"}
    assert next(u for u in body["items"] if u["id"] == 1)["is_premium"] is False


def test_over_time_fills_every_day():
    client, _ = client_for()
    buckets = client.get("/admin/lfd/users/over-time", params={"days": 30}).json()["buckets"]
    assert len(buckets) == 30
    by_date = {b["date"]: b["count"] for b in buckets}
    assert by_date[NOW.date().isoformat()] == 1
    assert by_date[(NOW - timedelta(days=2)).date().isoformat()] == 2
    assert sum(by_date.values()) == 3  # the 40-day-old admin is outside the range
    body = client.get("/admin/lfd/users/over-time", params={"days": 30}).json()
    assert body["before"] == 1  # for the cumulative line: users who joined before the range
    assert client.get("/admin/lfd/users/over-time", params={"days": 7}).status_code == 422


def test_make_and_remove_admin():
    client, _ = client_for()
    assert client.patch("/admin/lfd/users/2", json={"is_admin": True}).json()["is_admin"] is True
    assert client.patch("/admin/lfd/users/2", json={"is_admin": False}).json()["is_admin"] is False
    assert client.patch("/admin/lfd/users/99", json={"is_admin": True}).status_code == 404


def test_cannot_remove_own_admin_or_delete_yourself():
    client, ctx = client_for()
    assert client.patch("/admin/lfd/users/1", json={"is_admin": False}).status_code == 400
    assert client.delete("/admin/lfd/users/1").status_code == 400
    assert ctx["deleted"] == []


def test_delete_uses_the_apps_account_deletion():
    client, ctx = client_for()
    assert client.delete("/admin/lfd/users/3").status_code == 204
    assert ctx["deleted"] == [3]
    assert client.get("/admin/lfd/users").json()["total"] == 3
    assert client.delete("/admin/lfd/users/99").status_code == 404


# ---- ops

def test_ops_without_jobs_is_empty_not_an_error():
    client, _ = client_for()
    body = client.get("/admin/lfd/ops").json()
    assert body == {"queue": None, "failed": [], "scheduled": None, "figures": []}


def test_ops_queue_failed_jobs_scheduled_runs_and_figures():
    engine = make_engine()
    jobs = JobQueue(engine)
    jobs.table.metadata.create_all(engine)
    a = jobs.enqueue("survey", {"site": 1}, subject="site:1")
    jobs.enqueue("survey", {"site": 2}, subject="site:2")
    with engine.begin() as c:
        c.execute(update(jobs.table).where(jobs.table.c.id == a).values(
            status="failed", error="boom", error_code="X", finished_at=datetime.now(timezone.utc)))
    log = SqlRunLog(engine)
    log.table.metadata.create_all(engine)
    run = log.start("trophies", datetime.now(timezone.utc) - timedelta(hours=1))
    log.finish(run, at=datetime.now(timezone.utc), exit_code=0, duration_s=3.5, summary="ok")
    log.finish(log.start("trophies", datetime.now(timezone.utc) - timedelta(days=9)),
               at=datetime.now(timezone.utc) - timedelta(days=9), exit_code=1, duration_s=1, summary=None)

    client, _ = client_for(
        engine=engine,
        jobs=jobs,
        scheduled=lambda: [JobDef("trophies", "15 0 * * *"), JobDef("cleanup", "0 3 * * *", enabled=False)],
        runs=log,
        ops_figures=lambda: [{"label": "DB pool", "value": "3/20", "hint": None}],
    )
    body = client.get("/admin/lfd/ops").json()
    assert body["queue"] == {"survey": {"failed": 1, "pending": 1}}
    assert [(f["kind"], f["subject"], f["error"], f["error_code"]) for f in body["failed"]] == [("survey", "site:1", "boom", "X")]
    trophies, cleanup = body["scheduled"]
    assert (trophies["id"], trophies["schedule"], trophies["enabled"]) == ("trophies", "15 0 * * *", True)
    assert trophies["last_run"]["exit_code"] == 0 and trophies["last_run"]["duration_s"] == 3.5
    assert len(trophies["runs"]) == 1  # the 9-day-old run is outside the week
    assert cleanup["enabled"] is False and cleanup["last_run"] is None and cleanup["runs"] == []
    assert body["figures"] == [{"label": "DB pool", "value": "3/20", "hint": None}]


def test_gateway_settings_can_be_read_per_request():
    settings = {"key": "", "email": ADMIN}
    client, _ = client_for(gateway_key=lambda: settings["key"], gateway_user_email=lambda: settings["email"])
    assert client.get("/admin/lfd/users").status_code == 401
    settings["key"] = KEY
    assert client.get("/admin/lfd/users").status_code == 200
