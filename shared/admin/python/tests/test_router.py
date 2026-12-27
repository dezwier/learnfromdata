import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from lfd_admin import AdminApp, admin_router
from lfd_jobs import JobDef
from lfd_jobs.queue import JobQueue
from lfd_jobs.runlog import SqlRunLog
from sqlalchemy import Boolean, Date, DateTime, String, Uuid, create_engine, func, select, update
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


def test_the_key_is_enough_when_the_app_has_no_account_for_the_gateway_user():
    client, _ = client_for(gateway_user_email="nobody@example.com")
    assert client.get("/admin/lfd/users").status_code == 200
    client, _ = client_for(gateway_user_email="")
    assert client.get("/admin/lfd/users").status_code == 200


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
    assert body == {"queue": None, "failed": [], "scheduled": None, "figures": [], "editable": False}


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


# ---- apps with UUID ids, another "created" column and no admin flag (Cycle Travels)

class Profile(Base):
    __tablename__ = "profiles"
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    email: Mapped[str] = mapped_column(String)
    full_name: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    joined_since: Mapped[date] = mapped_column(Date)


def test_uuid_ids_created_field_and_no_admin_flag():
    engine = make_engine()
    Base.metadata.create_all(engine)
    a, b = uuid.uuid4(), uuid.uuid4()
    with Session(engine) as s:
        s.add_all([Profile(id=a, email=ADMIN, full_name="Me", joined_since=date.today() - timedelta(days=3)),
                   Profile(id=b, email="rider@example.com", full_name="Rider", joined_since=date.today())])
        s.commit()
    deleted = []

    def get_session():
        with Session(engine) as s:
            yield s

    def delete_user(session, user_id):
        deleted.append(user_id)

    app = FastAPI()
    app.include_router(admin_router(AdminApp(
        session=get_session, user_model=Profile, name_fields=("full_name",), delete_user=delete_user,
        gateway_key=KEY, gateway_user_email=ADMIN, created_field="joined_since", admin_field=None,
    )), prefix="/admin/lfd")
    client = TestClient(app, headers={"X-Admin-Gateway-Key": KEY})
    body = client.get("/admin/lfd/users").json()
    assert body["has_admin"] is False and body["total"] == 2
    assert [u["id"] for u in body["items"]] == [str(b), str(a)]  # newest first, ids as strings
    assert body["items"][0]["created_at"].startswith(date.today().isoformat())
    over = client.get("/admin/lfd/users/over-time?days=30").json()
    assert over["buckets"][-1]["count"] == 1 and over["before"] == 0
    assert client.patch(f"/admin/lfd/users/{b}", json={"is_admin": True}).status_code == 400
    assert client.delete(f"/admin/lfd/users/{a}").status_code == 400  # yourself
    assert client.delete(f"/admin/lfd/users/{b}").status_code == 204 and deleted == [b]
    assert client.delete("/admin/lfd/users/not-a-uuid").status_code == 404


# ---- editable scheduled jobs

def test_scheduled_jobs_can_be_edited_and_reset(tmp_path):
    from lfd_jobs import load_jobs
    from lfd_jobs.settings import SqlCronSettings, cron_settings_table
    from sqlalchemy import MetaData

    engine = make_engine()
    cron_settings_table(MetaData()).create(engine)
    yaml = tmp_path / "crons.yaml"
    yaml.write_text("jobs:\n  - id: trophies\n    schedule: '15 0 * * *'\n    params: {max: 10}\n")
    settings = SqlCronSettings(engine)
    client, _ = client_for(
        engine=engine,
        scheduled=lambda: load_jobs(yaml, overlay=settings.overlay, env={}),
        cron_defaults=lambda: load_jobs(yaml, env={}),
        cron_settings=settings,
        param_options=lambda: {"trophies": {"topics": [{"value": "A1.1", "label": "A1.1"}]}},
    )
    body = client.get("/admin/lfd/ops").json()
    assert body["editable"] is True
    job = body["scheduled"][0]
    assert job["custom"] is False and job["params"] == {"max": 10}
    assert job["options"] == {"topics": [{"value": "A1.1", "label": "A1.1"}]}
    assert job["default"] == {"enabled": True, "schedule": "15 0 * * *", "params": {"max": 10}}

    r = client.put("/admin/lfd/ops/scheduled/trophies", json={"enabled": False, "schedule": " */30  * * * * ", "params": {"max": 5}})
    assert r.status_code == 200 and r.json()["custom"] is True
    job = client.get("/admin/lfd/ops").json()["scheduled"][0]
    assert (job["enabled"], job["schedule"], job["params"], job["custom"]) == (False, "*/30 * * * *", {"max": 5}, True)

    assert client.put("/admin/lfd/ops/scheduled/trophies", json={"enabled": True, "schedule": "99 * * * *"}).status_code == 422
    assert client.put("/admin/lfd/ops/scheduled/trophies", json={"enabled": True, "schedule": "* *"}).status_code == 422
    assert client.put("/admin/lfd/ops/scheduled/nope", json={"enabled": True, "schedule": "* * * * *"}).status_code == 404

    # Saving the defaults again is the same as a reset.
    client.put("/admin/lfd/ops/scheduled/trophies", json={"enabled": True, "schedule": "15 0 * * *", "params": {"max": 10}})
    assert settings.overlay() == {}
    client.put("/admin/lfd/ops/scheduled/trophies", json={"enabled": False, "schedule": "15 0 * * *", "params": {"max": 10}})
    assert client.delete("/admin/lfd/ops/scheduled/trophies").status_code == 204
    assert client.get("/admin/lfd/ops").json()["scheduled"][0]["custom"] is False


def test_scheduled_jobs_are_read_only_without_settings():
    client, _ = client_for(scheduled=lambda: [JobDef("a", "* * * * *")])
    assert client.get("/admin/lfd/ops").json()["editable"] is False
    assert client.put("/admin/lfd/ops/scheduled/a", json={"enabled": True, "schedule": "* * * * *"}).status_code == 404


def test_config_lists_changes_and_records_who():
    from lfd_config import Config, Setting, min_app_version

    engine = make_engine()
    config = Config(engine, [min_app_version(), Setting("limit", "Limit", "int", default=5, min=0)])
    config.create()
    client, _ = client_for(engine=engine, config=config)
    assert [i["key"] for i in client.get("/admin/lfd/config").json()["items"]] == ["min_app_version", "limit"]
    bad = client.patch("/admin/lfd/config", json={"updates": {"limit": -1}})
    assert bad.status_code == 422 and "Limit" in bad.json()["detail"]
    body = client.patch("/admin/lfd/config", json={"updates": {"limit": 8, "min_app_version": "1.2.0"}}).json()
    limit = next(i for i in body["items"] if i["key"] == "limit")
    assert limit["value"] == 8 and limit["custom"] and limit["updated_by"] == ADMIN
    history = client.get("/admin/lfd/config/history", params={"key": "limit"}).json()["items"]
    assert [(h["value"], h["changed_by"]) for h in history] == [(8, ADMIN)]


def test_config_is_a_404_without_settings():
    client, _ = client_for()
    assert client.get("/admin/lfd/config").status_code == 404


def test_analytics_figures():
    from datetime import date, datetime, timezone

    from lfd_analytics import Analytics

    engine = make_engine()
    analytics = Analytics(engine, today=lambda: date(2026, 12, 9))
    analytics.create()
    with engine.begin() as conn:
        conn.execute(analytics.table.insert(), [
            {"who": "1", "name": "app_open", "at": datetime(2026, 12, 9, 10, tzinfo=timezone.utc)},
            {"who": "i:x", "name": "lesson_done", "at": datetime(2026, 12, 8, 10, tzinfo=timezone.utc)},
        ])
    client, _ = client_for(engine=engine, analytics=analytics)
    active = client.get("/admin/lfd/analytics/active", params={"days": 30}).json()
    assert (active["dau"], active["wau"], len(active["buckets"])) == (1, 2, 30)
    assert client.get("/admin/lfd/analytics/active", params={"days": 30, "signed_in": True}).json()["wau"] == 1
    assert client.get("/admin/lfd/analytics/active", params={"days": 12}).status_code == 422
    assert len(client.get("/admin/lfd/analytics/retention", params={"weeks": 4}).json()["cohorts"]) == 4
    names = [i["name"] for i in client.get("/admin/lfd/analytics/events").json()["items"]]
    assert sorted(names) == ["app_open", "lesson_done"]


def test_users_overview_and_the_users_in_it():
    from lfd_analytics import Analytics

    engine = make_engine()
    analytics = Analytics(engine)
    analytics.create()
    now = datetime.now(timezone.utc)
    with engine.begin() as conn:
        conn.execute(analytics.table.insert(), [
            {"who": "2", "name": "app_open", "at": now},
            {"who": "2", "name": "lesson_done", "at": now},
            {"who": "i:x", "name": "app_open", "at": now},
            {"who": "1", "name": "app_open", "at": now - timedelta(days=3)},
            {"who": "99", "name": "app_open", "at": now},  # no such user: not in the table
        ])

    def activity(session, start, end, bucket):
        # User 3 learned five cards two days ago, user 2 one card now: one row per user and bucket.
        day = bucket(User.created_at)
        rows = session.execute(
            select(User.id, day, func.count()).where(User.id.in_([2, 3]), User.created_at >= start).group_by(User.id, day)
        ).all()
        return {"Cards learned": [(uid, b, 5 if uid == 3 else 1) for uid, b, _n in rows]}

    client, _ = client_for(engine=engine, analytics=analytics, user_activity=activity)
    week = client.get("/admin/lfd/users/overview", params={"period": "7"}).json()
    assert week["unit"] == "day" and len(week["labels"]) == 7 and week["has_analytics"] is True
    lines = {s["key"]: s for s in week["series"]}
    assert list(lines) == ["users", "active", "signed_in", "new", "Cards learned"]
    assert lines["users"]["total"] == 4 and lines["users"]["data"][0] == 1 and lines["users"]["data"][-1] == 4
    assert (lines["active"]["total"], lines["signed_in"]["total"], lines["new"]["total"]) == (4, 3, 3)
    assert lines["active"]["data"][-1] == 3 and lines["signed_in"]["data"][-1] == 2
    assert lines["Cards learned"]["total"] == 6 and lines["Cards learned"]["axis"] == "count"

    today = client.get("/admin/lfd/users/overview", params={"period": "today"}).json()
    assert today["unit"] == "hour" and len(today["labels"]) == now.hour + 1
    assert {s["key"]: s["total"] for s in today["series"]}["new"] == 1
    assert client.get("/admin/lfd/users/overview", params={"period": "12"}).status_code == 422

    people = client.get("/admin/lfd/users/active", params={"period": "7"}).json()
    assert people["total"] == 4 and people["labels"] == ["Cards learned"]
    by_id = {u["id"]: u for u in people["items"]}
    assert (by_id[2]["events"], by_id[2]["active_days"], by_id[2]["new"]) == (2, 1, True)
    assert by_id[2]["activity"] == {"Cards learned": 1} and by_id[1]["new"] is False
    assert by_id[3]["events"] == 0 and by_id[3]["last_active"][:10] == (now - timedelta(days=2)).date().isoformat()
    # The latest first; user 1 was last seen three days ago.
    assert people["items"][-1]["id"] == 1
    top = client.get("/admin/lfd/users/active", params={"period": "7", "sort": "Cards learned", "limit": 1}).json()
    assert [u["id"] for u in top["items"]] == [3] and top["total"] == 4
    second = client.get("/admin/lfd/users/active", params={"period": "7", "sort": "Cards learned", "limit": 1, "skip": 1}).json()
    assert [u["id"] for u in second["items"]] == [2]
    oldest = client.get("/admin/lfd/users/active", params={"period": "7", "sort": "created_at", "dir": "asc"}).json()
    assert oldest["items"][0]["id"] == 1
    assert [u["id"] for u in client.get("/admin/lfd/users/active", params={"period": "today"}).json()["items"]][:1] != [1]
    assert client.get("/admin/lfd/users/active", params={"sort": "nope"}).status_code == 400


def test_users_overview_without_analytics_or_own_figures():
    client, _ = client_for()
    body = client.get("/admin/lfd/users/overview", params={"period": "30"}).json()
    assert [s["key"] for s in body["series"]] == ["users", "new"] and body["has_analytics"] is False
    people = client.get("/admin/lfd/users/active", params={"period": "30"}).json()
    assert sorted(u["id"] for u in people["items"]) == [2, 3, 4] and people["items"][0]["events"] is None


def test_analytics_is_a_404_without_it():
    client, _ = client_for()
    assert client.get("/admin/lfd/analytics/active").status_code == 404


def test_scheduled_generation_model_is_one_allowed_choice(tmp_path):
    from lfd_jobs import load_jobs
    from lfd_jobs.settings import SqlCronSettings, cron_settings_table
    from sqlalchemy import MetaData

    engine = make_engine()
    cron_settings_table(MetaData()).create(engine)
    yaml = tmp_path / "crons.yaml"
    yaml.write_text("jobs:\n  - id: cards\n    schedule: '15 0 * * *'\n    params: {generation_model: null}\n")
    settings = SqlCronSettings(engine)
    client, _ = client_for(
        engine=engine,
        scheduled=lambda: load_jobs(yaml, overlay=settings.overlay, env={}),
        cron_defaults=lambda: load_jobs(yaml, env={}),
        cron_settings=settings,
        param_options=lambda: {"cards": {"generation_model": [{"value": "luna", "label": "Luna"}]}},
    )

    def save(model):
        return client.put("/admin/lfd/ops/scheduled/cards", json={
            "enabled": True, "schedule": "15 0 * * *", "params": {"generation_model": model},
        })

    assert save("luna").status_code == 200
    assert save(["luna"]).status_code == 422
    assert save("unknown").status_code == 422
    assert client.get("/admin/lfd/ops").json()["scheduled"][0]["params"]["generation_model"] == "luna"
    assert save(None).status_code == 200
    assert settings.overlay() == {}


def test_the_apps_user_filters():
    client, _ = client_for(
        user_filters={"Language": "lang"},
        user_filter_names=lambda session: {"nl": "Dutch", "fr": "French"},
    )
    body = client.get("/admin/lfd/users").json()
    assert body["filters"] == [{"label": "Language", "options": [
        {"value": "de", "label": "de", "count": 1},
        {"value": "nl", "label": "Dutch", "count": 1},
        {"value": "fr", "label": "French", "count": 1},
    ]}]
    french = client.get("/admin/lfd/users", params={"filter": ["Language=fr"]}).json()
    assert [u["id"] for u in french["items"]] == [2] and french["total"] == 1
    assert len(french["filters"][0]["options"]) == 3  # the options stay those of all users
    assert client.get("/admin/lfd/users", params={"filter": ["Language="]}).json()["total"] == 4
    assert client.get("/admin/lfd/users", params={"filter": ["Password=x"]}).status_code == 400
    assert client_for()[0].get("/admin/lfd/users").json()["filters"] == []
