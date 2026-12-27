from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient
from lfd_analytics import Analytics, AnalyticsError, events_router
from sqlalchemy import create_engine, func, select
from sqlalchemy.pool import StaticPool

TODAY = date(2026, 12, 9)  # a Wednesday


def make():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    a = Analytics(engine, today=lambda: TODAY)
    a.create()
    return a


def at(day: date, hour: int = 12) -> datetime:
    return datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc)


def put(a, who, day, name="app_open"):
    # Straight into the table: record() moves old timestamps to now.
    with a.engine.begin() as conn:
        conn.execute(a.table.insert(), {"who": who, "name": name, "at": at(day)})


def count(a):
    with a.engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(a.table)).scalar()


def test_names_and_props_are_checked_and_a_bad_batch_saves_nothing():
    a = make()
    for name in ("App Open", "", "1st", "x" * 49, None):
        with pytest.raises(AnalyticsError):
            a.clean(name)
    with pytest.raises(AnalyticsError):
        a.clean("ok", {"nested": {"a": 1}})
    with pytest.raises(AnalyticsError):
        a.clean("ok", {"big": "x" * 2000})
    assert a.clean("lesson_done", {"level": 3, "ok": True}) == ("lesson_done", '{"level":3,"ok":true}')
    with pytest.raises(AnalyticsError):
        a.record("1", [{"name": "good"}, {"name": "Bad"}])
    assert count(a) == 0


def test_timestamps_from_the_future_or_long_ago_become_now():
    a = make()
    now = datetime.now(timezone.utc)
    a.record("1", [{"name": "a", "at": now + timedelta(days=2)}, {"name": "b", "at": now - timedelta(days=30)}])
    with a.engine.connect() as conn:
        for (stamp,) in conn.execute(select(a.table.c.at)):
            stamp = stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
            assert abs((stamp - now).total_seconds()) < 60


def test_active_users_per_day_and_dau_wau_mau():
    a = make()
    for who, days_ago in [("1", 0), ("1", 0), ("2", 0), ("3", 3), ("4", 20), ("i:x", 0), ("5", 40)]:
        put(a, who, TODAY - timedelta(days=days_ago))
    out = a.active(days=30)
    assert len(out["buckets"]) == 30 and out["buckets"][-1] == {"date": "2026-12-09", "users": 3}
    assert (out["dau"], out["wau"], out["mau"]) == (3, 4, 5)
    assert a.active(days=30, signed_in_only=True)["dau"] == 2


def test_people_per_day_or_hour_and_who_they_are():
    a = make()
    yesterday = TODAY - timedelta(days=1)
    for who, day in [("1", TODAY), ("1", TODAY), ("2", yesterday), ("i:x", TODAY), ("3", TODAY - timedelta(days=9))]:
        put(a, who, day)
    with a.engine.begin() as conn:
        conn.execute(a.table.insert(), {"who": "1", "name": "lesson_done", "at": at(TODAY, 15)})
    week = a.activity(at(TODAY - timedelta(days=6), 0), at(TODAY + timedelta(days=1), 0))
    assert week["people"] == {"2026-12-09": 2, "2026-12-08": 1}
    assert week["signed_in"] == {"2026-12-09": 1, "2026-12-08": 1}
    assert (week["total_people"], week["total_signed_in"]) == (3, 2)
    today = a.activity(at(TODAY, 0), at(TODAY + timedelta(days=1), 0), "hour")
    assert today["people"] == {"2026-12-09T12": 2, "2026-12-09T15": 1} and today["total_people"] == 2
    people = a.people(at(TODAY - timedelta(days=6), 0), at(TODAY + timedelta(days=1), 0))
    assert set(people) == {"1", "2"}
    assert (people["1"]["events"], people["1"]["days"], people["1"]["last"]) == (3, 1, at(TODAY, 15))


def test_weekly_retention_cohorts():
    a = make()
    monday = date(2026, 12, 7)
    two_ago, one_ago = monday - timedelta(weeks=2), monday - timedelta(weeks=1)
    # Two people start two weeks ago; one comes back the next week, both this week.
    put(a, "1", two_ago)
    put(a, "2", two_ago + timedelta(days=1))
    put(a, "1", one_ago + timedelta(days=2))
    put(a, "1", monday)
    put(a, "2", monday + timedelta(days=1))
    # Someone new last week, not back.
    put(a, "3", one_ago)
    cohorts = a.retention(weeks=3)["cohorts"]
    assert [c["week"] for c in cohorts] == ["2026-11-23", "2026-11-30", "2026-12-07"]
    assert cohorts[0]["size"] == 2 and cohorts[0]["shares"] == [1.0, 0.5, 1.0]
    assert cohorts[1]["size"] == 1 and cohorts[1]["shares"] == [1.0, 0.0]
    assert cohorts[2]["size"] == 0 and cohorts[2]["shares"] == [None] and cohorts[2]["complete"] is False


def test_events_compare_with_the_period_before():
    a = make()
    put(a, "1", TODAY, "lesson_done")
    put(a, "1", TODAY, "lesson_done")
    put(a, "2", TODAY - timedelta(days=2), "lesson_done")
    put(a, "1", TODAY - timedelta(days=9), "lesson_done")
    put(a, "3", TODAY - timedelta(days=10), "share")
    items = {i["name"]: i for i in a.events(days=7)["items"]}
    assert items["lesson_done"] == {"name": "lesson_done", "count": 3, "users": 2, "prev_count": 1, "prev_users": 1}
    assert items["share"]["count"] == 0 and items["share"]["prev_count"] == 1


def test_forget():
    a = make()
    a.track(7, "purchase", {"product": "premium_year"})
    put(a, "8", date(2024, 1, 1))
    assert a.forget(7) == 1 and count(a) == 1


def test_endpoint_uses_the_user_else_the_install():
    a = make()

    def user_id(authorization: str | None = Header(default=None)):
        return authorization.removeprefix("Bearer ") if authorization else None

    app = FastAPI()
    app.include_router(events_router(a, user_id=user_id), prefix="/api/v1")
    client = TestClient(app)
    body = {"events": [{"name": "app_open"}], "install_id": "abc", "platform": "ios", "app_version": "1.2.0"}
    assert client.post("/api/v1/analytics/events", json=body).json() == {"saved": 1}
    assert client.post("/api/v1/analytics/events", json=body, headers={"Authorization": "Bearer 42"}).status_code == 200
    with a.engine.connect() as conn:
        assert sorted(w for (w,) in conn.execute(select(a.table.c.who))) == ["42", "i:abc"]
    assert client.post("/api/v1/analytics/events", json={"events": [{"name": "x"}]}).status_code == 422
    assert client.post("/api/v1/analytics/events", json={**body, "events": [{"name": "Bad Name"}]}).status_code == 422
    assert client.post("/api/v1/analytics/events", json={**body, "events": [{"name": "a"}] * 51}).status_code == 422


def test_track_never_breaks_the_caller(tmp_path):
    a = Analytics(create_engine(f"sqlite:///{tmp_path}/none.db"))  # no table: the insert fails
    a.track(7, "lesson_done")  # logged, not raised
    with pytest.raises(AnalyticsError):
        a.track(7, "Bad Name")


# --- days are UTC days, whatever the database session's time zone ------------------------------


def test_days_are_grouped_in_utc_on_postgres_sql():
    """date(timestamptz) uses the session's time zone on Postgres; the day must be the UTC one."""
    from sqlalchemy import create_mock_engine

    engine = create_mock_engine("postgresql://", executor=lambda *a, **k: None)
    sql = str(Analytics(engine)._day_expr().compile(dialect=engine.dialect))
    assert sql.startswith("date(timezone(") and sql.endswith("lfd_events.at))")


@pytest.mark.skipif(not __import__("os").environ.get("TEST_DATABASE_URL"), reason="needs Postgres")
def test_an_evening_event_counts_on_its_utc_day_with_a_non_utc_session():
    import os

    url = os.environ["TEST_DATABASE_URL"].replace("postgres://", "postgresql://", 1)
    engine = create_engine(url, connect_args={"options": "-c timezone=Asia/Bangkok"})
    a = Analytics(engine, today=lambda: TODAY)
    a.table.drop(engine, checkfirst=True)
    a.create()
    try:
        with engine.begin() as conn:  # 20:00 UTC is already the next day in Bangkok
            conn.execute(a.table.insert(), {"who": "u:1", "name": "app_open", "at": at(TODAY, hour=20)})
        assert a.active(days=7)["dau"] == 1
    finally:
        a.table.drop(engine)
        engine.dispose()
