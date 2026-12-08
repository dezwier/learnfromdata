import threading
from datetime import datetime, timedelta, timezone

from lfd_jobs import JobDef, Scheduler, Sweep, run_worker
from lfd_jobs.runlog import SqlRunLog, advisory_lock, runs_table
from sqlalchemy import MetaData, create_engine


def test_sql_run_log_records_and_answers_last_start(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'j.db'}")
    runs_table(MetaData()).create(engine, checkfirst=True)
    log = SqlRunLog(engine, keep_days=30)
    s = Scheduler([JobDef("a", "* * * * *")], {"a": lambda p: 0}, log, summary=lambda: "made 3")
    assert s.run_due() == 0
    assert log.last_started("a") is not None and s.due() == []
    row = log.recent("a")[0]
    assert row["exit_code"] == 0 and row["summary"] == "made 3"
    old = datetime.now(timezone.utc) - timedelta(days=40)
    log.start("a", old)
    log.start("a", datetime.now(timezone.utc))  # prunes runs older than 30 days
    assert all(r["started_at"].replace(tzinfo=timezone.utc) > old for r in log.recent("a"))
    with advisory_lock(engine, "x") as got:
        assert got  # not Postgres: always allowed


def test_worker_priority_sweeps_and_error_resilience():
    seen = []
    queue = ["x", "y"]

    def first():
        if queue:
            seen.append(queue.pop(0))
            return True
        return False

    def second():
        seen.append("second")
        raise RuntimeError("boom")  # logged, worker keeps going

    sweep = Sweep(60, lambda: seen.append("sweep"))
    run_worker([first, second], sweeps=[sweep], idle_seconds=0, max_loops=4, clock=lambda: 1000.0)
    assert seen == ["sweep", "x", "y", "second", "second"]


def test_worker_stops_when_asked():
    stop = threading.Event()
    stop.set()
    run_worker([lambda: True], stop=stop, max_loops=10)  # returns at once


def test_cron_settings_overlay_the_yaml(tmp_path):
    from lfd_jobs import load_jobs
    from lfd_jobs.settings import SqlCronSettings, cron_settings_table

    engine = create_engine(f"sqlite:///{tmp_path / 's.db'}")
    yaml = tmp_path / "crons.yaml"
    yaml.write_text("jobs:\n  - id: a\n    schedule: '0 1 * * *'\n    params: {n: 1}\n  - id: b\n    schedule: '0 2 * * *'\n")
    settings = SqlCronSettings(engine)
    # No table yet: the YAML as is.
    assert [j.schedule for j in load_jobs(yaml, overlay=settings.overlay, env={})] == ["0 1 * * *", "0 2 * * *"]
    cron_settings_table(MetaData()).create(engine, checkfirst=True)
    settings.put("a", {"enabled": False, "schedule": "*/30 * * * *", "params": {"n": 5}})
    settings.put("a", {"enabled": False, "schedule": "*/15 * * * *", "params": {"n": 5}})  # update, not a second row
    a, b = load_jobs(yaml, overlay=settings.overlay, env={})
    assert (a.enabled, a.schedule, a.params) == (False, "*/15 * * * *", {"n": 5}) and b.schedule == "0 2 * * *"
    settings.delete("a")
    assert settings.overlay() == {}


def test_job_log_reads_from_a_cursor_and_purges(tmp_path):
    from lfd_jobs.logs import JobLog, job_logs_table

    engine = create_engine(f"sqlite:///{tmp_path / 'l.db'}")
    job_logs_table(MetaData()).create(engine, checkfirst=True)
    log = JobLog(engine, keep_days=7)
    log.append("a", "one")
    log.append("b", "other job")
    log.append("a", "two")
    lines, cursor = log.read("a")
    assert lines == ["one", "two"]
    assert log.read("a", cursor) == ([], cursor)
    log.append("a", "three")
    assert log.read("a", cursor)[0] == ["three"]
    assert log.purge() == 0
    assert JobLog(engine, keep_days=-1).purge() == 4
