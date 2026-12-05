import threading
from datetime import datetime, timedelta, timezone

from sqlalchemy import MetaData, create_engine

from lfd_jobs import JobDef, Scheduler, Sweep, run_worker
from lfd_jobs.runlog import SqlRunLog, advisory_lock, runs_table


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
