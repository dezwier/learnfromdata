"""The job queue on SQLite, and on Postgres when LFD_JOBS_TEST_PG is set (claims under concurrency)."""

import os
import threading
import time
from datetime import timedelta

import pytest
from lfd_jobs.queue import (
    CANCELLED,
    COMPLETED,
    FAILED,
    PENDING,
    RUNNING,
    Cancelled,
    JobFailed,
    JobQueue,
    LeaseLost,
    Retry,
    _now,
    jobs_table,
    queue_step,
    run_queue_worker,
)
from sqlalchemy import MetaData, create_engine, update
from sqlalchemy.orm import Session

PG = os.environ.get("LFD_JOBS_TEST_PG")


@pytest.fixture(params=["sqlite", "postgres"])
def jobs(request, tmp_path):
    if request.param == "postgres":
        if not PG:
            pytest.skip("set LFD_JOBS_TEST_PG to a Postgres URL")
        engine = create_engine(PG)
        jobs_table(MetaData()).drop(engine, checkfirst=True)
    else:
        engine = create_engine(f"sqlite:///{tmp_path / 'q.db'}")
    jobs_table(MetaData()).create(engine, checkfirst=True)
    yield JobQueue(engine, lease_seconds=60, retry_delay_seconds=0)
    engine.dispose()


def test_enqueue_claim_complete_and_status(jobs):
    a = jobs.enqueue("lemma", {"term": "huis"}, subject="concept:1", owner="u1")
    b = jobs.enqueue("lemma", {"term": "boom"}, priority=5, progress={"stage": "queued"})
    assert jobs.get(a).status == PENDING and jobs.get(b).progress == {"stage": "queued"}
    first = jobs.claim()
    assert first.id == b and first.status == RUNNING and first.attempts == 1 and first.lease_token
    assert jobs.complete(first, {"id": 7})
    done = jobs.get(b)
    assert done.status == COMPLETED and done.result == {"id": 7} and done.finished_at is not None
    view = done.as_dict()
    assert view["job_id"] == b and view["completed_at"] and "lease_token" not in view
    assert jobs.claim().id == a and jobs.claim() is None
    assert set(jobs.get_many([a, b, "nope"])) == {a, b}
    assert jobs.counts() == {COMPLETED: 1, RUNNING: 1}
    assert jobs.counts(by_kind=True) == {"lemma": {COMPLETED: 1, RUNNING: 1}}


def test_subject_owner_lookups(jobs):
    a = jobs.enqueue("sync", subject="profile:7:strava", owner="7")
    b = jobs.enqueue("ingest", subject="profile:7:garmin", owner="7")
    jobs.enqueue("sync", subject="profile:8:strava", owner="8")
    assert jobs.latest("profile:7:strava").id == a
    assert jobs.latest("profile:7:strava", kind="ingest") is None
    assert {j.id for j in jobs.find(owner="7")} == {a, b}
    assert {j.id for j in jobs.find(subject_prefix="profile:7:")} == {a, b}
    jobs.cancel(a)
    assert jobs.latest("profile:7:strava", active_only=True) is None


def test_queues_kinds_and_run_after(jobs):
    jobs.enqueue("prefill", queue="admin")
    later = jobs.enqueue("lemma", run_after=_now() + timedelta(hours=1))
    assert jobs.claim(["default"]) is None  # not due yet
    assert jobs.claim(["admin"], kinds=["other"]) is None
    assert jobs.claim(["admin"]).kind == "prefill"
    assert jobs.get(later).status == PENDING


def test_dedupe_key_keeps_one_active_job_and_merges_urgency(jobs):
    a = jobs.enqueue("sync", dedupe_key="sync:7", priority=0, run_after=_now() + timedelta(minutes=10))
    assert jobs.enqueue("sync", dedupe_key="sync:7", priority=10) == a  # a user asks: now, and first
    job = jobs.get(a)
    assert job.priority == 10 and job.run_after <= _now()
    claimed = jobs.claim()
    assert jobs.enqueue("sync", dedupe_key="sync:7") == a  # still active while running
    jobs.complete(claimed)
    assert jobs.enqueue("sync", dedupe_key="sync:7") != a  # a finished job frees the key


def test_fail_retries_then_fails_with_code(jobs):
    a = jobs.enqueue("image", max_attempts=2)
    job = jobs.claim()
    assert jobs.fail(job, "timeout") is True and jobs.get(a).status == PENDING
    job = jobs.claim()
    assert jobs.fail(job, "timeout again", code="TIMEOUT") is False
    failed = jobs.get(a)
    assert failed.status == FAILED and failed.error == "timeout again" and failed.error_code == "TIMEOUT"
    assert failed.attempts == 2


def test_lease_token_fences_a_worker_that_lost_its_job(jobs):
    a = jobs.enqueue("x", max_attempts=2)
    slow = jobs.claim()
    with jobs.engine.begin() as c:
        c.execute(update(jobs.table).values(locked_until=_now() - timedelta(seconds=1)))
    assert jobs.requeue_stale() == 1
    fresh = jobs.claim()
    assert fresh.id == a and fresh.lease_token != slow.lease_token
    with pytest.raises(LeaseLost):
        jobs.progress(slow, {"stage": "late"})
    assert jobs.complete(slow, "stale result") is False
    jobs.progress(fresh, {"stage": "mine"}, payload={"cursor": 3})
    assert jobs.get(a).progress == {"stage": "mine"} and jobs.get(a).payload == {"cursor": 3}
    assert jobs.complete(fresh, "ok") and jobs.get(a).result == "ok"


def test_stale_lease_is_retried_failed_or_cancelled(jobs):
    a = jobs.enqueue("x", max_attempts=2)
    b = jobs.enqueue("y", max_attempts=1)
    c_ = jobs.enqueue("z", max_attempts=3)
    jobs.claim(), jobs.claim(), jobs.claim()
    jobs.cancel(c_)
    with jobs.engine.begin() as c:
        c.execute(update(jobs.table).values(locked_until=_now() - timedelta(seconds=1)))
    assert jobs.requeue_stale() == 3
    assert jobs.get(a).status == PENDING
    assert jobs.get(b).status == FAILED and jobs.get(b).error_code == "WORKER_LOST"
    assert jobs.get(c_).status == CANCELLED


def test_cancel_pending_and_running(jobs):
    a = jobs.enqueue("x")
    assert jobs.cancel(a).status == CANCELLED and jobs.claim() is None
    b = jobs.enqueue("y")
    running = jobs.claim()
    assert jobs.cancel(b).cancel_requested and jobs.cancel_requested(running)
    assert jobs.get(b).status == RUNNING  # stops at its handler's next check

    def handler(job):
        if jobs.cancel_requested(job):
            raise Cancelled()
        return "finished"

    c = jobs.enqueue("y")
    step = queue_step(jobs, {"y": handler})
    jobs.cancel(c)  # pending: cancelled at once, never runs
    assert step() is False and jobs.get(c).status == CANCELLED
    d = jobs.enqueue("y")
    claimed = jobs.claim()
    jobs.cancel(d)
    from lfd_jobs.queue import run_job

    run_job(jobs, handler, claimed)
    assert jobs.get(d).status == CANCELLED


def test_force_cancel_ends_a_running_job_and_ignores_its_worker(jobs):
    a = jobs.enqueue("x", dedupe_key="only-one")
    claimed = jobs.claim()
    job = jobs.cancel(a, force=True)
    assert job.status == CANCELLED and job.cancel_requested and job.finished_at is not None
    assert jobs.complete(claimed, "late") is False and jobs.get(a).status == CANCELLED
    assert jobs.enqueue("x", dedupe_key="only-one") != a  # no longer active


def test_retry_pauses_without_using_an_attempt(jobs):
    a = jobs.enqueue("sync", max_attempts=1)
    step = queue_step(jobs, {"sync": lambda job: (_ for _ in ()).throw(
        Retry("rate limited", delay_seconds=3600, progress={"stage": "paused"}, code="RATE_LIMIT"))})
    assert step() is True
    job = jobs.get(a)
    assert job.status == PENDING and job.attempts == 0 and job.progress == {"stage": "paused"}
    assert job.error == "rate limited" and job.error_code == "RATE_LIMIT"
    assert job.run_after > _now() + timedelta(minutes=50)
    assert step() is False  # not due yet


def test_queue_step_records_results_errors_job_failed_and_cancel(jobs):
    ok, boom, no, stop = (jobs.enqueue("ok", {"n": 2}), jobs.enqueue("boom"), jobs.enqueue("no"),
                          jobs.enqueue("stop"))
    handlers = {
        "ok": lambda job: {"double": job.payload["n"] * 2},
        "boom": lambda job: 1 / 0,
        "no": lambda job: (_ for _ in ()).throw(JobFailed("unsupported", code="LANG", result={"partial": True},
                                                          progress={"stage": "failed"})),
        "stop": lambda job: (_ for _ in ()).throw(Cancelled()),
    }
    step = queue_step(jobs, handlers)
    assert step() and step() and step() and step() and not step()
    assert jobs.get(ok).result == {"double": 4}
    assert jobs.get(boom).status == FAILED and jobs.get(boom).error_code == "ZeroDivisionError"
    assert jobs.get(no).error_code == "LANG" and jobs.get(no).result == {"partial": True}
    assert jobs.get(no).progress == {"stage": "failed"}
    assert jobs.get(stop).status == CANCELLED


def test_limits_cap_running_jobs_per_kind(jobs):
    for _ in range(3):
        jobs.enqueue("ensure")
    jobs.enqueue("survey")
    assert jobs.claim(limits={"ensure": 2}).kind == "ensure"
    assert jobs.claim(limits={"ensure": 2}).kind == "ensure"
    assert jobs.claim(limits={"ensure": 2}).kind == "survey"  # ensure is at its cap
    assert jobs.claim(limits={"ensure": 2}) is None


def test_purge_keeps_active_and_recent(jobs):
    a = jobs.enqueue("x")
    b = jobs.enqueue("y")
    jobs.complete(jobs.claim())
    with jobs.engine.begin() as c:
        c.execute(update(jobs.table).where(jobs.table.c.id == a).values(finished_at=_now() - timedelta(days=8)))
    assert jobs.purge() == 1 and jobs.get(a) is None and jobs.get(b) is not None


def test_enqueue_in_the_callers_transaction(jobs):
    with jobs.engine.connect() as conn:
        trans = conn.begin()
        a = jobs.enqueue("x", conn=conn)
        trans.rollback()
    assert jobs.get(a) is None
    with Session(jobs.engine) as session:
        b = jobs.enqueue("x", conn=session, dedupe_key="k")
        assert jobs.enqueue("x", conn=session, dedupe_key="k") == b
        session.commit()
    assert jobs.get(b) is not None


def test_concurrent_workers_never_take_the_same_job(jobs):
    if jobs.engine.dialect.name != "postgresql":
        pytest.skip("SQLite serialises writers; the claim race needs Postgres")
    ids = [jobs.enqueue("work", {"i": i}) for i in range(60)]
    ran: list[str] = []
    lock = threading.Lock()

    def handler(job):
        time.sleep(0.01)
        with lock:
            ran.append(job.id)
        return job.payload["i"]

    stop = threading.Event()
    t = threading.Thread(target=run_queue_worker, args=(jobs, {"work": handler}),
                         kwargs=dict(threads=6, idle_seconds=0.05, stop=stop, max_loops=40))
    t.start()
    deadline = time.time() + 20
    while len(ran) < len(ids) and time.time() < deadline:
        time.sleep(0.05)
    stop.set()
    t.join()
    assert sorted(ran) == sorted(ids)  # each exactly once
    assert jobs.counts() == {COMPLETED: 60}
