"""The job queue on SQLite, and on Postgres when LFD_JOBS_TEST_PG is set (claims under concurrency)."""

import os
import threading
import time
from datetime import timedelta

import pytest
from sqlalchemy import MetaData, create_engine, update

from lfd_jobs.queue import COMPLETED, FAILED, PENDING, PROCESSING, JobFailed, JobQueue, jobs_table, queue_step, run_queue_worker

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
    a = jobs.enqueue("lemma", {"term": "huis"})
    b = jobs.enqueue("lemma", {"term": "boom"}, priority=5)
    assert jobs.get(a).status == PENDING
    first = jobs.claim()
    assert first.id == b and first.status == PROCESSING and first.attempts == 1  # priority first
    jobs.complete(b, {"id": 7})
    done = jobs.get(b)
    assert done.status == COMPLETED and done.result == {"id": 7} and done.finished_at is not None
    assert done.as_dict()["job_id"] == b and done.as_dict()["completed_at"]
    assert jobs.claim().id == a and jobs.claim() is None
    assert set(jobs.get_many([a, b, "nope"])) == {a, b}
    assert jobs.counts() == {COMPLETED: 1, PROCESSING: 1}


def test_queues_kinds_and_run_after(jobs):
    jobs.enqueue("prefill", queue="admin")
    later = jobs.enqueue("lemma", run_after=jobs_now() + timedelta(hours=1))
    assert jobs.claim(["default"]) is None  # the default job is not due yet
    assert jobs.claim(["admin"], kinds=["other"]) is None
    assert jobs.claim(["admin"]).kind == "prefill"
    assert jobs.get(later).status == PENDING


def test_dedupe_key_keeps_one_active_job(jobs):
    a = jobs.enqueue("quiz", {"catalog": 3}, dedupe_key="quiz:3")
    assert jobs.enqueue("quiz", {"catalog": 3}, dedupe_key="quiz:3") == a
    jobs.claim()
    assert jobs.enqueue("quiz", dedupe_key="quiz:3") == a  # still active while processing
    jobs.complete(a)
    b = jobs.enqueue("quiz", dedupe_key="quiz:3")
    assert b != a  # a finished job frees the key


def test_fail_retries_then_fails(jobs):
    a = jobs.enqueue("image", max_attempts=2)
    jobs.claim()
    assert jobs.fail(a, "timeout") is True and jobs.get(a).status == PENDING
    jobs.claim()
    assert jobs.fail(a, "timeout again") is False
    job = jobs.get(a)
    assert job.status == FAILED and job.error == "timeout again" and job.attempts == 2


def test_stale_lease_is_retried_or_failed(jobs):
    a = jobs.enqueue("x", max_attempts=2)
    b = jobs.enqueue("y", max_attempts=1)
    jobs.claim()
    jobs.claim()
    with jobs.engine.begin() as c:
        c.execute(update(jobs.table).values(locked_until=jobs_now() - timedelta(seconds=1)))
    assert jobs.requeue_stale() == 2
    assert jobs.get(a).status == PENDING and jobs.get(b).status == FAILED


def test_purge_keeps_active_and_recent(jobs):
    a = jobs.enqueue("x")
    b = jobs.enqueue("y")
    jobs.claim()
    jobs.complete(a)
    with jobs.engine.begin() as c:
        c.execute(update(jobs.table).where(jobs.table.c.id == a).values(finished_at=jobs_now() - timedelta(days=8)))
    assert jobs.purge() == 1 and jobs.get(a) is None and jobs.get(b) is not None


def test_enqueue_in_the_callers_transaction(jobs):
    with jobs.engine.connect() as conn:
        trans = conn.begin()
        a = jobs.enqueue("x", conn=conn)
        trans.rollback()
    assert jobs.get(a) is None


def test_queue_step_records_results_errors_and_job_failed(jobs):
    ok, boom, no = jobs.enqueue("ok", {"n": 2}), jobs.enqueue("boom"), jobs.enqueue("no")
    handlers = {
        "ok": lambda job: {"double": job.payload["n"] * 2},
        "boom": lambda job: 1 / 0,
        "no": lambda job: (_ for _ in ()).throw(JobFailed("unsupported language", {"partial": True})),
    }
    step = queue_step(jobs, handlers)
    assert step() and step() and step() and not step()
    assert jobs.get(ok).result == {"double": 4}
    assert jobs.get(boom).status == FAILED and "division" in jobs.get(boom).error
    assert jobs.get(no).error == "unsupported language" and jobs.get(no).result == {"partial": True}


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


def jobs_now():
    from lfd_jobs.queue import _now

    return _now()
