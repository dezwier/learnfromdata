"""The on-demand job queue: one table in the app's own database, no Redis.

    jobs = JobQueue(engine)
    job_id = jobs.enqueue("lemma", {"term": "huis"}, priority=10)     # the API: write a row, return its id
    jobs.get(job_id)                                                   # the app polls this (status, result, error)

    run_queue_worker(jobs, {"lemma": run_lemma}, threads=4)            # the worker service

The app creates the table in a migration:

    from lfd_jobs.queue import jobs_table
    jobs_table(MetaData()).create(op.get_bind(), checkfirst=True)

A job goes pending -> processing -> completed | failed. Workers claim the next pending job
(highest priority, then oldest) with `FOR UPDATE SKIP LOCKED`, so two workers never get the same
one, and hold a lease (`locked_until`) that the job extends while it runs. A worker that dies
leaves an expired lease: `requeue_stale` puts the job back (or fails it after `max_attempts`).
A failed attempt is retried after `retry_delay * 2^(attempt-1)` while attempts remain.

`dedupe_key` keeps one active (pending or processing) job per key: enqueueing again returns the
active job's id instead of adding a second one.
"""

from __future__ import annotations

import logging
import socket
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

from sqlalchemy import (
    JSON, Column, DateTime, Index, Integer, MetaData, String, Table, Text, and_, func, insert, or_, select, update,
)
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError

from .worker import Sweep, _install_stop, run_worker

logger = logging.getLogger("lfd_jobs.queue")

TABLE = "lfd_jobs"
PENDING, PROCESSING, COMPLETED, FAILED = "pending", "processing", "completed", "failed"
ACTIVE = (PENDING, PROCESSING)


def jobs_table(metadata: MetaData) -> Table:
    table = Table(
        TABLE,
        metadata,
        Column("id", String(64), primary_key=True),
        Column("queue", String(50), nullable=False, server_default="default"),
        Column("kind", String(100), nullable=False),
        Column("payload", JSON, nullable=False),
        Column("status", String(20), nullable=False),
        Column("priority", Integer, nullable=False, server_default="0"),
        Column("dedupe_key", String(200)),
        Column("attempts", Integer, nullable=False, server_default="0"),
        Column("max_attempts", Integer, nullable=False, server_default="1"),
        Column("run_after", DateTime(timezone=True), nullable=False),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("started_at", DateTime(timezone=True)),
        Column("finished_at", DateTime(timezone=True)),
        Column("locked_until", DateTime(timezone=True)),
        Column("worker", String(200)),
        Column("result", JSON),
        Column("error", Text),
    )
    Index("ix_lfd_jobs_claim", table.c.queue, table.c.status, table.c.priority, table.c.run_after)
    Index("ix_lfd_jobs_finished", table.c.status, table.c.finished_at)
    active = table.c.status.in_(ACTIVE)
    Index("uq_lfd_jobs_active_dedupe", table.c.dedupe_key, unique=True, postgresql_where=active, sqlite_where=active)
    return table


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


@dataclass
class Job:
    id: str
    queue: str
    kind: str
    payload: dict
    status: str
    priority: int
    attempts: int
    max_attempts: int
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: Any = None
    error: str | None = None
    dedupe_key: str | None = None

    @classmethod
    def from_row(cls, row: Mapping) -> "Job":
        return cls(
            id=row["id"], queue=row["queue"], kind=row["kind"], payload=row["payload"] or {}, status=row["status"],
            priority=row["priority"], attempts=row["attempts"], max_attempts=row["max_attempts"],
            created_at=_utc(row["created_at"]), started_at=_utc(row["started_at"]), finished_at=_utc(row["finished_at"]),
            result=row["result"], error=row["error"], dedupe_key=row["dedupe_key"],
        )

    def as_dict(self) -> dict:
        iso = lambda d: d.isoformat() if d else None  # noqa: E731
        return {
            "job_id": self.id, "kind": self.kind, "status": self.status, "payload": self.payload,
            "created_at": iso(self.created_at), "started_at": iso(self.started_at), "completed_at": iso(self.finished_at),
            "result": self.result, "error": self.error, "attempts": self.attempts,
        }


class JobQueue:
    def __init__(self, engine: Engine, *, lease_seconds: float = 900, retry_delay_seconds: float = 30) -> None:
        self.engine = engine
        self.table = jobs_table(MetaData())
        self.lease = timedelta(seconds=lease_seconds)
        self.retry_delay = timedelta(seconds=retry_delay_seconds)

    # ---------------------------------------------------------------- producers

    def enqueue(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        queue: str = "default",
        priority: int = 0,
        run_after: datetime | None = None,
        job_id: str | None = None,
        dedupe_key: str | None = None,
        max_attempts: int = 1,
        conn: Connection | None = None,
    ) -> str:
        """Add a job and return its id. With `dedupe_key`, an active job with that key is reused.
        Pass `conn` to enqueue in the caller's transaction (the job exists only if it commits)."""
        now = _now()
        values = dict(
            id=job_id or str(uuid.uuid4()), queue=queue, kind=kind, payload=dict(payload or {}), status=PENDING,
            priority=priority, dedupe_key=dedupe_key, attempts=0, max_attempts=max(1, max_attempts),
            run_after=run_after or now, created_at=now,
        )
        if dedupe_key:
            existing = self._active_with_key(dedupe_key, conn)
            if existing:
                return existing
        try:
            if conn is not None and dedupe_key:
                with conn.begin_nested():  # a duplicate key rolls back only this insert
                    conn.execute(insert(self.table).values(**values))
            elif conn is not None:
                conn.execute(insert(self.table).values(**values))
            else:
                with self.engine.begin() as c:
                    c.execute(insert(self.table).values(**values))
        except IntegrityError:
            existing = self._active_with_key(dedupe_key, conn) if dedupe_key else None
            if existing:
                return existing  # another request enqueued the same key in between
            raise
        return values["id"]

    def _active_with_key(self, key: str, conn: Connection | None) -> str | None:
        q = select(self.table.c.id).where(self.table.c.dedupe_key == key, self.table.c.status.in_(ACTIVE))
        if conn is not None:
            return conn.execute(q).scalar()
        with self.engine.connect() as c:
            return c.execute(q).scalar()

    # ---------------------------------------------------------------- reading

    def get(self, job_id: str) -> Job | None:
        with self.engine.connect() as c:
            row = c.execute(select(self.table).where(self.table.c.id == job_id)).mappings().first()
        return Job.from_row(row) if row else None

    def get_many(self, job_ids: Iterable[str]) -> dict[str, Job]:
        ids = list(dict.fromkeys(job_ids))
        if not ids:
            return {}
        with self.engine.connect() as c:
            rows = c.execute(select(self.table).where(self.table.c.id.in_(ids))).mappings().all()
        return {r["id"]: Job.from_row(r) for r in rows}

    def counts(self, queue: str | None = None) -> dict[str, int]:
        q = select(self.table.c.status, func.count()).group_by(self.table.c.status)
        if queue:
            q = q.where(self.table.c.queue == queue)
        with self.engine.connect() as c:
            return {status: n for status, n in c.execute(q)}

    # ---------------------------------------------------------------- workers

    def claim(self, queues: Sequence[str] = ("default",), *, kinds: Sequence[str] | None = None, worker: str | None = None) -> Job | None:
        """Take the next due pending job (highest priority, then oldest), or None."""
        now = _now()
        t = self.table
        cond = [t.c.status == PENDING, t.c.queue.in_(list(queues)), t.c.run_after <= now]
        if kinds:
            cond.append(t.c.kind.in_(list(kinds)))
        pick = (
            select(t.c.id).where(and_(*cond)).order_by(t.c.priority.desc(), t.c.created_at)
            .limit(1).with_for_update(skip_locked=True).scalar_subquery()
        )
        stmt = (
            update(t).where(t.c.id == pick, t.c.status == PENDING)
            .values(status=PROCESSING, started_at=now, locked_until=now + self.lease, attempts=t.c.attempts + 1,
                    worker=worker or _worker_name(), finished_at=None, error=None)
            .returning(*t.c)
        )
        with self.engine.begin() as c:
            row = c.execute(stmt).mappings().first()
        return Job.from_row(row) if row else None

    def extend(self, job_id: str) -> None:
        """Extend a running job's lease (long jobs call this now and then)."""
        with self.engine.begin() as c:
            c.execute(update(self.table).where(self.table.c.id == job_id, self.table.c.status == PROCESSING)
                      .values(locked_until=_now() + self.lease))

    def complete(self, job_id: str, result: Any = None) -> None:
        with self.engine.begin() as c:
            c.execute(update(self.table).where(self.table.c.id == job_id)
                      .values(status=COMPLETED, result=result, error=None, finished_at=_now(), locked_until=None))

    def fail(self, job_id: str, error: str, *, result: Any = None, retry: bool = True) -> bool:
        """Record a failed attempt. Returns True when the job goes back to pending for a retry."""
        now = _now()
        with self.engine.begin() as c:
            row = c.execute(select(self.table.c.attempts, self.table.c.max_attempts).where(self.table.c.id == job_id)).first()
            if row is None:
                return False
            attempts, max_attempts = row
            if retry and attempts < max_attempts:
                delay = self.retry_delay * (2 ** max(0, attempts - 1))
                c.execute(update(self.table).where(self.table.c.id == job_id).values(
                    status=PENDING, error=error[:4000], run_after=now + delay, locked_until=None))
                return True
            c.execute(update(self.table).where(self.table.c.id == job_id).values(
                status=FAILED, error=error[:4000], result=result, finished_at=now, locked_until=None))
            return False

    def requeue_stale(self) -> int:
        """Jobs whose worker vanished (lease expired): retry them, or fail them when out of attempts."""
        now = _now()
        t = self.table
        stale = and_(t.c.status == PROCESSING, t.c.locked_until < now)
        with self.engine.begin() as c:
            failed = c.execute(update(t).where(stale, t.c.attempts >= t.c.max_attempts).values(
                status=FAILED, error="The worker stopped before the job finished", finished_at=now, locked_until=None)).rowcount
            retried = c.execute(update(t).where(stale).values(status=PENDING, locked_until=None, run_after=now)).rowcount
        if failed or retried:
            logger.warning("stale jobs: %s retried, %s failed", retried, failed)
        return failed + retried

    def purge(self, older_than: timedelta = timedelta(days=7)) -> int:
        """Delete finished jobs older than `older_than` (status polling only needs recent ones)."""
        cutoff = _now() - older_than
        with self.engine.begin() as c:
            return c.execute(self.table.delete().where(
                self.table.c.status.in_((COMPLETED, FAILED)), self.table.c.finished_at < cutoff)).rowcount


def _worker_name() -> str:
    return f"{socket.gethostname()}:{threading.current_thread().name}"


class JobFailed(Exception):
    """Raise from a handler to fail the job with this message (and an optional result), no retry."""

    def __init__(self, message: str, result: Any = None) -> None:
        super().__init__(message)
        self.result = result


Handler = Callable[[Job], Any]


def queue_step(jobs: JobQueue, handlers: Mapping[str, Handler], *, queues: Sequence[str] = ("default",)) -> Callable[[], bool]:
    """A `run_worker` step: claim one job of a kind in `handlers`, run it, record the outcome."""

    def step() -> bool:
        job = jobs.claim(queues, kinds=list(handlers))
        if job is None:
            return False
        try:
            result = handlers[job.kind](job)
        except JobFailed as e:
            jobs.fail(job.id, str(e) or e.__class__.__name__, result=e.result, retry=False)
        except Exception as e:  # noqa: BLE001 - a job error must never stop the worker
            logger.exception("job %s (%s) failed", job.id, job.kind)
            jobs.fail(job.id, str(e) or e.__class__.__name__)
        else:
            jobs.complete(job.id, result)
        return True

    return step


def run_queue_worker(
    jobs: JobQueue,
    handlers: Mapping[str, Handler],
    *,
    queues: Sequence[str] = ("default",),
    threads: int = 1,
    sweeps: Sequence[Sweep] = (),
    idle_seconds: float = 2.0,
    name: str = "queue-worker",
    stop: threading.Event | None = None,
    max_loops: int | None = None,
) -> None:
    """Run `threads` worker loops on the queue, plus housekeeping (stale leases, old jobs) and
    the app's own `sweeps` on the first loop. Threads suit jobs that mostly wait (LLM, HTTP)."""
    stop = stop or threading.Event()
    if max_loops is None:
        _install_stop(stop)
    housekeeping = [Sweep(60, jobs.requeue_stale, "stale"), Sweep(3600, jobs.purge, "purge"), *sweeps]
    loops = []
    for i in range(max(1, threads)):
        kwargs = dict(sweeps=housekeeping if i == 0 else (), idle_seconds=idle_seconds, name=f"{name}-{i}",
                      stop=stop, max_loops=max_loops)  # signals are handled above, in the main thread
        t = threading.Thread(target=run_worker, args=([queue_step(jobs, handlers, queues=queues)],), kwargs=kwargs,
                             name=f"{name}-{i}", daemon=True)
        t.start()
        loops.append(t)
    for t in loops:
        while t.is_alive():
            t.join(timeout=1)
