"""On-demand background jobs: one `lfd_jobs` table in the app's own database, no Redis.

A job row is the only place where a job's execution state lives: status, progress, result,
error, attempts, schedule, lease, cancel. The app's own tables keep only app data (rides, sites,
graph nodes) and find "their" job by `subject` (or keep its id); they never copy its status.

    jobs = JobQueue(engine)

    # API: add a job, return its id; the app polls jobs.get(id) (or jobs.latest(subject))
    job_id = jobs.enqueue("survey", {"site_id": 12}, subject="site:12", owner=str(user_id),
                          dedupe_key="survey:12", priority=10)

    # worker service
    def run_survey(job: Job) -> dict:
        jobs.progress(job, {"stage": "digging", "fraction": 0.5})      # also renews the lease
        if jobs.cancel_requested(job):
            raise Cancelled()
        return {"fossils": 4}                                            # -> completed, result

    run_queue_worker(jobs, {"survey": run_survey}, threads=4, limits={"survey": 2})

The app creates the table in a migration: `jobs_table(MetaData()).create(op.get_bind(), checkfirst=True)`.

Statuses: pending -> running -> completed | failed | cancelled.

- Claims take the highest-priority, oldest due job with `FOR UPDATE SKIP LOCKED`, so threads and
  replicas never share a job. `limits` caps how many jobs of a kind run at once (all workers).
- A claim holds a lease (`locked_until`) and a `lease_token`. Progress, completion and failure
  only apply while the token matches: a worker that lost its lease cannot overwrite the job.
  Expired leases are swept: retried, or failed once attempts are used up.
- A handler returns the result, or raises `JobFailed` (fail now), `Retry` (back to pending at a
  later time, e.g. a rate limit; does not use an attempt unless asked) or `Cancelled`. Any other
  exception fails the attempt and retries while attempts remain (doubling delay).
- `dedupe_key` keeps one active job per key: enqueueing it again returns the active job, raising
  its priority and moving its start earlier if the new request asks for that.
- `cancel(id)`: a pending job is cancelled at once; a running one gets `cancel_requested` and
  stops at its handler's next check. `cancel(id, force=True)` ends a running one now.
- `enqueue(..., conn=session_or_connection)` adds the job in the caller's transaction.
"""

from __future__ import annotations

import logging
import socket
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError

from .worker import Sweep, _install_stop, run_worker

logger = logging.getLogger("lfd_jobs.queue")

TABLE = "lfd_jobs"
PENDING, RUNNING, COMPLETED, FAILED, CANCELLED = "pending", "running", "completed", "failed", "cancelled"
ACTIVE = (PENDING, RUNNING)
FINISHED = (COMPLETED, FAILED, CANCELLED)


def jobs_table(metadata: MetaData) -> Table:
    table = Table(
        TABLE,
        metadata,
        Column("id", String(64), primary_key=True),
        Column("queue", String(50), nullable=False, server_default="default"),
        Column("kind", String(100), nullable=False),
        Column("subject", String(200)),  # what the job is about: "site:12", "profile:7:strava"
        Column("owner", String(100)),  # who started it (a user id), for "my jobs"
        Column("payload", JSON, nullable=False),
        Column("progress", JSON),
        Column("result", JSON),
        Column("status", String(20), nullable=False),
        Column("error_code", String(64)),
        Column("error", Text),
        Column("priority", Integer, nullable=False, server_default="0"),
        Column("dedupe_key", String(200)),
        Column("attempts", Integer, nullable=False, server_default="0"),
        Column("max_attempts", Integer, nullable=False, server_default="1"),
        Column("cancel_requested", Boolean, nullable=False, server_default="false"),
        Column("run_after", DateTime(timezone=True), nullable=False),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("updated_at", DateTime(timezone=True), nullable=False),
        Column("started_at", DateTime(timezone=True)),
        Column("finished_at", DateTime(timezone=True)),
        Column("locked_until", DateTime(timezone=True)),
        Column("lease_token", String(36)),
        Column("worker", String(200)),
    )
    Index("ix_lfd_jobs_claim", table.c.queue, table.c.status, table.c.priority, table.c.run_after)
    Index("ix_lfd_jobs_finished", table.c.status, table.c.finished_at)
    Index("ix_lfd_jobs_subject", table.c.subject, table.c.created_at)
    Index("ix_lfd_jobs_owner", table.c.owner, table.c.created_at)
    active = table.c.status.in_(ACTIVE)
    Index("uq_lfd_jobs_active_dedupe", table.c.dedupe_key, unique=True, postgresql_where=active, sqlite_where=active)
    return table


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


@dataclass
class Job:
    id: str
    queue: str
    kind: str
    payload: dict
    status: str
    priority: int = 0
    attempts: int = 0
    max_attempts: int = 1
    subject: str | None = None
    owner: str | None = None
    progress: dict | None = None
    result: Any = None
    error_code: str | None = None
    error: str | None = None
    dedupe_key: str | None = None
    cancel_requested: bool = False
    run_after: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    lease_token: str | None = field(default=None, repr=False)

    @classmethod
    def from_row(cls, row: Mapping) -> "Job":
        return cls(
            id=row["id"], queue=row["queue"], kind=row["kind"], payload=row["payload"] or {}, status=row["status"],
            priority=row["priority"], attempts=row["attempts"], max_attempts=row["max_attempts"],
            subject=row["subject"], owner=row["owner"], progress=row["progress"], result=row["result"],
            error_code=row["error_code"], error=row["error"], dedupe_key=row["dedupe_key"],
            cancel_requested=bool(row["cancel_requested"]), run_after=_utc(row["run_after"]),
            created_at=_utc(row["created_at"]), updated_at=_utc(row["updated_at"]), started_at=_utc(row["started_at"]),
            finished_at=_utc(row["finished_at"]), lease_token=row["lease_token"],
        )

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    def as_dict(self) -> dict:
        """A JSON-ready view for APIs (no lease details)."""
        return {
            "job_id": self.id, "kind": self.kind, "subject": self.subject, "status": self.status,
            "progress": self.progress, "result": self.result, "error_code": self.error_code, "error": self.error,
            "attempts": self.attempts, "cancel_requested": self.cancel_requested, "run_after": _iso(self.run_after),
            "created_at": _iso(self.created_at), "started_at": _iso(self.started_at),
            "completed_at": _iso(self.finished_at),
        }


class JobFailed(Exception):
    """Fail the job now, no retry, with this message (and an optional code, result, progress)."""

    def __init__(self, message: str, *, code: str | None = None, result: Any = None,
                 progress: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.result = result
        self.progress = progress


class Retry(Exception):
    """Put the job back to pending, to run again `delay_seconds` later or `at` a time (a rate
    limit, a dependency not ready yet). Does not use an attempt unless `count_attempt`."""

    def __init__(self, message: str = "", *, delay_seconds: float | None = None, at: datetime | None = None,
                 progress: Mapping[str, Any] | None = None, count_attempt: bool = False,
                 code: str | None = None) -> None:
        super().__init__(message)
        self.at = at or (_now() + timedelta(seconds=delay_seconds or 0))
        self.progress = progress
        self.count_attempt = count_attempt
        self.code = code


class Cancelled(Exception):
    """End the job as cancelled (raise after `jobs.cancel_requested(job)`)."""


class LeaseLost(Exception):
    """This worker no longer holds the job (its lease expired and another worker took it)."""


class JobQueue:
    def __init__(self, engine: Engine, *, lease_seconds: float = 900, retry_delay_seconds: float = 30,
                 keep_days: float = 7) -> None:
        self.engine = engine
        self.table = jobs_table(MetaData())
        self.lease = timedelta(seconds=lease_seconds)
        self.retry_delay = timedelta(seconds=retry_delay_seconds)
        self.keep = timedelta(days=keep_days)

    # ---------------------------------------------------------------- producers

    def enqueue(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        queue: str = "default",
        subject: str | None = None,
        owner: str | None = None,
        priority: int = 0,
        run_after: datetime | None = None,
        dedupe_key: str | None = None,
        max_attempts: int = 1,
        progress: Mapping[str, Any] | None = None,
        job_id: str | None = None,
        conn: Any = None,
    ) -> str:
        """Add a job and return its id. With `dedupe_key`, an active job with that key is reused
        (its priority raised and its start moved earlier to match this request).
        Pass `conn` (a Connection, or an ORM Session) to enqueue in the caller's transaction."""
        now = _now()
        values = dict(
            id=job_id or str(uuid.uuid4()), queue=queue, kind=kind, subject=subject, owner=owner,
            payload=dict(payload or {}), progress=dict(progress) if progress else None, status=PENDING,
            priority=priority, dedupe_key=dedupe_key, attempts=0, max_attempts=max(1, max_attempts),
            cancel_requested=False, run_after=run_after or now, created_at=now, updated_at=now,
        )
        if conn is not None:
            c = conn if isinstance(conn, Connection) else conn.connection()
            return self._enqueue_on(c, values)
        with self.engine.begin() as own:
            return self._enqueue_on(own, values)

    def _enqueue_on(self, c: Connection, values: dict) -> str:
        key = values["dedupe_key"]
        if not key:
            c.execute(insert(self.table).values(**values))
            return values["id"]
        existing = self._merge_into_active(c, key, values)
        if existing:
            return existing
        try:
            with c.begin_nested():  # a duplicate key rolls back only this insert
                c.execute(insert(self.table).values(**values))
        except IntegrityError:
            existing = self._merge_into_active(c, key, values)  # enqueued by someone else just now
            if existing:
                return existing
            raise
        return values["id"]

    def _merge_into_active(self, c: Connection, key: str, values: dict) -> str | None:
        t = self.table
        row = c.execute(select(t.c.id, t.c.status, t.c.priority, t.c.run_after)
                        .where(t.c.dedupe_key == key, t.c.status.in_(ACTIVE))).first()
        if row is None:
            return None
        changes: dict[str, Any] = {}
        if values["priority"] > row.priority:
            changes["priority"] = values["priority"]
        if row.status == PENDING and values["run_after"] < _utc(row.run_after):
            changes["run_after"] = values["run_after"]
        if changes:
            changes["updated_at"] = values["updated_at"]
            c.execute(update(t).where(t.c.id == row.id).values(**changes))
        return row.id

    def cancel(self, job_id: str, *, force: bool = False) -> Job | None:
        """Cancel: a pending job at once; a running one asks its handler to stop. `force` also
        ends a running job now (its worker is stuck or gone; whatever it records later is ignored)."""
        now = _now()
        t = self.table
        with self.engine.begin() as c:
            c.execute(update(t).where(t.c.id == job_id, t.c.status == PENDING).values(
                status=CANCELLED, finished_at=now, updated_at=now))
            ended = dict(status=CANCELLED, finished_at=now, locked_until=None) if force else {}
            c.execute(update(t).where(t.c.id == job_id, t.c.status == RUNNING).values(
                cancel_requested=True, updated_at=now, **ended))
        return self.get(job_id)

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

    def latest(self, subject: str, *, kind: str | Sequence[str] | None = None, active_only: bool = False) -> Job | None:
        """The newest job about `subject` (optionally of a kind, or only pending/running)."""
        found = self.find(subject=subject, kinds=[kind] if isinstance(kind, str) else kind,
                          statuses=ACTIVE if active_only else None, limit=1)
        return found[0] if found else None

    def find(
        self,
        *,
        subject: str | None = None,
        subject_prefix: str | None = None,
        owner: str | None = None,
        kinds: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        queue: str | None = None,
        since: datetime | None = None,
        limit: int = 50,
    ) -> list[Job]:
        """Jobs matching every filter given, newest first."""
        t = self.table
        q = select(t).order_by(t.c.created_at.desc()).limit(limit)
        if subject is not None:
            q = q.where(t.c.subject == subject)
        if subject_prefix is not None:
            q = q.where(t.c.subject.startswith(subject_prefix, autoescape=True))
        if owner is not None:
            q = q.where(t.c.owner == owner)
        if kinds:
            q = q.where(t.c.kind.in_(list(kinds)))
        if statuses:
            q = q.where(t.c.status.in_(list(statuses)))
        if queue is not None:
            q = q.where(t.c.queue == queue)
        if since is not None:
            q = q.where(t.c.created_at >= since)
        with self.engine.connect() as c:
            return [Job.from_row(r) for r in c.execute(q).mappings().all()]

    def counts(self, queue: str | None = None, *, by_kind: bool = False) -> dict:
        """{status: n}, or {kind: {status: n}} with by_kind, for admin and ops pages."""
        t = self.table
        cols = [t.c.kind, t.c.status] if by_kind else [t.c.status]
        q = select(*cols, func.count()).group_by(*cols)
        if queue:
            q = q.where(t.c.queue == queue)
        with self.engine.connect() as c:
            rows = c.execute(q).all()
        if not by_kind:
            return {status: n for status, n in rows}
        out: dict[str, dict[str, int]] = {}
        for kind, status, n in rows:
            out.setdefault(kind, {})[status] = n
        return out

    def cancel_requested(self, job: Job) -> bool:
        with self.engine.connect() as c:
            return bool(c.execute(select(self.table.c.cancel_requested).where(self.table.c.id == job.id)).scalar())

    # ---------------------------------------------------------------- workers

    def claim(
        self,
        queues: Sequence[str] = ("default",),
        *,
        kinds: Sequence[str] | None = None,
        limits: Mapping[str, int] | None = None,
        worker: str | None = None,
    ) -> Job | None:
        """Take the next due pending job (highest priority, then oldest), or None.
        `limits` caps running jobs per kind, across all workers."""
        now = _now()
        t = self.table
        cond = [t.c.status == PENDING, t.c.queue.in_(list(queues)), t.c.run_after <= now]
        if kinds:
            cond.append(t.c.kind.in_(list(kinds)))
        if limits:
            with self.engine.connect() as c:
                running = dict(c.execute(select(t.c.kind, func.count()).where(t.c.status == RUNNING)
                                         .group_by(t.c.kind)).all())
            full = [k for k, cap in limits.items() if running.get(k, 0) >= cap]
            if full:
                cond.append(t.c.kind.notin_(full))
        pick = (
            select(t.c.id).where(and_(*cond)).order_by(t.c.priority.desc(), t.c.created_at)
            .limit(1).with_for_update(skip_locked=True).scalar_subquery()
        )
        stmt = (
            update(t).where(t.c.id == pick, t.c.status == PENDING)
            .values(status=RUNNING, started_at=now, updated_at=now, locked_until=now + self.lease,
                    lease_token=str(uuid.uuid4()), attempts=t.c.attempts + 1, worker=worker or _worker_name())
            .returning(*t.c)
        )
        with self.engine.begin() as c:
            row = c.execute(stmt).mappings().first()
        return Job.from_row(row) if row else None

    def _held(self, job: Job):
        t = self.table
        return and_(t.c.id == job.id, t.c.status == RUNNING, t.c.lease_token == job.lease_token)

    def progress(self, job: Job, progress: Mapping[str, Any] | None = None, *,
                 payload: Mapping[str, Any] | None = None) -> None:
        """Record progress (and optionally a changed payload) and renew the lease.
        Raises LeaseLost when this worker no longer holds the job."""
        now = _now()
        values: dict[str, Any] = {"locked_until": now + self.lease, "updated_at": now}
        if progress is not None:
            values["progress"] = dict(progress)
            job.progress = dict(progress)
        if payload is not None:
            values["payload"] = dict(payload)
            job.payload = dict(payload)
        with self.engine.begin() as c:
            if c.execute(update(self.table).where(self._held(job)).values(**values)).rowcount == 0:
                raise LeaseLost(job.id)

    def complete(self, job: Job, result: Any = None, *, progress: Mapping[str, Any] | None = None) -> bool:
        """Mark done. False when this worker no longer holds the job."""
        now = _now()
        values: dict[str, Any] = dict(status=COMPLETED, result=result, error=None, error_code=None, finished_at=now,
                                      updated_at=now, locked_until=None)
        if progress is not None:
            values["progress"] = dict(progress)
        with self.engine.begin() as c:
            return c.execute(update(self.table).where(self._held(job)).values(**values)).rowcount > 0

    def fail(self, job: Job, error: str, *, code: str | None = None, result: Any = None, retry: bool = True,
             progress: Mapping[str, Any] | None = None) -> bool:
        """Record a failed attempt. Returns True when the job goes back to pending for a retry."""
        now = _now()
        base: dict[str, Any] = dict(error=(error or "")[:4000], error_code=code, updated_at=now, locked_until=None)
        if progress is not None:
            base["progress"] = dict(progress)
        if retry and job.attempts < job.max_attempts:
            delay = self.retry_delay * (2 ** max(0, job.attempts - 1))
            with self.engine.begin() as c:
                return c.execute(update(self.table).where(self._held(job)).values(
                    status=PENDING, run_after=now + delay, **base)).rowcount > 0
        with self.engine.begin() as c:
            c.execute(update(self.table).where(self._held(job)).values(
                status=FAILED, result=result, finished_at=now, **base))
        return False

    def retry_at(self, job: Job, at: datetime, *, message: str = "", progress: Mapping[str, Any] | None = None,
                 count_attempt: bool = False, code: str | None = None) -> bool:
        """Back to pending until `at` (a rate limit, a pause). False when the lease is lost."""
        t = self.table
        values: dict[str, Any] = dict(status=PENDING, run_after=at, updated_at=_now(), locked_until=None,
                                      error_code=code)
        if not count_attempt:
            values["attempts"] = t.c.attempts - 1
        if progress is not None:
            values["progress"] = dict(progress)
        if message:
            values["error"] = message[:4000]
        with self.engine.begin() as c:
            return c.execute(update(t).where(self._held(job)).values(**values)).rowcount > 0

    def cancelled(self, job: Job, *, progress: Mapping[str, Any] | None = None) -> bool:
        """Mark a running job cancelled (after it saw `cancel_requested`)."""
        now = _now()
        values: dict[str, Any] = dict(status=CANCELLED, finished_at=now, updated_at=now, locked_until=None)
        if progress is not None:
            values["progress"] = dict(progress)
        with self.engine.begin() as c:
            return c.execute(update(self.table).where(self._held(job)).values(**values)).rowcount > 0

    def requeue_stale(self) -> int:
        """Jobs whose worker vanished (lease expired): retried, failed once out of attempts, or
        cancelled when a cancel was asked."""
        now = _now()
        t = self.table
        stale = and_(t.c.status == RUNNING, t.c.locked_until < now)
        gone = dict(updated_at=now, locked_until=None, lease_token=None)
        with self.engine.begin() as c:
            cancelled = c.execute(update(t).where(stale, t.c.cancel_requested.is_(True)).values(
                status=CANCELLED, finished_at=now, **gone)).rowcount
            failed = c.execute(update(t).where(stale, t.c.attempts >= t.c.max_attempts).values(
                status=FAILED, error_code="WORKER_LOST", error="The worker stopped before the job finished",
                finished_at=now, **gone)).rowcount
            retried = c.execute(update(t).where(stale).values(status=PENDING, run_after=now, **gone)).rowcount
        if cancelled or failed or retried:
            logger.warning("stale jobs: %s retried, %s failed, %s cancelled", retried, failed, cancelled)
        return cancelled + failed + retried

    def purge(self, older_than: timedelta | None = None) -> int:
        """Delete finished jobs older than `keep_days` (status polling only needs recent ones)."""
        cutoff = _now() - (older_than or self.keep)
        with self.engine.begin() as c:
            return c.execute(self.table.delete().where(
                self.table.c.status.in_(FINISHED), self.table.c.finished_at < cutoff)).rowcount


def _worker_name() -> str:
    return f"{socket.gethostname()}:{threading.current_thread().name}"[:200]


Handler = Callable[[Job], Any]


def run_job(jobs: JobQueue, handler: Handler, job: Job) -> None:
    """Run one claimed job and record its outcome."""
    try:
        result = handler(job)
    except LeaseLost:
        logger.warning("job %s (%s): lease lost, another worker has it", job.id, job.kind)
    except Cancelled:
        jobs.cancelled(job)
    except Retry as r:
        jobs.retry_at(job, r.at, message=str(r), progress=r.progress, count_attempt=r.count_attempt, code=r.code)
    except JobFailed as e:
        jobs.fail(job, str(e) or e.__class__.__name__, code=e.code, result=e.result, retry=False, progress=e.progress)
    except Exception as e:  # noqa: BLE001 - a job error must never stop the worker
        logger.exception("job %s (%s) failed", job.id, job.kind)
        jobs.fail(job, str(e) or e.__class__.__name__, code=e.__class__.__name__)
    else:
        jobs.complete(job, result)


def queue_step(
    jobs: JobQueue,
    handlers: Mapping[str, Handler],
    *,
    queues: Sequence[str] = ("default",),
    limits: Mapping[str, int] | None = None,
) -> Callable[[], bool]:
    """A `run_worker` step: claim one job of a kind in `handlers`, run it, record the outcome."""

    def step() -> bool:
        job = jobs.claim(queues, kinds=list(handlers), limits=limits)
        if job is None:
            return False
        run_job(jobs, handlers[job.kind], job)
        return True

    return step


def run_queue_worker(
    jobs: JobQueue,
    handlers: Mapping[str, Handler],
    *,
    queues: Sequence[str] = ("default",),
    threads: int = 1,
    limits: Mapping[str, int] | None = None,
    sweeps: Sequence[Sweep] = (),
    heartbeat: Callable[[], object] | None = None,
    idle_seconds: float = 2.0,
    name: str = "queue-worker",
    stop: threading.Event | None = None,
    max_loops: int | None = None,
) -> None:
    """Run `threads` worker loops on the queue, plus housekeeping (expired leases every minute,
    old finished jobs every hour), the app's own `sweeps` and `heartbeat` on the first loop.
    Threads suit jobs that mostly wait (LLM, HTTP); `limits` caps running jobs per kind."""
    stop = stop or threading.Event()
    if max_loops is None:
        _install_stop(stop)
    housekeeping = [Sweep(60, jobs.requeue_stale, "stale"), Sweep(3600, jobs.purge, "purge"), *sweeps]
    loops = []
    for i in range(max(1, threads)):
        kwargs = dict(sweeps=housekeeping if i == 0 else (), heartbeat=heartbeat if i == 0 else None,
                      idle_seconds=idle_seconds, name=f"{name}-{i}", stop=stop, max_loops=max_loops)
        t = threading.Thread(target=run_worker, args=([queue_step(jobs, handlers, queues=queues, limits=limits)],),
                             kwargs=kwargs, name=f"{name}-{i}", daemon=True)
        t.start()
        loops.append(t)
    for t in loops:
        while t.is_alive():
            t.join(timeout=1)
