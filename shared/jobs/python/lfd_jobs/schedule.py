"""Scheduled jobs: a YAML registry, overlays, and a runner that catches up missed runs.

    jobs:
      - id: trophies
        enabled: true
        schedule: "15 0 * * *"     # UTC, standard 5-field cron
        params: {}

A job is *due* when its most recent scheduled time (`prev fire`) is after the job's last
start and no older than `max_late` (default one day). So the runner does not depend on how
often the platform starts it: a Railway cron every 15 minutes runs `*/15` jobs on time, a
daily tick still runs each daily job once, a late container start still runs the job once,
and a run that never happened is caught up at most one day back.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

import yaml
from croniter import croniter

logger = logging.getLogger("lfd_jobs")


@dataclass
class JobDef:
    id: str
    schedule: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)


class RunLog(Protocol):
    """Where runs are recorded; the scheduler asks it when a job last started."""

    def last_started(self, job_id: str) -> datetime | None: ...

    def start(self, job_id: str, at: datetime) -> Any: ...

    def finish(self, run: Any, *, at: datetime, exit_code: int, duration_s: float, summary: str | None) -> None: ...


# -- loading -------------------------------------------------------------------------
def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        out[key] = _deep_merge(out[key], value) if isinstance(out.get(key), dict) and isinstance(value, dict) else value
    return out


def _read_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid job config (expected a mapping): {path}")
    return data


def load_jobs(
    path: str | Path,
    *,
    overlay: Callable[[], dict[str, dict] | None] | None = None,
    env: dict[str, str] | None = None,
) -> list[JobDef]:
    """Jobs from `path`, then in order:

    - `CRON_CONFIG_PATH`: another YAML file; its jobs are merged onto these by id,
    - `overlay()`: `{job_id: {enabled?, schedule?, params?}}`, e.g. edited in an admin
      (errors are logged and ignored, so a missing table never stops the jobs),
    - `CRON_<JOB_ID>_ENABLED=1|0` per job.
    """
    env = os.environ if env is None else env
    raw = _read_yaml(Path(path)).get("jobs")
    if not isinstance(raw, list):
        raise ValueError("job config must contain a 'jobs' list")
    extra = env.get("CRON_CONFIG_PATH", "").strip()
    if extra:
        by_id = {j.get("id"): j for j in _read_yaml(Path(extra)).get("jobs") or [] if isinstance(j, dict)}
        raw = [_deep_merge(j, by_id.pop(j.get("id"), {})) if isinstance(j, dict) else j for j in raw] + list(by_id.values())
    jobs = [
        JobDef(id=str(j["id"]), schedule=str(j["schedule"]), enabled=bool(j.get("enabled", True)),
               params=dict(j.get("params") or {}))
        for j in raw if isinstance(j, dict)
    ]
    extra_entries: dict = {}
    if overlay is not None:
        try:
            extra_entries = overlay() or {}
        except Exception:
            logger.warning("job config overlay unavailable; using the YAML", exc_info=True)
    for job in jobs:
        entry = extra_entries.get(job.id)
        if isinstance(entry, dict):
            job.enabled = bool(entry.get("enabled", job.enabled))
            job.schedule = str(entry.get("schedule", job.schedule))
            if isinstance(entry.get("params"), dict):
                job.params = dict(entry["params"])
        flag = env.get(f"CRON_{job.id.upper().replace('-', '_')}_ENABLED")
        if flag is not None:
            job.enabled = flag.strip().lower() in ("1", "true", "yes", "on")
    return jobs


# -- when is a job due ---------------------------------------------------------------
def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def previous_fire(schedule: str, now: datetime) -> datetime:
    """The latest scheduled time at or before `now` (UTC)."""
    now = _utc(now)
    if croniter.match(schedule, now.replace(second=0, microsecond=0)):
        return now.replace(second=0, microsecond=0)
    return _utc(croniter(schedule, now).get_prev(datetime))


def is_due(schedule: str, now: datetime, last_started: datetime | None, *, max_late: timedelta) -> bool:
    fire = previous_fire(schedule, now)
    if fire < _utc(now) - max_late:
        return False
    return last_started is None or _utc(last_started) < fire


# -- running -------------------------------------------------------------------------
Handler = Callable[[dict[str, Any]], "int | None"]


class Scheduler:
    """Runs due jobs (`run_due`) or one job now (`run`), recording each run in `log`.

    `handlers` maps job id to a function taking the job's params; it returns an exit code
    (None counts as 0) or raises. `summary()` (optional) is read after each run for a short
    note to store with it. `lock()` (optional) returns a context manager yielding True when
    this process may run jobs, so two overlapping cron containers do not both run them.
    """

    def __init__(
        self,
        jobs: Callable[[], Iterable[JobDef]] | Iterable[JobDef],
        handlers: dict[str, Handler],
        log: RunLog | None = None,
        *,
        max_late: timedelta = timedelta(days=1),
        summary: Callable[[], str | None] | None = None,
        lock: Callable[[], Any] | None = None,
    ) -> None:
        self._jobs = jobs
        self.handlers = handlers
        self.log = log
        self.max_late = max_late
        self.summary = summary
        self.lock = lock

    def jobs(self) -> list[JobDef]:
        return list(self._jobs() if callable(self._jobs) else self._jobs)

    def job(self, job_id: str) -> JobDef | None:
        return next((j for j in self.jobs() if j.id == job_id), None)

    def due(self, now: datetime | None = None) -> list[JobDef]:
        now = now or datetime.now(timezone.utc)
        out = []
        for job in self.jobs():
            if not job.enabled or job.id not in self.handlers:
                if job.enabled:
                    logger.error("No handler for job %s", job.id)
                continue
            try:
                last = self.log.last_started(job.id) if self.log else None
            except Exception:
                logger.warning("could not read last run of %s", job.id, exc_info=True)
                continue  # better to skip once than to run twice
            if self.log is None:
                last = _utc(now) - timedelta(minutes=15)  # without a log: only this tick
            if is_due(job.schedule, now, last, max_late=self.max_late):
                out.append(job)
        return out

    def run(self, job: JobDef | str, params: dict[str, Any] | None = None) -> int:
        """Run one job now, whatever its schedule or enabled flag."""
        if isinstance(job, str):
            found = self.job(job)
            if found is None:
                logger.error("No job with id %r", job)
                return 1
            job = found
        handler = self.handlers.get(job.id)
        if handler is None:
            logger.error("No handler for job %s", job.id)
            return 1
        started, t0 = datetime.now(timezone.utc), time.monotonic()
        run = self._safe(lambda: self.log.start(job.id, started), "start", job.id) if self.log else None
        if self.summary:
            self.summary()  # clear anything left over
        code = 1
        logger.info("job %s started", job.id)
        try:
            code = int(handler({**job.params, **(params or {})}) or 0)
        except Exception:
            logger.exception("job %s failed", job.id)
        finally:
            duration = time.monotonic() - t0
            note = self.summary() if self.summary else None
            logger.info("job %s finished exit_code=%s duration_s=%.1f", job.id, code, duration)
            if self.log:
                self._safe(
                    lambda: self.log.finish(run, at=datetime.now(timezone.utc), exit_code=code, duration_s=duration, summary=note),
                    "finish", job.id,
                )
        return code

    def run_due(self, now: datetime | None = None) -> int:
        """Run every due job once, in YAML order. Exit code: the last non-zero one."""
        def go() -> int:
            exit_code = 0
            jobs = self.due(now)
            for job in jobs:
                code = self.run(job)
                exit_code = code or exit_code
            logger.info("scheduled pass: %d job(s) run", len(jobs))
            return exit_code

        if self.lock is None:
            return go()
        with self.lock() as acquired:
            if not acquired:
                logger.info("another scheduler is running; skipping this pass")
                return 0
            return go()

    @staticmethod
    def _safe(action: Callable[[], Any], phase: str, job_id: str) -> Any:
        try:
            return action()
        except Exception:
            logger.warning("could not record %s of job %s", phase, job_id, exc_info=True)
            return None
