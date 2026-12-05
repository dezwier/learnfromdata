from datetime import datetime, timedelta, timezone

import pytest

from lfd_jobs import JobDef, Scheduler, is_due, load_jobs

UTC = timezone.utc
DAY = timedelta(days=1)


def at(h, m, d=13):
    return datetime(2026, 8, d, h, m, tzinfo=UTC)


def test_due_catches_up_once_whatever_the_tick():
    daily = "15 0 * * *"
    assert is_due(daily, at(0, 16), at(0, 15, d=12), max_late=DAY)  # late container start
    assert not is_due(daily, at(0, 30), at(0, 16), max_late=DAY)  # already ran this fire
    assert is_due(daily, at(0, 5), at(0, 15, d=11), max_late=DAY)  # daily tick at 00:05 still runs it
    assert not is_due(daily, at(0, 5), at(0, 15, d=12), max_late=DAY)
    assert not is_due("0 9 * * 0", at(12, 0), None, max_late=DAY)  # weekly, last fire days ago: skipped


def test_exact_minute_counts_as_the_fire():
    assert is_due("*/15 * * * *", at(0, 15), at(0, 0), max_late=DAY)


class MemLog:
    def __init__(self):
        self.runs = []

    def last_started(self, job_id):
        times = [r["at"] for r in self.runs if r["job"] == job_id]
        return max(times) if times else None

    def start(self, job_id, at):
        self.runs.append({"job": job_id, "at": at})
        return len(self.runs) - 1

    def finish(self, run, *, at, exit_code, duration_s, summary):
        self.runs[run].update(code=exit_code, summary=summary)


def test_scheduler_runs_due_jobs_once_and_records_them():
    calls = []
    log = MemLog()
    s = Scheduler(
        [JobDef("a", "*/15 * * * *"), JobDef("b", "0 3 * * *", enabled=False), JobDef("c", "*/15 * * * *", params={"n": 2})],
        {"a": lambda p: calls.append("a"), "b": lambda p: calls.append("b"), "c": lambda p: 1 / 0},
        log,
    )
    assert s.run_due(datetime.now(UTC)) == 1  # c failed
    assert calls == ["a"] and [r["code"] for r in log.runs] == [0, 1]
    assert s.run_due(datetime.now(UTC)) == 0 and calls == ["a"]  # nothing due twice
    assert s.run("b", {"x": 1}) == 0 and calls == ["a", "b"]  # by hand, even when disabled


def test_lock_skips_the_pass_when_another_runs():
    from contextlib import contextmanager

    @contextmanager
    def busy():
        yield False

    calls = []
    s = Scheduler([JobDef("a", "* * * * *")], {"a": lambda p: calls.append(p)}, MemLog(), lock=busy)
    assert s.run_due() == 0 and calls == []


def test_load_jobs_with_overlays(tmp_path):
    base = tmp_path / "crons.yaml"
    base.write_text("jobs:\n  - id: a\n    schedule: '0 1 * * *'\n    params: {n: 1}\n  - id: b-job\n    schedule: '0 2 * * *'\n")
    extra = tmp_path / "extra.yaml"
    extra.write_text("jobs:\n  - id: a\n    schedule: '0 5 * * *'\n")
    env = {"CRON_CONFIG_PATH": str(extra), "CRON_B_JOB_ENABLED": "0"}
    jobs = load_jobs(base, overlay=lambda: {"a": {"params": {"n": 9}}}, env=env)
    assert [(j.id, j.schedule, j.enabled, j.params) for j in jobs] == [
        ("a", "0 5 * * *", True, {"n": 9}), ("b-job", "0 2 * * *", False, {}),
    ]
    # A broken overlay (e.g. table missing) never stops the jobs.
    assert load_jobs(base, overlay=lambda: 1 / 0, env={})[0].params == {"n": 1}
