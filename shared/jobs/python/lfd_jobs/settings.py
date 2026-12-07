"""Scheduled-job settings edited in the admin: one row per job that differs from crons.yaml.

The scheduler reads them as `load_jobs(..., overlay=settings.overlay)`; the shared admin
(lfd-admin) writes them. The app creates the table in a migration:

    from lfd_jobs.settings import cron_settings_table
    cron_settings_table(MetaData()).create(op.get_bind(), checkfirst=True)

A missing table reads as no settings (load_jobs logs and ignores overlay errors), so the jobs
keep running from the YAML until the migration is in.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, Column, DateTime, MetaData, String, Table, delete, insert, select, update
from sqlalchemy.engine import Engine

TABLE = "lfd_cron_settings"


def cron_settings_table(metadata: MetaData) -> Table:
    return Table(
        TABLE,
        metadata,
        Column("job_id", String(100), primary_key=True),
        Column("enabled", Boolean, nullable=False),
        Column("schedule", String(100), nullable=False),
        Column("params", JSON, nullable=False),
        Column("updated_at", DateTime(timezone=True), nullable=False),
    )


class SqlCronSettings:
    """`overlay()` for load_jobs, and `put` / `delete` for the admin."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.table = cron_settings_table(MetaData())

    def overlay(self) -> dict[str, dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(self.table)).all()
        return {r.job_id: {"enabled": bool(r.enabled), "schedule": r.schedule, "params": dict(r.params or {})} for r in rows}

    def put(self, job_id: str, entry: dict[str, Any]) -> None:
        values = {
            "enabled": bool(entry["enabled"]),
            "schedule": str(entry["schedule"]),
            "params": dict(entry.get("params") or {}),
            "updated_at": datetime.now(timezone.utc),
        }
        with self.engine.begin() as conn:
            done = conn.execute(update(self.table).where(self.table.c.job_id == job_id).values(**values)).rowcount
            if not done:
                conn.execute(insert(self.table).values(job_id=job_id, **values))

    def delete(self, job_id: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(delete(self.table).where(self.table.c.job_id == job_id))
