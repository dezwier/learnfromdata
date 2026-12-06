"""Run history in the app's own database, and a lock so one scheduler runs at a time.

The app creates the table in a migration:

    from lfd_jobs.runlog import runs_table
    runs_table(MetaData()).create(op.get_bind(), checkfirst=True)
"""

from __future__ import annotations

import hashlib
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Iterator

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    func,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine

TABLE = "lfd_job_runs"


def runs_table(metadata: MetaData) -> Table:
    return Table(
        TABLE,
        metadata,
        Column("id", String(36), primary_key=True),
        Column("job_id", String(100), nullable=False),
        Column("started_at", DateTime(timezone=True), nullable=False),
        Column("finished_at", DateTime(timezone=True)),
        Column("exit_code", Integer),
        Column("duration_s", Float),
        Column("summary", Text),
        Index("ix_lfd_job_runs_job_started", "job_id", "started_at"),
    )


class SqlRunLog:
    """`RunLog` on the `lfd_job_runs` table; keeps `keep_days` of history."""

    def __init__(self, engine: Engine, *, keep_days: int = 30) -> None:
        self.engine = engine
        self.table = runs_table(MetaData())
        self.keep = timedelta(days=keep_days)

    def last_started(self, job_id: str) -> datetime | None:
        with self.engine.connect() as conn:
            value = conn.execute(select(func.max(self.table.c.started_at)).where(self.table.c.job_id == job_id)).scalar()
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value

    def start(self, job_id: str, at: datetime) -> str:
        run_id = str(uuid.uuid4())
        with self.engine.begin() as conn:
            conn.execute(insert(self.table).values(id=run_id, job_id=job_id, started_at=at))
            conn.execute(self.table.delete().where(self.table.c.started_at < at - self.keep))
        return run_id

    def finish(self, run: str | None, *, at: datetime, exit_code: int, duration_s: float, summary: str | None) -> None:
        if run is None:
            return
        with self.engine.begin() as conn:
            conn.execute(
                update(self.table).where(self.table.c.id == run).values(
                    finished_at=at, exit_code=exit_code, duration_s=duration_s, summary=(summary or None) and summary[:2000],
                )
            )

    def recent(self, job_id: str | None = None, limit: int = 50) -> list[dict]:
        query = select(self.table).order_by(self.table.c.started_at.desc()).limit(limit)
        if job_id:
            query = query.where(self.table.c.job_id == job_id)
        with self.engine.connect() as conn:
            return [dict(row._mapping) for row in conn.execute(query)]


@contextmanager
def advisory_lock(engine: Engine, name: str) -> Iterator[bool]:
    """Postgres session lock: yields True when this process holds it (other databases: True)."""
    if engine.dialect.name != "postgresql":
        yield True
        return
    key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big", signed=True)
    with engine.connect() as conn:
        got = bool(conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": key}).scalar())
        try:
            yield got
        finally:
            if got:
                conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
                conn.commit()
