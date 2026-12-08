"""Log lines of a job, for a live log in an admin page: `lfd_job_logs`, one row per line.

    log = JobLog(engine)
    log.append(job.id, "made 3 of 10")            # the handler, as it goes
    lines, cursor = log.read(job_id, cursor)       # the page: lines after `cursor`, the next cursor

A log is output, not state: the job's status stays on its `lfd_jobs` row. Only an app that shows
live logs creates the table, in a migration: `job_logs_table(MetaData()).create(op.get_bind(),
checkfirst=True)`. Lines are kept `keep_days` (`purge`, e.g. as a worker `Sweep`).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import Column, DateTime, Index, Integer, MetaData, String, Table, Text, insert, select
from sqlalchemy.engine import Engine

TABLE = "lfd_job_logs"


def job_logs_table(metadata: MetaData) -> Table:
    return Table(
        TABLE,
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("job_id", String(64), nullable=False),
        Column("line", Text, nullable=False),
        Column("at", DateTime(timezone=True), nullable=False),
        Index("ix_lfd_job_logs_job", "job_id", "id"),
    )


class JobLog:
    def __init__(self, engine: Engine, *, keep_days: float = 7) -> None:
        self.engine = engine
        self.table = job_logs_table(MetaData())
        self.keep = timedelta(days=keep_days)

    def append(self, job_id: str, line: str) -> None:
        with self.engine.begin() as c:
            c.execute(insert(self.table).values(job_id=job_id, line=line, at=datetime.now(timezone.utc)))

    def read(self, job_id: str, cursor: int = 0) -> tuple[list[str], int]:
        """The lines after `cursor` (0: from the start), and the cursor to pass next time."""
        t = self.table
        with self.engine.connect() as c:
            rows = c.execute(select(t.c.id, t.c.line).where(t.c.job_id == job_id, t.c.id > cursor).order_by(t.c.id)).all()
        return [r.line for r in rows], (rows[-1].id if rows else cursor)

    def purge(self) -> int:
        cutoff = datetime.now(timezone.utc) - self.keep
        with self.engine.begin() as c:
            return c.execute(self.table.delete().where(self.table.c.at < cutoff)).rowcount
