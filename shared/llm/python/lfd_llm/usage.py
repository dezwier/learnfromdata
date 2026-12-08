"""One row per OpenAI call in the app's own database: table lfd_llm_usage.

The app creates the table in a migration (`usage_table(MetaData()).create(bind, checkfirst=True)`)
or once at startup with `UsageStore.create()`. Recording never breaks the call it records.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine

from .pricing import Usage

logger = logging.getLogger(__name__)

TABLE_NAME = "lfd_llm_usage"


def usage_table(metadata: MetaData) -> Table:
    """The usage table, attached to `metadata` (pass the app's own for Alembic)."""
    if TABLE_NAME in metadata.tables:
        return metadata.tables[TABLE_NAME]
    return Table(
        TABLE_NAME,
        metadata,
        Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("feature", String(64), nullable=False),
        Column("model", String(64), nullable=False),
        Column("user_id", String(USER_ID_LENGTH), nullable=True),
        Column("input_tokens", Integer, nullable=False, default=0),
        Column("cached_tokens", Integer, nullable=False, default=0),
        Column("output_tokens", Integer, nullable=False, default=0),
        Column("images", Integer, nullable=False, default=0),
        Column("audio_seconds", Float, nullable=False, default=0.0),
        Column("cost_usd", Float, nullable=False, default=0.0),
        Index("ix_lfd_llm_usage_created_at", "created_at"),
        Index("ix_lfd_llm_usage_user_created", "user_id", "created_at"),
    )


def day_start(now: datetime | None = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    return now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)



USER_ID_LENGTH = 64  # the user_id column


def _uid(user_id: object) -> str:
    """The user id as stored: written and looked up the same way, so a long id is still counted
    (ids sharing their first 64 characters share one allowance, never escape it)."""
    return str(user_id)[:USER_ID_LENGTH]

class UsageStore:
    """Records calls and answers "how much since …" for caps and charts."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.table = usage_table(MetaData())

    def create(self) -> None:
        self.table.create(self.engine, checkfirst=True)

    def record(self, usage: Usage, *, at: datetime | None = None) -> None:
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(self.table).values(
                    created_at=at or datetime.now(timezone.utc),
                    feature=usage.feature[:64],
                    model=usage.model[:64],
                    user_id=None if usage.user_id is None else _uid(usage.user_id),
                    input_tokens=usage.input_tokens,
                    cached_tokens=usage.cached_tokens,
                    output_tokens=usage.output_tokens,
                    images=usage.images,
                    audio_seconds=usage.audio_seconds,
                    cost_usd=usage.cost_usd,
                ))
        except Exception as exc:  # a lost row must never fail the call it records
            logger.warning("LLM usage not recorded (%s %s): %s", usage.feature, usage.model, exc)

    def forget_user(self, user_id: object) -> None:
        """Account deletion: keep the cost rows, drop who made them."""
        with self.engine.begin() as conn:
            conn.execute(update(self.table).where(self.table.c.user_id == _uid(user_id)).values(user_id=None))

    def spent_usd(self, since: datetime, *, user_id: object | None = None) -> float:
        t = self.table
        query = select(func.coalesce(func.sum(t.c.cost_usd), 0.0)).where(t.c.created_at >= since)
        if user_id is not None:
            query = query.where(t.c.user_id == _uid(user_id))
        with self.engine.connect() as conn:
            return float(conn.execute(query).scalar() or 0.0)

    def tokens(self, since: datetime, *, user_id: object) -> int:
        t = self.table
        query = select(func.coalesce(func.sum(t.c.input_tokens + t.c.output_tokens), 0)).where(
            t.c.created_at >= since, t.c.user_id == _uid(user_id))
        with self.engine.connect() as conn:
            return int(conn.execute(query).scalar() or 0)

    def daily(self, days: int = 30, *, now: datetime | None = None) -> list[dict]:
        """Totals per UTC day, feature and model over the last `days` days (today included)."""
        t = self.table
        since = day_start(now) - timedelta(days=max(1, days) - 1)
        day = func.date(t.c.created_at)
        query = (
            select(
                day.label("day"), t.c.feature, t.c.model,
                func.count().label("calls"),
                func.sum(t.c.input_tokens).label("input_tokens"),
                func.sum(t.c.cached_tokens).label("cached_tokens"),
                func.sum(t.c.output_tokens).label("output_tokens"),
                func.sum(t.c.images).label("images"),
                func.sum(t.c.audio_seconds).label("audio_seconds"),
                func.sum(t.c.cost_usd).label("cost_usd"),
            )
            .where(t.c.created_at >= since)
            .group_by(day, t.c.feature, t.c.model)
            .order_by(day, t.c.feature, t.c.model)
        )
        with self.engine.connect() as conn:
            rows = conn.execute(query).mappings().all()
        return [
            {
                "day": str(r["day"])[:10], "feature": r["feature"], "model": r["model"],
                "calls": int(r["calls"]), "input_tokens": int(r["input_tokens"] or 0),
                "cached_tokens": int(r["cached_tokens"] or 0), "output_tokens": int(r["output_tokens"] or 0),
                "images": int(r["images"] or 0), "audio_seconds": round(float(r["audio_seconds"] or 0), 1),
                "cost_usd": round(float(r["cost_usd"] or 0), 6),
            }
            for r in rows
        ]
