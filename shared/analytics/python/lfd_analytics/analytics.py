"""Product analytics in the app's own Postgres: a few named events, and what the admin shows.

Table `lfd_events`, created by the app in a migration with `analytics_tables(MetaData())`. Each
row is one thing a person did (`app_open`, `lesson_done`), with the signed-in user's id or, before
sign-in, the install's random id. No names, emails or free text: `props` holds a few small values.

The admin's figures (active users, weekly retention, top events) are computed here from distinct
(person, day) pairs, so they work the same on Postgres and on SQLite in tests.
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    delete,
    func,
    insert,
    select,
)
from sqlalchemy.engine import Engine

log = logging.getLogger("lfd_analytics")

TABLE = "lfd_events"
NAME = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
MAX_PROPS_BYTES = 1000
MAX_BATCH = 50
APP_OPEN = "app_open"

# Who did it: the user's id, or "i:<install id>" before sign-in.
INSTALL_PREFIX = "i:"


class AnalyticsError(ValueError):
    """An event the module refuses (bad name, props too big); the message says why."""


def analytics_tables(metadata: MetaData) -> Table:
    """The events table, attached to `metadata` (pass the app's own for Alembic)."""
    if TABLE in metadata.tables:
        return metadata.tables[TABLE]
    return Table(
        TABLE,
        metadata,
        Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
        Column("who", String(80), nullable=False),
        Column("name", String(48), nullable=False),
        Column("at", DateTime(timezone=True), nullable=False),
        Column("props", Text, nullable=True),  # JSON, at most MAX_PROPS_BYTES
        Column("platform", String(16), nullable=True),
        Column("app_version", String(32), nullable=True),
        Index("ix_lfd_events_at", "at"),
        Index("ix_lfd_events_who_at", "who", "at"),
        Index("ix_lfd_events_name_at", "name", "at"),
    )


def who_of(user_id: Any = None, install_id: str | None = None) -> str | None:
    """The `who` of an event: the user when signed in, else the install, else None."""
    if user_id is not None and str(user_id) != "":
        return str(user_id)[:80]
    if install_id:
        return (INSTALL_PREFIX + str(install_id))[:80]
    return None


def _utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _day(value: Any) -> date:
    if isinstance(value, datetime):
        return _utc(value).date()
    if isinstance(value, date):
        return value
    return datetime.fromisoformat(str(value)).date()


def _moment(value: Any) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))


def bucket_key(value: Any, unit: str = "day") -> str:
    """A day or hour as the database gave it, as "2026-12-09" or "2026-12-09T14"."""
    if unit == "hour":
        if isinstance(value, datetime):
            return value.strftime("%Y-%m-%dT%H")
        if isinstance(value, date):
            return value.isoformat() + "T00"
        return str(value)[:13].replace(" ", "T")
    if isinstance(value, datetime):
        return value.date().isoformat()
    return value.isoformat() if isinstance(value, date) else str(value)[:10]


def _monday(day: date) -> date:
    return day - timedelta(days=day.weekday())


@dataclass
class Analytics:
    """The app's analytics. `today` is a function, for tests."""

    engine: Engine
    metadata: MetaData | None = None
    today: Callable[[], date] = lambda: datetime.now(timezone.utc).date()

    def __post_init__(self) -> None:
        self.table = analytics_tables(self.metadata if self.metadata is not None else MetaData())

    def create(self) -> None:
        """Creates the table if it is missing (tests, scripts); apps use a migration."""
        self.table.create(self.engine, checkfirst=True)

    # ------------------------------------------------------------------ recording

    def clean(self, name: str, props: dict[str, Any] | None = None) -> tuple[str, str | None]:
        """The event's name and its props as JSON, or AnalyticsError."""
        if not isinstance(name, str) or not NAME.match(name):
            raise AnalyticsError(f"event name {name!r}: lower case letters, digits and _, at most 48")
        if props is None or props == {}:
            return name, None
        if not isinstance(props, dict):
            raise AnalyticsError(f"{name}: props must be an object")
        for key, value in props.items():
            if not isinstance(value, (str, int, float, bool)) and value is not None:
                raise AnalyticsError(f"{name}: prop {key!r} must be a string, number or true/false")
        text = json.dumps(props, separators=(",", ":"), sort_keys=True)
        if len(text.encode()) > MAX_PROPS_BYTES:
            raise AnalyticsError(f"{name}: props are larger than {MAX_PROPS_BYTES} bytes")
        return name, text

    def track(
        self,
        who: Any,
        name: str,
        props: dict[str, Any] | None = None,
        *,
        at: datetime | None = None,
        platform: str | None = None,
        app_version: str | None = None,
    ) -> None:
        """Records one event from the server (a lesson done, a purchase verified). A bad name or
        props raise AnalyticsError (a mistake in the app); a database error is logged and
        swallowed, so recording never breaks the request it is part of."""
        self.clean(name, props)
        try:
            self.record(str(who), [{"name": name, "props": props, "at": at}], platform=platform, app_version=app_version)
        except AnalyticsError:
            raise
        except Exception:
            log.warning("lfd_analytics: %s not recorded", name, exc_info=True)

    def record(
        self,
        who: str,
        events: Iterable[dict[str, Any]],
        *,
        platform: str | None = None,
        app_version: str | None = None,
    ) -> int:
        """Records a batch for one person; every event is checked first, so a bad one saves none."""
        now = datetime.now(timezone.utc)
        rows = []
        for event in events:
            name, props = self.clean(event.get("name"), event.get("props"))
            at = _utc(event.get("at"))
            # A phone's clock can be off; an event is never from the future, nor from long ago.
            if at > now + timedelta(minutes=5) or at < now - timedelta(days=7):
                at = now
            rows.append({
                "who": who[:80], "name": name, "at": at, "props": props,
                "platform": (platform or None) and platform[:16],
                "app_version": (app_version or None) and app_version[:32],
            })
        if len(rows) > MAX_BATCH:
            raise AnalyticsError(f"at most {MAX_BATCH} events at once")
        if rows:
            with self.engine.begin() as conn:
                conn.execute(insert(self.table), rows)
        return len(rows)

    def forget(self, who: Any) -> int:
        """Deletes everything recorded for one person (account deletion)."""
        with self.engine.begin() as conn:
            return conn.execute(delete(self.table).where(self.table.c.who == str(who))).rowcount or 0

    # ------------------------------------------------------------------ reading

    def _days(self, since: date) -> dict[str, set[date]]:
        """{who: days active} since `since` (UTC days), from distinct (who, day) pairs."""
        t = self.table
        start = datetime(since.year, since.month, since.day, tzinfo=timezone.utc)
        day = self._day_expr()
        q = select(t.c.who, day).where(t.c.at >= start).group_by(t.c.who, day)
        out: dict[str, set[date]] = defaultdict(set)
        with self.engine.connect() as conn:
            for who, d in conn.execute(q):
                out[who].add(_day(d))
        return out

    def _day_expr(self):
        """The UTC day of `at`. Postgres' date(timestamptz) takes the session's time zone."""
        at = self.table.c.at
        if self.engine.dialect.name == "postgresql":
            return func.date(func.timezone("UTC", at))
        return func.date(at)

    def _first_seen(self, whos: Iterable[str] | None = None) -> dict[str, date]:
        t = self.table
        q = select(t.c.who, func.min(t.c.at)).group_by(t.c.who)
        with self.engine.connect() as conn:
            return {who: _day(first) for who, first in conn.execute(q)}

    def _bucket_expr(self, unit: str):
        """The UTC day or hour of `at` ("day" or "hour")."""
        if unit != "hour":
            return self._day_expr()
        at = self.table.c.at
        if self.engine.dialect.name == "postgresql":
            return func.date_trunc("hour", func.timezone("UTC", at))
        return func.strftime("%Y-%m-%dT%H", at)

    def activity(self, start: datetime, end: datetime, unit: str = "day") -> dict[str, Any]:
        """People with an event from `start` up to `end`, per UTC day or hour (`unit`): everyone
        and the signed-in ones, as {bucket: people} with buckets "2026-12-09" or "2026-12-09T14",
        and how many different people that is over the whole window."""
        t = self.table
        bucket = self._bucket_expr(unit)
        q = select(t.c.who, bucket).where(t.c.at >= _utc(start), t.c.at < _utc(end)).group_by(t.c.who, bucket)
        people: dict[str, int] = defaultdict(int)
        signed_in: dict[str, int] = defaultdict(int)
        whos: set[str] = set()
        with self.engine.connect() as conn:
            for who, value in conn.execute(q):
                key = bucket_key(value, unit)
                people[key] += 1
                if not who.startswith(INSTALL_PREFIX):
                    signed_in[key] += 1
                whos.add(who)
        return {
            "people": dict(people), "signed_in": dict(signed_in), "total_people": len(whos),
            "total_signed_in": sum(1 for w in whos if not w.startswith(INSTALL_PREFIX)),
        }

    def people(self, start: datetime, end: datetime) -> dict[str, dict[str, Any]]:
        """The signed-in people with an event from `start` up to `end`:
        {who: {events, days (UTC days with one), last (the latest, UTC)}}."""
        t = self.table
        q = (select(t.c.who, func.count(), func.count(self._day_expr().distinct()), func.max(t.c.at))
             .where(t.c.at >= _utc(start), t.c.at < _utc(end), ~t.c.who.like(INSTALL_PREFIX + "%"))
             .group_by(t.c.who))
        with self.engine.connect() as conn:
            return {who: {"events": n, "days": days, "last": _utc(_moment(last))}
                    for who, n, days, last in conn.execute(q)}

    def active(self, days: int = 30, signed_in_only: bool = False) -> dict[str, Any]:
        """Active people per day for the last `days`, and DAU / WAU / MAU as of today."""
        today = self.today()
        since = today - timedelta(days=max(days, 30) - 1)
        per = self._days(since)
        if signed_in_only:
            per = {w: d for w, d in per.items() if not w.startswith(INSTALL_PREFIX)}
        counts: dict[date, int] = defaultdict(int)
        for ds in per.values():
            for d in ds:
                counts[d] += 1
        first = today - timedelta(days=days - 1)
        buckets = [{"date": (first + timedelta(days=i)).isoformat(), "users": counts.get(first + timedelta(days=i), 0)}
                   for i in range(days)]

        def within(n: int) -> int:
            lo = today - timedelta(days=n - 1)
            return sum(1 for ds in per.values() if any(lo <= d <= today for d in ds))

        dau, wau, mau = within(1), within(7), within(30)
        return {"buckets": buckets, "dau": dau, "wau": wau, "mau": mau,
                "stickiness": round(dau / mau, 3) if mau else None}

    def retention(self, weeks: int = 8) -> dict[str, Any]:
        """Weekly cohorts (people by the week they were first seen, Monday to Sunday, UTC) and
        the share of each that came back in week 1, 2, ... after it. Week 0 is always 100%."""
        today = self.today()
        this_week = _monday(today)
        start = this_week - timedelta(weeks=weeks - 1)
        first = self._first_seen()
        per = self._days(start)
        cohorts = []
        for k in range(weeks):
            week = start + timedelta(weeks=k)
            members = [w for w, d in first.items() if _monday(d) == week]
            shares: list[float | None] = []
            for n in range(weeks - k):
                target = week + timedelta(weeks=n)
                if not members:
                    shares.append(None)
                    continue
                back = sum(1 for w in members if any(_monday(d) == target for d in per.get(w, ())))
                shares.append(round(back / len(members), 3))
            cohorts.append({"week": week.isoformat(), "size": len(members), "shares": shares,
                            "complete": week + timedelta(weeks=1) <= today})
        return {"cohorts": cohorts}

    def events(self, days: int = 7) -> dict[str, Any]:
        """Each event name of the last `days`: how often, by how many people, and the same
        for the `days` before, to compare."""
        t = self.table
        today = self.today()
        cut = datetime(today.year, today.month, today.day, tzinfo=timezone.utc) + timedelta(days=1)
        lo, mid = cut - timedelta(days=2 * days), cut - timedelta(days=days)

        def window(a: datetime, b: datetime) -> dict[str, tuple[int, int]]:
            q = (select(t.c.name, func.count(), func.count(t.c.who.distinct()))
                 .where(t.c.at >= a, t.c.at < b).group_by(t.c.name))
            with self.engine.connect() as conn:
                return {name: (n, users) for name, n, users in conn.execute(q)}

        now, before = window(mid, cut), window(lo, mid)
        items = [{"name": name, "count": now.get(name, (0, 0))[0], "users": now.get(name, (0, 0))[1],
                  "prev_count": before.get(name, (0, 0))[0], "prev_users": before.get(name, (0, 0))[1]}
                 for name in set(now) | set(before)]
        items.sort(key=lambda i: (-i["users"], -i["count"], i["name"]))
        return {"days": days, "items": items}
