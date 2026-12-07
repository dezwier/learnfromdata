"""Typed settings with code defaults, admin overrides in the app's database, and their history.

Tables `lfd_config` (the current overrides) and `lfd_config_history` (every change, resets
included), in the app's own database; the app creates them in a migration with
`config_tables(MetaData())`. Each process keeps a snapshot of the overrides and re-reads it
when it is older than `refresh_seconds`, so a change reaches every service (API, worker, cron)
within that time without Redis; the process that saved it sees it at once.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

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
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

TABLE = "lfd_config"
HISTORY_TABLE = "lfd_config_history"

Kind = Literal["int", "float", "str", "bool", "json"]
_VERSION = re.compile(r"^\d+\.\d+\.\d+$")


class ConfigError(ValueError):
    """An unknown key or a value the setting refuses; the message names the setting."""


@dataclass(frozen=True)
class Setting:
    """One setting.

    default: the value without an override, or a function returning it (env, other code).
    min / max: bounds for int and float.
    validate(value) -> value: the app's own check (raise ValueError), returning the value to store.
    display(value) -> value: what the admin shows as the current value (e.g. "all" spelled out).
    hidden: kept here but edited elsewhere (not on the Config page).
    """

    key: str
    label: str
    type: Kind
    default: Any = None
    description: str = ""
    group: str = "General"
    min: float | None = None
    max: float | None = None
    validate: Callable[[Any], Any] | None = None
    display: Callable[[Any], Any] | None = None
    hidden: bool = False

    def default_value(self) -> Any:
        return self.default() if callable(self.default) else self.default

    def clean(self, value: Any) -> Any:
        """The value to store, or ConfigError."""
        try:
            value = self._typed(value)
            if self.validate is not None:
                value = self.validate(value)
        except ConfigError:
            raise
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{self.label}: {exc}") from exc
        return value

    def _typed(self, value: Any) -> Any:
        if self.type == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.strip().lower() in ("true", "false"):
                return value.strip().lower() == "true"
            raise ValueError("must be true or false")
        if self.type in ("int", "float"):
            if isinstance(value, bool):
                raise ValueError("must be a number")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("must be a number")
            if self.type == "int":
                if number != int(number):
                    raise ValueError("must be a whole number")
                number = int(number)
            if self.min is not None and number < self.min:
                raise ValueError(f"must be at least {self.min:g}")
            if self.max is not None and number > self.max:
                raise ValueError(f"must be at most {self.max:g}")
            return number
        if self.type == "str":
            if not isinstance(value, (str, int, float)):
                raise ValueError("must be text")
            return str(value).strip()
        json.dumps(value)  # json: anything JSON can hold
        return value


def min_app_version(default: str | Callable[[], str] = "") -> Setting:
    """The setting behind force update (shared/app_update): the oldest app version that may run."""

    def check(value: str) -> str:
        if value and value != "0.0.0" and not _VERSION.match(value):
            raise ValueError("must be a version like 1.4.0, or empty")
        return value

    return Setting(
        key="min_app_version",
        label="Minimum app version",
        type="str",
        default=default,
        group="App",
        description=(
            "Oldest version that may run (x.y.z); older installs get a full-screen Update page. "
            "Empty blocks nothing. Raise it only once that version is live in both stores."
        ),
        validate=check,
    )


def config_tables(metadata: MetaData) -> tuple[Table, Table]:
    """The two tables, attached to `metadata` (pass the app's own for Alembic)."""
    if TABLE in metadata.tables:
        return metadata.tables[TABLE], metadata.tables[HISTORY_TABLE]
    current = Table(
        TABLE,
        metadata,
        Column("key", String(64), primary_key=True),
        Column("value", Text, nullable=False),  # JSON
        Column("updated_at", DateTime(timezone=True), nullable=False),
        Column("updated_by", String(255), nullable=True),
    )
    history = Table(
        HISTORY_TABLE,
        metadata,
        Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
        Column("key", String(64), nullable=False),
        Column("value", Text, nullable=True),  # JSON; NULL: reset to the default
        Column("changed_at", DateTime(timezone=True), nullable=False),
        Column("changed_by", String(255), nullable=True),
        Index("ix_lfd_config_history_key_changed", "key", "changed_at"),
    )
    return current, history


class Config:
    """An app's settings: `config.get("min_app_version")`."""

    def __init__(
        self,
        engine: Engine,
        settings: Iterable[Setting],
        *,
        refresh_seconds: float = 60,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.engine = engine
        self.settings: dict[str, Setting] = {}
        for setting in settings:
            if setting.key in self.settings:
                raise ValueError(f"Two settings named {setting.key!r}")
            self.settings[setting.key] = setting
        self.table, self.history_table = config_tables(MetaData())
        self.refresh_seconds = refresh_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._snapshot: dict[str, Any] | None = None
        self._loaded_at = 0.0

    def create(self) -> None:
        """Create both tables if missing (tests, or apps without migrations)."""
        self.table.create(self.engine, checkfirst=True)
        self.history_table.create(self.engine, checkfirst=True)

    # ---- reading --------------------------------------------------------------------------------

    def setting(self, key: str) -> Setting:
        try:
            return self.settings[key]
        except KeyError:
            raise ConfigError(f"No setting {key!r}") from None

    def get(self, key: str) -> Any:
        """The override if an admin set one, else the default."""
        setting = self.setting(key)
        overrides = self._overrides()
        return overrides[key] if key in overrides else setting.default_value()

    def refresh(self) -> None:
        """Read the overrides again on the next get (after a change made elsewhere)."""
        with self._lock:
            self._snapshot = None

    def _overrides(self) -> dict[str, Any]:
        with self._lock:
            if self._snapshot is not None and self._clock() - self._loaded_at < self.refresh_seconds:
                return self._snapshot
        try:
            rows = self._rows()
        except Exception as exc:  # no table yet (a service deployed before the migration ran)
            logger.warning("lfd-config: overrides not read, using defaults: %s", exc)
            return {}
        overrides = {key: row["value"] for key, row in rows.items()}
        with self._lock:
            self._snapshot, self._loaded_at = overrides, self._clock()
        return overrides

    def _rows(self) -> dict[str, dict[str, Any]]:
        t = self.table
        with self.engine.connect() as conn:
            rows = conn.execute(select(t.c.key, t.c.value, t.c.updated_at, t.c.updated_by)).all()
        out: dict[str, dict[str, Any]] = {}
        for key, value, at, by in rows:
            try:
                out[key] = {"value": json.loads(value), "updated_at": at, "updated_by": by}
            except ValueError:
                continue  # a broken row falls back to the default
        return out

    # ---- the admin ------------------------------------------------------------------------------

    def items(self, *, include_hidden: bool = False) -> list[dict[str, Any]]:
        """Every setting with its default, current value and who changed it last."""
        rows = self._rows()
        with self._lock:
            self._snapshot, self._loaded_at = {k: r["value"] for k, r in rows.items()}, self._clock()
        out = []
        for key, setting in self.settings.items():
            if setting.hidden and not include_hidden:
                continue
            row = rows.get(key)
            default = setting.default_value()
            value = row["value"] if row else default
            out.append({
                "key": key,
                "label": setting.label,
                "description": setting.description,
                "type": setting.type,
                "group": setting.group,
                "default": setting.display(default) if setting.display else default,
                "value": setting.display(value) if setting.display else value,
                "custom": row is not None,
                "min": setting.min,
                "max": setting.max,
                "updated_at": _iso(row["updated_at"]) if row else None,
                "updated_by": row["updated_by"] if row else None,
            })
        return out

    def update(self, updates: dict[str, Any], *, by: str | None = None) -> None:
        """Set several settings at once; None resets one to its default. All are checked before
        any is written, and all are written in one transaction, each with a history row."""
        cleaned = {key: None if value is None else self.setting(key).clean(value)
                   for key, value in updates.items()}
        now = datetime.now(timezone.utc)
        t, h = self.table, self.history_table
        with self.engine.begin() as conn:
            for key, value in cleaned.items():
                exists = conn.execute(select(t.c.key).where(t.c.key == key)).first() is not None
                if value is None:
                    if not exists:
                        continue
                    conn.execute(delete(t).where(t.c.key == key))
                    stored = None
                else:
                    stored = json.dumps(value, separators=(",", ":"), sort_keys=True)
                    values = {"value": stored, "updated_at": now, "updated_by": by}
                    if exists:
                        conn.execute(update(t).where(t.c.key == key).values(**values))
                    else:
                        conn.execute(insert(t).values(key=key, **values))
                conn.execute(insert(h).values(key=key, value=stored, changed_at=now, changed_by=by))
        self.refresh()

    def history(self, *, key: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """The latest changes, newest first (`value` None: reset to the default)."""
        h = self.history_table
        query = select(h.c.key, h.c.value, h.c.changed_at, h.c.changed_by).order_by(h.c.id.desc()).limit(limit)
        if key is not None:
            query = query.where(h.c.key == key)
        with self.engine.connect() as conn:
            rows = conn.execute(query).all()
        return [
            {
                "key": k,
                "label": self.settings[k].label if k in self.settings else k,
                "value": None if v is None else json.loads(v),
                "changed_at": _iso(at),
                "changed_by": by,
            }
            for k, v, at, by in rows
        ]


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)
