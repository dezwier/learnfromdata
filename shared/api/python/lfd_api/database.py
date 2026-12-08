"""The app's Postgres: one engine with the studio's pool, the session dependency, the readiness ping.

SQLite (tests, local) gets a plain engine. Sessions are SQLModel's when it is installed.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Iterator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

logger = logging.getLogger(__name__)


def normalize_url(url: str) -> str:
    """``postgres://`` (Railway, Heroku) as SQLAlchemy wants it: ``postgresql://``."""
    return "postgresql://" + url[len("postgres://") :] if url.startswith("postgres://") else url


def _session_class():
    try:
        from sqlmodel import Session
    except ImportError:  # pragma: no cover - plain SQLAlchemy apps
        from sqlalchemy.orm import Session
    return Session


class Database:
    """``Database(settings.database_url)``; then ``engine``, ``get_session``, ``init_db``, ``check_connection``.

    - ``pool_recycle`` (seconds) and ``pool_timeout`` as the app needs them (Postgres only).
    - ``safe_close``: a session whose connection died mid-request (client gone, statement
      timeout, SSL drop) is invalidated instead of raising on close.
    """

    def __init__(
        self,
        url: str,
        *,
        pool_size: int = 10,
        max_overflow: int = 20,
        pool_recycle: int = 3600,
        pool_timeout: Optional[float] = None,
        safe_close: bool = False,
        metadata: Any = None,
    ) -> None:
        self.url = normalize_url(url or "")
        self.is_sqlite = self.url.startswith("sqlite")
        self._metadata = metadata
        if self.is_sqlite:
            self.engine = create_engine(self.url, echo=False, connect_args={"check_same_thread": False})
        else:
            options: dict[str, Any] = dict(
                pool_pre_ping=True, pool_size=pool_size, max_overflow=max_overflow, pool_recycle=pool_recycle
            )
            if pool_timeout is not None:
                options["pool_timeout"] = pool_timeout
            self.engine = create_engine(self.url, echo=False, **options)
        session_class = _session_class()
        engine = self.engine

        def get_session() -> Iterator[Any]:
            """FastAPI dependency: one session per request."""
            session = session_class(engine)
            try:
                yield session
            finally:
                if safe_close:
                    close_quietly(session)
                else:
                    session.close()

        # A plain function (not a bound method), so it works as a key in app.dependency_overrides.
        self.get_session = get_session

    @property
    def metadata(self):
        if self._metadata is not None:
            return self._metadata
        from sqlmodel import SQLModel

        return SQLModel.metadata

    def init_db(self) -> None:
        """Create the tables of the registered models (tests, SQLite). Production uses Alembic."""
        self.metadata.create_all(self.engine)

    def ping(self) -> None:
        """``SELECT 1``; raises when the database does not answer."""
        with self.engine.connect() as connection:
            connection.execute(text("SELECT 1"))

    async def check_connection(self, timeout: float = 3.0) -> tuple[bool, str]:
        """For ``/ready``: ``(ok, message)``. SQLite is always ready. Runs off the event loop."""
        if not self.url or self.is_sqlite:
            return True, ""
        try:
            await asyncio.wait_for(asyncio.get_event_loop().run_in_executor(None, self.ping), timeout=timeout)
            return True, ""
        except asyncio.TimeoutError:
            return False, "database timeout"
        except Exception as error:  # noqa: BLE001 - reported as not ready
            return False, str(error)


def close_quietly(session) -> None:
    """Close a session; if its connection is already gone, invalidate it instead of raising."""
    try:
        session.close()
    except OperationalError as error:
        logger.warning("Session close failed (stale DB connection): %s", error)
        _invalidate(session)
    except Exception as error:  # noqa: BLE001
        logger.warning("Session close failed: %s", error)
        _invalidate(session)


def _invalidate(session) -> None:
    try:
        session.invalidate()
    except Exception:  # noqa: BLE001
        pass
