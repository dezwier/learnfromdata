"""For an app's ``tests/conftest.py``: which database the tests use, and a clean one per test.

```python
from lfd_api.testing import test_database_url

TEST_DATABASE_URL = test_database_url("talivo")   # before anything imports the app
import app.core.config as config
config.settings.database_url = TEST_DATABASE_URL

from lfd_api.testing import clear_database
from app.core.database import engine

@pytest.fixture(autouse=True)
def _clean_database():
    clear_database(engine)   # reset_database(engine) when a test changes the schema
```
"""
from __future__ import annotations

import os
import tempfile
from typing import Any


def test_database_url(name: str) -> str:
    """Postgres when ``TEST_DATABASE_URL`` is set (CI), else a fresh SQLite file ``<name>_test.db``.

    Also sets test defaults for ``DATABASE_URL``, ``SECRET_KEY`` and ``ENVIRONMENT=development``
    (no production checks). Call it before the app's settings are imported.
    """
    postgres = os.environ.get("TEST_DATABASE_URL", "").replace("postgres://", "postgresql://", 1)
    os.environ.setdefault("DATABASE_URL", postgres or "sqlite:///:memory:")
    os.environ.setdefault("SECRET_KEY", "test-secret-key-for-pytest")
    os.environ.setdefault("ENVIRONMENT", "development")
    if postgres:
        return postgres
    # A file, not :memory:, so every connection (the app's and the tests') sees the same database.
    path = os.path.join(tempfile.gettempdir(), f"{name}_test.db")
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass
    return f"sqlite:///{path}"


test_database_url.__test__ = False  # not a test, whatever pytest thinks of its name


def reset_database(engine, metadata: Any = None) -> None:
    """Drop and create every table (``SQLModel.metadata`` by default), then drop pooled connections."""
    if metadata is None:
        from sqlmodel import SQLModel

        metadata = SQLModel.metadata
    metadata.drop_all(engine)
    metadata.create_all(engine)
    # SQLite's pooled connections can keep the old schema (PRAGMA, inspect) after drop/create.
    engine.dispose()


_created: set[tuple[str, int]] = set()


def clear_database(engine, metadata: Any = None) -> None:
    """Empty every table, as ``reset_database`` leaves them, at a fraction of its cost.

    The first call per engine drops and creates the tables; later calls delete the rows and
    restart the id sequences, with no DDL (dropping and creating ~50 tables before every test
    was most of a suite's time). For suites that do not change the schema in a test.
    """
    if metadata is None:
        from sqlmodel import SQLModel

        metadata = SQLModel.metadata
    key = (str(engine.url), id(metadata))
    if key not in _created:
        reset_database(engine, metadata)
        _created.add(key)
        return
    from sqlalchemy import inspect, text

    with engine.begin() as conn:
        for table in reversed(metadata.sorted_tables):
            conn.execute(table.delete())
        if engine.dialect.name == "postgresql":
            conn.execute(text(
                "SELECT setval(format('%I.%I', schemaname, sequencename)::regclass, start_value, false) "
                "FROM pg_sequences WHERE schemaname = current_schema() AND last_value IS NOT NULL"
            ))
        elif engine.dialect.name == "sqlite" and inspect(conn).has_table("sqlite_sequence"):
            conn.execute(text("DELETE FROM sqlite_sequence"))
