"""Alembic's ``env.py`` in a few lines.

```python
from pathlib import Path
from lfd_api.migrations import load_env, run_migrations

load_env(Path(__file__).resolve().parent.parent / ".env")

from alembic import context  # noqa: E402
from app.core.database import engine  # noqa: E402
import app.models.models  # noqa: E402,F401  (registers every table)

run_migrations(context, engine)
```
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Union


def load_env(path: Union[str, Path]) -> None:
    """Load the app's ``.env`` (shell variables win) before its settings are read.

    Without ``SECRET_KEY`` the app's production checks are skipped (``ENVIRONMENT=development``),
    so migrations run where only the database is configured.
    """
    try:
        from dotenv import load_dotenv

        if Path(path).exists():
            load_dotenv(path, override=False)
    except Exception:  # noqa: BLE001 - python-dotenv is optional
        pass
    if not (os.getenv("SECRET_KEY") or "").strip():
        os.environ["ENVIRONMENT"] = "development"


def run_migrations(context, engine, metadata: Any = None, *, url: Optional[str] = None) -> None:
    """Run the migrations offline (SQL from ``url``, default the engine's) or on ``engine``.

    ``metadata`` (for autogenerate) defaults to ``SQLModel.metadata``.
    """
    if metadata is None:
        from sqlmodel import SQLModel

        metadata = SQLModel.metadata
    url = url or engine.url.render_as_string(hide_password=False)
    context.config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    if context.is_offline_mode():
        context.configure(
            url=url, target_metadata=metadata, literal_binds=True, dialect_opts={"paramstyle": "named"}
        )
        with context.begin_transaction():
            context.run_migrations()
        return
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=metadata)
        with context.begin_transaction():
            context.run_migrations()
