"""What every app's API answers besides its own routes: ``/``, ``/health`` and ``/ready``."""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Optional


def add_health_routes(
    app,
    name: str,
    *,
    check_connection: Callable[[], Awaitable[tuple[bool, str]]],
    health: Optional[Callable[[], dict[str, Any]]] = None,
) -> None:
    """``GET /`` (name and docs), ``GET /health`` (the process is up; ``health()`` adds fields)
    and ``GET /ready`` (503 with the reason while the database does not answer).

    ``check_connection`` is ``Database.check_connection``.
    """
    from fastapi import HTTPException

    extra = health  # the route keeps the name "health" (its OpenAPI operation id)

    @app.get("/")
    async def root():
        return {"message": name, "status": "running", "docs": {"swagger": "/docs", "redoc": "/redoc"}}

    @app.get("/health")
    async def health():  # noqa: F811
        return {"status": "healthy", **(extra() if extra else {})}

    @app.get("/ready")
    async def ready():
        ok, message = await check_connection()
        if not ok:
            raise HTTPException(status_code=503, detail=message)
        return {"status": "ready"}


def is_development(environment: Optional[str]) -> bool:
    """``ENVIRONMENT`` is development, dev or local."""
    return (environment or "production").strip().lower() in ("development", "dev", "local")
