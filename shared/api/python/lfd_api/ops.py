"""Figures for the admin's Ops page (lfd-admin ``ops_figures``) that every API has:
database connections in use, Postgres' limit, request counts and hot-path speed.

Each figure is ``{"label", "value", "hint"}``; an app appends its own.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

_MAX_CONNECTIONS_TTL_S = 60.0
_max_connections: dict[int, tuple[float, Optional[int]]] = {}


def pool_snapshot(engine) -> dict[str, Any]:
    """``size``, ``checkedout``, ``overflow``, ``checkedin`` and ``process_limit`` (size + max overflow) of this process' pool."""
    pool = engine.pool
    try:
        size = pool.size() if hasattr(pool, "size") else None
        max_overflow = getattr(pool, "_max_overflow", None)
        process_limit = None
        if isinstance(size, int) and isinstance(max_overflow, int) and max_overflow >= 0:
            process_limit = size + max_overflow
        return {
            "size": size,
            "checkedout": pool.checkedout() if hasattr(pool, "checkedout") else None,
            "overflow": pool.overflow() if hasattr(pool, "overflow") else None,
            "checkedin": pool.checkedin() if hasattr(pool, "checkedin") else None,
            "process_limit": process_limit,
        }
    except Exception:  # noqa: BLE001
        logger.warning("Could not read SQLAlchemy pool stats", exc_info=True)
        return {"size": None, "checkedout": None, "overflow": None, "checkedin": None, "process_limit": None}


def postgres_max_connections(engine) -> Optional[int]:
    """``SHOW max_connections``, cached a minute; None on SQLite or failure."""
    if engine.dialect.name != "postgresql":
        return None
    now = time.monotonic()
    cached = _max_connections.get(id(engine))
    if cached is not None and now - cached[0] < _MAX_CONNECTIONS_TTL_S:
        return cached[1]
    from sqlalchemy import text

    try:
        with engine.connect() as connection:
            value = connection.execute(text("SHOW max_connections")).scalar()
        parsed = int(value) if value is not None else None
    except Exception:  # noqa: BLE001
        logger.warning("SHOW max_connections failed", exc_info=True)
        parsed = None
    _max_connections[id(engine)] = (now, parsed)
    return parsed


def pool_pressure(pool: dict[str, Any], *, threshold: float = 0.8) -> Optional[dict[str, str]]:
    """A warning hint when this process uses ``threshold`` or more of its connections."""
    checkedout, limit = pool.get("checkedout"), pool.get("process_limit")
    if isinstance(checkedout, int) and isinstance(limit, int) and limit > 0 and checkedout / limit >= threshold:
        return {
            "code": "pool_pressure",
            "severity": "warning",
            "message": (
                "This server is using most of its database connections. "
                "That usually means some requests are slow, not that you need more API copies. "
                "Check the speed table further down this page."
            ),
        }
    return None


def hint_figure(hint: dict[str, str]) -> dict[str, Any]:
    """A hint (``code``, ``severity``, ``message``) as a figure."""
    return {"label": hint["severity"].capitalize(), "value": hint["code"].replace("_", " "), "hint": hint["message"]}


def ops_figures(engine, *, metrics=None, connection_budget: Optional[int] = None, pool: Optional[dict] = None) -> list[dict[str, Any]]:
    """Database connections, Postgres max connections, requests since start (``metrics``,
    a ``lfd_api.requests.RequestMetrics``) and the p95 of each hot path that saw requests."""
    pool = pool if pool is not None else pool_snapshot(engine)
    limit = pool.get("process_limit") or pool.get("size")
    in_use = pool.get("checkedout")
    figures: list[dict[str, Any]] = [
        {
            "label": "Database connections",
            "value": f"{in_use if in_use is not None else '?'} / {limit or '?'}",
            "hint": "in use by this API copy",
        },
        {
            "label": "Postgres max connections",
            "value": postgres_max_connections(engine) or "?",
            "hint": f"all services together may use {connection_budget}" if connection_budget else "",
        },
    ]
    if metrics is not None:
        traffic = metrics.snapshot()
        figures.append(
            {
                "label": "Requests since start",
                "value": traffic.get("json_n", 0),
                "hint": f"{traffic.get('assets_n', 0)} file requests",
            }
        )
        for prefix, stats in metrics.hot_path_snapshot().items():
            if stats.get("n"):
                figures.append(
                    {
                        "label": f"{prefix} (p95)",
                        "value": f"{stats['p95_ms']} ms",
                        "hint": f"{stats['n']} requests, slowest {stats['max_ms']} ms",
                    }
                )
    return figures
