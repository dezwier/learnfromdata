"""Crash reporting for the Learn from Data apps: Sentry, errors only (see ../SPEC.md).

Free plan on purpose: no tracing, profiling or user data; off without a DSN and
in development and tests.
"""
from __future__ import annotations

import os
from typing import Any, Optional

import sentry_sdk

__all__ = ["init", "capture", "tag", "is_on"]

OFF_ENVIRONMENTS = frozenset({"development", "dev", "local", "test"})

_on = False


def init(
    dsn: Optional[str],
    *,
    app: str,
    release: Optional[str] = None,
    environment: Optional[str] = None,
) -> bool:
    """Start Sentry for ``app`` (for example ``"mesozoica-api"``). True when it is on.

    ``release`` defaults to the Railway commit; ``environment`` to the first set of
    ``SENTRY_ENVIRONMENT`` (what Railway's staging services set), ``ENVIRONMENT`` and
    ``RAILWAY_ENVIRONMENT_NAME``, else ``production``.
    """
    global _on
    environment = (
        environment
        or os.getenv("SENTRY_ENVIRONMENT")
        or os.getenv("ENVIRONMENT")
        or os.getenv("RAILWAY_ENVIRONMENT_NAME")
        or "production"
    ).strip().lower()
    if not (dsn or "").strip() or environment in OFF_ENVIRONMENTS:
        _on = False
        return False
    version = release or (os.getenv("RAILWAY_GIT_COMMIT_SHA") or "")[:12] or None
    sentry_sdk.init(
        dsn=dsn.strip(),
        environment=environment,
        release=f"{app}@{version}" if version else None,
        traces_sample_rate=0,
        # No request bodies; user data stays at Sentry's default (off). Only
        # options valid in both Sentry 2 and 3 (3 dropped send_default_pii
        # and profiles_sample_rate).
        max_request_body_size="never",
    )
    sentry_sdk.set_tag("app", app)
    _on = True
    return True


def is_on() -> bool:
    return _on


def capture(exc: BaseException) -> None:
    """Report an exception the app caught (a catch-all handler, a failed job)."""
    if _on:
        sentry_sdk.capture_exception(exc)


def tag(key: str, value: Any) -> None:
    """Tag what is reported from here on in this request or job (``request_id``, ``job``)."""
    if _on:
        sentry_sdk.get_isolation_scope().set_tag(key, value)
