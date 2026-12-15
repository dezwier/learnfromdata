"""ASGI middleware that checks the App Check token of every request, and rejects requests
without a valid one on the paths it enforces, once enforcement is switched on.

Two steps, so no one is locked out by surprise:

1. Report (the default): every request is checked and counted (valid, missing, invalid),
   nothing is rejected. A summary goes to the log once an hour.
2. Enforce: with APP_CHECK_ENFORCE=1, requests to the `enforce` prefixes without a valid
   token get a 403 with code `app_check_failed`. Everything else is still only counted.

A 403, not a 401: the apps' client refreshes the session on a 401, which can't help here.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger("lfd_app_check")
# The apps don't configure logging (only uvicorn's own loggers print), so the hourly summary
# would be dropped: this logger prints its INFO lines to stderr itself, once.
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

HEADER = "x-firebase-appcheck"
ALWAYS_EXEMPT = ("/health", "/ready", "/docs", "/redoc", "/openapi.json")


def enforcing() -> bool:
    """APP_CHECK_ENFORCE is 1, true or yes."""
    return os.environ.get("APP_CHECK_ENFORCE", "").strip().lower() in ("1", "true", "yes")


@dataclass
class Stats:
    """Counts since `since` (a time.time()); reset after each hourly summary."""

    since: float = field(default_factory=time.time)
    valid: int = 0
    missing: int = 0
    invalid: int = 0
    rejected: int = 0

    @property
    def total(self) -> int:
        return self.valid + self.missing + self.invalid

    def summary(self) -> str:
        share = f"{100 * self.valid / self.total:.0f}% valid" if self.total else "no requests"
        return (f"App Check, last {max(1, round((time.time() - self.since) / 60))} min: "
                f"{self.valid} valid, {self.missing} missing, {self.invalid} invalid ({share}); "
                f"{self.rejected} rejected")


def _firebase_verify(token: str) -> dict:
    """Firebase Admin's check of the token's signature, project and expiry. The Firebase app is
    the one lfd-account starts (FIREBASE_SERVICE_ACCOUNT_JSON, else default credentials)."""
    import firebase_admin
    from firebase_admin import app_check, credentials

    if not firebase_admin._apps:
        raw = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
        try:
            firebase_admin.initialize_app(credentials.Certificate(json.loads(raw)) if raw else None)
        except ValueError:
            # lfd-account (sign-in) started it meanwhile, on another thread: use that one
            if not firebase_admin._apps:
                raise
    return app_check.verify_token(token)


def _rule(entry: str) -> tuple[frozenset[str] | None, re.Pattern[str]]:
    """"/prefix" (any method) or "POST,PUT /prefix" -> (methods or None, prefix pattern).
    A `*` in the prefix stands for one path segment: "/api/v1/activities/*/media"."""
    methods, _, prefix = entry.strip().rpartition(" ")
    names = frozenset(m.strip().upper() for m in methods.split(",") if m.strip())
    pattern = re.compile("[^/]+".join(re.escape(part) for part in prefix.split("*")))
    return (names or None, pattern)


def _matches(rules, method: str, path: str) -> bool:
    return any((methods is None or method.upper() in methods) and pattern.match(path)
               for methods, pattern in rules)


class AppCheck:
    """`app.add_middleware(AppCheck, enforce=["/api/v1/generate", …])`.

    - `enforce`: path prefixes that need a valid token once APP_CHECK_ENFORCE=1 (or
      `enforce_now=True`, for tests). All other paths are only counted.
    - `exempt`: path prefixes never checked nor counted (webhooks from stores, the website's
      forms). Health, readiness, the docs and CORS preflights are always exempt.

    An entry can name methods before the prefix, to leave the reads under a path alone:
    `"POST /api/v1/nodes"`, `"POST,PUT /api/v1/me/photo"`. A `*` stands for one path segment:
    `"POST /api/v1/activities/*/media"`.
    - `verify(token) -> claims`: raises on a bad token. Defaults to Firebase Admin.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        enforce: Iterable[str] = (),
        exempt: Iterable[str] = (),
        enforce_now: bool | None = None,
        verify: Callable[[str], dict] = _firebase_verify,
        report_every: float = 3600,
        clock: Callable[[], float] = time.time,
    ):
        self.app = app
        self.enforce = [_rule(entry) for entry in enforce]
        self.exempt = [_rule(entry) for entry in exempt]
        self.enforce_now = enforcing() if enforce_now is None else enforce_now
        self.verify = verify
        self.report_every = report_every
        self.clock = clock
        self.stats = Stats(since=clock())
        self._valid: dict[str, float] = {}  # token -> expiry, so a token is verified once
        self._lock = threading.Lock()
        if self.enforce_now and self.enforce:
            logger.info("App Check enforced on %s", ", ".join(enforce))

    def enforced(self, path: str, method: str = "GET") -> bool:
        return self.enforce_now and _matches(self.enforce, method, path)

    async def check(self, token: str | None) -> str:
        """'valid', 'missing' or 'invalid'."""
        if not token:
            return "missing"
        now = self.clock()
        if self._valid.get(token, 0) > now:
            return "valid"
        try:
            claims = await run_in_threadpool(self.verify, token)
        except Exception as exc:  # expired, forged, another project, Firebase unreachable
            logger.info("App Check token rejected: %s", exc)
            return "invalid"
        with self._lock:
            if len(self._valid) > 10_000:
                self._valid = {t: exp for t, exp in self._valid.items() if exp > now}
            self._valid[token] = float(claims.get("exp", now + 300))
        return "valid"

    def _count(self, outcome: str, rejected: bool) -> None:
        with self._lock:
            setattr(self.stats, outcome, getattr(self.stats, outcome) + 1)
            self.stats.rejected += rejected
            if self.clock() - self.stats.since >= self.report_every:
                logger.info(self.stats.summary())
                self.stats = Stats(since=self.clock())

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if (scope["type"] != "http" or scope.get("method") == "OPTIONS"
                or path in ALWAYS_EXEMPT or _matches(self.exempt, scope.get("method", ""), path)):
            await self.app(scope, receive, send)
            return
        token = next((v.decode("latin-1") for k, v in scope.get("headers", []) if k == HEADER.encode()), None)
        outcome = await self.check(token)
        reject = outcome != "valid" and self.enforced(path, scope.get("method", ""))
        self._count(outcome, reject)
        if reject:
            response = JSONResponse(
                status_code=403,
                content={"detail": "This request did not come from the official app. Update the app and try again.",
                         "code": "app_check_failed"},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
