"""Request limits per client: in-memory sliding windows, one count per rule and client.

A client is the signed-in user when the app's `key` function names one, else the caller's IP
(Railway's `X-Real-IP`). Counts live in the process: with one replica per app (the norm here)
that is the whole picture; with more, each replica counts on its own.
"""
from __future__ import annotations

import math
import time
import weakref
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

ALWAYS_EXEMPT = ("/health", "/ready", "/docs", "/redoc", "/openapi.json")


@dataclass(frozen=True)
class Rule:
    """At most `limit` requests per `window` seconds for paths starting with `prefix`.
    The longest matching prefix wins; `limit=None` means not limited."""

    prefix: str
    limit: int | None
    window: int = 60


def too_many_requests(detail: str, retry_after: int, *, code: str = "rate_limited") -> JSONResponse:
    """The apps' one 429: `{"detail", "code", "retry_after"}` and a Retry-After header."""
    retry_after = max(1, int(retry_after))
    return JSONResponse(
        status_code=429,
        content={"detail": detail, "code": code, "retry_after": retry_after},
        headers={"Retry-After": str(retry_after)},
    )


def bearer_user(decode: Callable[[str], object]) -> Callable[[Request], str | None]:
    """A `key` for RateLimit: the user in the request's bearer token. `decode(token)` is the
    app's own JWT check, returning the payload (its `sub` is used), the user id, or None, or
    raising when the token is not valid. Only the signature is checked, no database."""

    def key(request: Request) -> str | None:
        auth = request.headers.get("authorization", "")
        if auth[:7].lower() != "bearer ":
            return None
        found = decode(auth[7:].strip())
        if isinstance(found, dict):
            found = found.get("sub")
        return None if found is None else str(found)

    return key


def client_ip(request: Request) -> str:
    """The caller's IP: Railway's edge sets X-Real-IP; else the last X-Forwarded-For hop; else the socket."""
    real = request.headers.get("x-real-ip", "").strip()
    if real:
        return real
    forwarded = [part.strip() for part in request.headers.get("x-forwarded-for", "").split(",") if part.strip()]
    if forwarded:
        return forwarded[-1]
    return request.client.host if request.client else "unknown"


class _Windows:
    """Timestamps per bucket, never more than the bucket's limit of them."""

    def __init__(self, clock: Callable[[], float]):
        self._clock = clock
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._swept = clock()

    def hit(self, bucket: tuple[str, str], limit: int, window: int) -> tuple[bool, int, int]:
        """Count one request. Returns (allowed, remaining, seconds until a slot frees)."""
        now = self._clock()
        self._sweep(now, window)
        hits = self._hits.setdefault(bucket, deque())
        while hits and hits[0] <= now - window:
            hits.popleft()
        if len(hits) >= limit:
            return False, 0, math.ceil(hits[0] + window - now)
        hits.append(now)
        return True, limit - len(hits), 0

    def _sweep(self, now: float, window: int) -> None:
        """Drop clients that went quiet, once a minute, so memory follows active clients only."""
        if now - self._swept < 60:
            return
        self._swept = now
        horizon = max(window, 3600)
        for bucket in [b for b, hits in self._hits.items() if not hits or hits[-1] <= now - horizon]:
            del self._hits[bucket]


class RateLimit:
    """ASGI middleware: `app.add_middleware(RateLimit, rules=[…], default=Rule("", 300))`.

    - `rules`: per path prefix; requests outside every rule fall under `default`.
    - `key(request) -> str | None`: who is calling (e.g. the user id from the token); None
      falls back to the IP. Keep it cheap: it runs on every request.
    - `exempt(request) -> bool`: requests never counted (reads that cost nothing, say).
      Health, readiness and the docs are never counted.
    """

    _instances: "weakref.WeakSet[RateLimit]" = weakref.WeakSet()

    @classmethod
    def reset_all(cls) -> None:
        """Forget every count (tests share one app across tests)."""
        for limiter in list(cls._instances):
            limiter._windows = _Windows(limiter._windows._clock)

    def __init__(
        self,
        app: ASGIApp,
        *,
        rules: Iterable[Rule] = (),
        default: Rule | None = Rule("", 300, 60),
        key: Callable[[Request], str | None] | None = None,
        exempt: Callable[[Request], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.app = app
        self.rules = sorted(rules, key=lambda rule: len(rule.prefix), reverse=True)
        self.default = default
        self.key = key
        self.exempt = exempt
        self._windows = _Windows(clock)
        RateLimit._instances.add(self)

    def rule_for(self, path: str) -> Rule | None:
        for rule in self.rules:
            if path.startswith(rule.prefix):
                return rule
        return self.default

    def _client(self, request: Request) -> str:
        if self.key is not None:
            try:
                user = self.key(request)
            except Exception:  # an unreadable token is just an anonymous caller
                user = None
            if user:
                return f"user:{user}"
        return f"ip:{client_ip(request)}"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") == "OPTIONS" or scope["path"] in ALWAYS_EXEMPT:
            await self.app(scope, receive, send)
            return
        rule = self.rule_for(scope["path"])
        request = Request(scope)
        if rule is None or rule.limit is None or (self.exempt is not None and self.exempt(request)):
            await self.app(scope, receive, send)
            return
        allowed, remaining, retry_after = self._windows.hit(
            (rule.prefix, self._client(request)), rule.limit, rule.window)
        if not allowed:
            response = too_many_requests(
                f"Too many requests: at most {rule.limit} per {rule.window} seconds.", retry_after)
            response.headers["X-RateLimit-Limit"] = str(rule.limit)
            response.headers["X-RateLimit-Remaining"] = "0"
            await response(scope, receive, send)
            return

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-ratelimit-limit", str(rule.limit).encode()))
                headers.append((b"x-ratelimit-remaining", str(remaining).encode()))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
