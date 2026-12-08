"""Request ids, request counts and hot-path latency, and the log format that carries the id.

``RequestLog`` reads (or mints) ``X-Request-ID``, echoes it, binds it for the logs and
crash reports while the request runs, counts requests (JSON and files) and keeps the
latency of the app's hot paths, in this process (reset on restart; not Prometheus).
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from collections import defaultdict, deque
from contextvars import ContextVar
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"

_current_request_id: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


def current_request_id() -> Optional[str]:
    """The id of the request being handled, None outside a request."""
    return _current_request_id.get()


def _percentile(sorted_values: list[int], p: float) -> int:
    index = int(round((p / 100.0) * (len(sorted_values) - 1)))
    return sorted_values[max(0, min(len(sorted_values) - 1, index))]


class RequestMetrics:
    """Counts of JSON and file (``/assets``) requests, and the last ``window`` durations per hot path."""

    def __init__(self, hot_paths: Iterable[str] = (), *, window: int = 200, files_prefix: str = "/assets") -> None:
        self.hot_paths = tuple(hot_paths)
        self.files_prefix = files_prefix
        self._window = window
        self._lock = Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._json_n = 0
            self._assets_n = 0
            self._hot: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=self._window))

    def kind(self, path: str) -> str:
        return "assets" if path.startswith(self.files_prefix) else "json"

    def hot_path(self, path: str) -> Optional[str]:
        """The hot path prefix ``path`` falls under, if any."""
        return next((prefix for prefix in self.hot_paths if path.startswith(prefix)), None)

    def record(self, kind: str) -> None:
        with self._lock:
            if kind == "assets":
                self._assets_n += 1
            else:
                self._json_n += 1

    def record_hot_path(self, path: str, duration_ms: int) -> None:
        key = self.hot_path(path)
        if key is not None:
            with self._lock:
                self._hot[key].append(duration_ms)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"json_n": self._json_n, "assets_n": self._assets_n}

    def hot_path_snapshot(self) -> dict[str, dict[str, Optional[int]]]:
        """Per hot path: ``n``, ``p50_ms``, ``p95_ms``, ``max_ms`` (None without samples)."""
        with self._lock:
            copied = {key: list(samples) for key, samples in self._hot.items()}
        out: dict[str, dict[str, Optional[int]]] = {}
        for prefix in self.hot_paths:
            values = sorted(copied.get(prefix, []))
            if not values:
                out[prefix] = {"n": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
                continue
            out[prefix] = {
                "n": len(values),
                "p50_ms": _percentile(values, 50),
                "p95_ms": _percentile(values, 95),
                "max_ms": values[-1],
            }
        return out


class RequestLog:
    """ASGI middleware: ``app.add_middleware(RequestLog, metrics=metrics, tag=lfd_errors.tag)``.

    - ``metrics``: a ``RequestMetrics`` to count into (optional).
    - ``tag(key, value)``: tags crash reports with ``request_id``.
    - Logs ``http request path=… status=… duration_ms=… kind=…`` for hot paths and JSON
      requests slower than ``slow_ms``. ``skip`` paths (health checks) are neither counted nor logged.
    """

    def __init__(
        self,
        app,
        *,
        metrics: Optional[RequestMetrics] = None,
        tag: Optional[Callable[[str, Any], None]] = None,
        slow_ms: int = 250,
        skip: Iterable[str] = ("/health", "/ready"),
    ) -> None:
        self.app = app
        self.metrics = metrics or RequestMetrics()
        self.tag = tag
        self.slow_ms = slow_ms
        self.skip = frozenset(skip)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = ""
        for name, value in scope.get("headers") or ():
            if name == b"x-request-id":
                incoming = value.decode("latin-1").strip()
                break
        request_id = incoming or uuid.uuid4().hex
        path = scope.get("path", "")
        token = _current_request_id.set(request_id)
        started = time.perf_counter()
        status_code = 500

        async def send_with_id(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"]
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            if self.tag is not None:
                self.tag("request_id", request_id)
            await self.app(scope, receive, send_with_id)
        finally:
            duration_ms = int((time.perf_counter() - started) * 1000)
            if path not in self.skip:
                kind = self.metrics.kind(path)
                self.metrics.record(kind)
                hot = self.metrics.hot_path(path) is not None
                if hot:
                    self.metrics.record_hot_path(path, duration_ms)
                if kind == "json" and (hot or duration_ms >= self.slow_ms):
                    logger.info(
                        "http request path=%s status=%s duration_ms=%s kind=%s", path, status_code, duration_ms, kind
                    )
            _current_request_id.reset(token)


class JsonFormatter(logging.Formatter):
    """One JSON object per line: time, level, logger, message, and request_id inside a request."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = current_request_id()
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: Optional[int] = None) -> None:
    """Root logger to stdout: text by default, JSON lines with ``LOG_FORMAT=json``. Safe to call again."""
    if (os.getenv("LOG_FORMAT") or "text").strip().lower() == "json":
        formatter: logging.Formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(fmt="%(asctime)s %(levelname)s %(name)s: %(message)s")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.setLevel(level if level is not None else logging.INFO)
    for existing in list(root.handlers):
        if isinstance(existing, logging.StreamHandler):
            root.removeHandler(existing)
    root.addHandler(handler)
