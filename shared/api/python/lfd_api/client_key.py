"""Only the app's own clients: every request carries ``X-API-Key`` equal to the app's secret.

Off without a secret and in development (``/docs`` and curl work without it). CORS
preflights and the ``exempt`` paths (health, public pages, keys of their own) pass.
A media player that cannot send headers (AVPlayer) may put the key in ``?api_key=`` on
the ``query_key_paths``.
"""
from __future__ import annotations

import logging
import re
from typing import Callable, Iterable, Optional, Union

logger = logging.getLogger(__name__)

HEADER = "X-API-Key"


class ClientKey:
    """ASGI middleware: ``app.add_middleware(ClientKey, secret=lambda: settings.api_client_secret, ...)``.

    - ``secret``: the key, or a function returning it (read per request; empty means off).
    - ``development``: a function; True skips the check.
    - ``exempt``: exact paths; ``exempt_prefixes``: path prefixes.
    - ``query_key_paths``: regexes of paths that also accept ``?api_key=``.
    """

    def __init__(
        self,
        app,
        *,
        secret: Union[str, Callable[[], Optional[str]]],
        development: Callable[[], bool] = lambda: False,
        exempt: Iterable[str] = ("/", "/health", "/ready"),
        exempt_prefixes: Iterable[str] = (),
        query_key_paths: Iterable[str] = (),
    ) -> None:
        self.app = app
        self._secret = secret
        self.development = development
        self.exempt = frozenset(exempt)
        self.exempt_prefixes = tuple(exempt_prefixes)
        self.query_key_paths = [re.compile(p) for p in query_key_paths]

    def secret(self) -> str:
        value = self._secret() if callable(self._secret) else self._secret
        return (value or "").strip()

    def _allowed(self, scope) -> bool:
        secret = self.secret()
        if not secret or self.development():
            return True
        path = scope.get("path", "")
        if path in self.exempt or path.startswith(self.exempt_prefixes) or scope.get("method") == "OPTIONS":
            return True
        from starlette.requests import Request

        request = Request(scope)
        key = request.headers.get(HEADER, "").strip()
        if key == secret:
            return True
        if key == "" and any(p.match(path) for p in self.query_key_paths):
            if request.query_params.get("api_key", "").strip() == secret:
                return True
        logger.warning("API key check failed for path=%s", path)
        return False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or self._allowed(scope):
            await self.app(scope, receive, send)
            return
        from starlette.responses import JSONResponse

        response = JSONResponse(status_code=403, content={"detail": "Forbidden", "type": "InvalidOrMissingApiKey"})
        await response(scope, receive, send)
