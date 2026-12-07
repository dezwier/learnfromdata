"""FastAPI pieces: the usage endpoint for the platform's charts, and 429s for spend caps.

GET /internal/llm-usage is protected by a shared key (`LFD_USAGE_KEY`, header `X-Usage-Key`);
without a key set the route answers 404, so an app that has not been given one exposes nothing.
"""
from __future__ import annotations

import hmac
import os

from .client import LimitReached, UserLimitReached
from .usage import UsageStore


def usage_router(store: UsageStore, *, app: str, key: str | None = None):
    from fastapi import APIRouter, Header, HTTPException, Query

    router = APIRouter(tags=["internal"])

    @router.get("/internal/llm-usage", include_in_schema=False)
    def llm_usage(days: int = Query(30, ge=1, le=400), x_usage_key: str = Header("")) -> dict:
        expected = key if key is not None else os.getenv("LFD_USAGE_KEY", "")
        if not expected:
            raise HTTPException(404)
        if not hmac.compare_digest(x_usage_key.encode(), expected.encode()):
            raise HTTPException(403)
        return {"app": app, "days": days, "rows": store.daily(days)}

    return router


def limit_response(exc: LimitReached):
    """A reached spend cap as the apps' 429 (the same shape as lfd-api's request limits):
    `{"detail", "code", "retry_after"}` and a Retry-After header."""
    from fastapi.responses import JSONResponse

    code = "ai_user_limit" if isinstance(exc, UserLimitReached) else "ai_spend_limit"
    return JSONResponse(
        status_code=429,
        content={"detail": str(exc), "code": code, "retry_after": exc.retry_after},
        headers={"Retry-After": str(exc.retry_after)},
    )


def add_limit_handler(app) -> None:
    """Answer any `LimitReached` an endpoint lets through with `limit_response`."""
    app.add_exception_handler(LimitReached, lambda request, exc: limit_response(exc))
