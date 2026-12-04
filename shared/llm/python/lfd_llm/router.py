"""GET /internal/llm-usage: daily totals for the learnfromdata platform's charts.

Protected by a shared key (`LFD_USAGE_KEY`, header `X-Usage-Key`); without a key set the
route answers 404, so an app that has not been given one exposes nothing.
"""
from __future__ import annotations

import hmac
import os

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
