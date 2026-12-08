"""The endpoint the phone sends its events to (see ../../SPEC.md)."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from .analytics import MAX_BATCH, Analytics, AnalyticsError, who_of


class Event(BaseModel):
    name: str
    at: Optional[datetime] = None
    props: Optional[dict[str, Any]] = None


class Batch(BaseModel):
    events: list[Event] = Field(default_factory=list, max_length=MAX_BATCH)
    install_id: Optional[str] = Field(default=None, max_length=64)
    platform: Optional[str] = None
    app_version: Optional[str] = None


def _nobody() -> None:
    return None


def events_router(analytics: Analytics, user_id: Callable[..., Any] = _nobody) -> APIRouter:
    """`POST /analytics/events`. `user_id` is a FastAPI dependency giving the signed-in user's
    id, or None when nobody is signed in (it must not raise for a missing token)."""
    router = APIRouter(tags=["analytics"])

    @router.post("/analytics/events")
    def post_events(batch: Batch, uid: Any = Depends(user_id)) -> dict:
        who = who_of(uid, batch.install_id)
        if who is None:
            raise HTTPException(422, "Sign in, or send an install_id.")
        try:
            saved = analytics.record(
                who,
                [e.model_dump() for e in batch.events],
                platform=batch.platform,
                app_version=batch.app_version,
            )
        except AnalyticsError as e:
            raise HTTPException(422, str(e)) from None
        return {"saved": saved}

    return router
