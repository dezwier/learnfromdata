"""Device tokens in the app's own table, through its ORM model.

The model needs `user_id`, `token` (unique), `platform` and `last_used_at`. Works
with SQLModel and plain SQLAlchemy sessions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from sqlalchemy import delete, select

from lfd_notifications import fcm

PLATFORMS = ("android", "ios", "web")


class DeviceTokens:
    def __init__(self, model: type, *, send: Callable = fcm.send, send_badge: Callable = fcm.send_badge):
        self.model = model
        self._send = send
        self._send_badge = send_badge

    def _now(self) -> datetime:
        now = datetime.now(timezone.utc)
        column = self.model.__table__.c.last_used_at
        return now if getattr(column.type, "timezone", False) else now.replace(tzinfo=None)

    def register(self, session, user_id: Any, token: str, platform: str) -> None:
        """Store or refresh a token. A token seen on another user moves to this one (the device changed hands)."""
        m = self.model
        row = session.execute(select(m).where(m.token == token)).scalars().first()
        if row is None:
            row = m(user_id=user_id, token=token, platform=platform)
        row.user_id = user_id
        row.platform = platform
        row.last_used_at = self._now()
        session.add(row)
        session.commit()

    def for_user(self, session, user_id: Any) -> list[str]:
        m = self.model
        return list(session.execute(select(m.token).where(m.user_id == user_id)).scalars())

    def remove(self, session, tokens: list[str]) -> None:
        """Delete tokens FCM reported gone. Commits."""
        if not tokens:
            return
        m = self.model
        session.execute(delete(m).where(m.token.in_(tokens)))
        session.commit()

    def delete_for_user(self, session, user_id: Any) -> None:
        """For account deletion. Does not commit: the caller's deletion does."""
        m = self.model
        session.execute(delete(m).where(m.user_id == user_id))

    def notify(
        self,
        session,
        user_id: Any,
        *,
        title: str,
        body: str,
        data: dict | None = None,
        badge: int | None = None,
    ) -> bool:
        """Send to every device of the user and drop dead tokens. False when the user has no device."""
        tokens = self.for_user(session, user_id)
        if not tokens:
            return False
        self.remove(session, self._send(tokens, title, body, data, badge))
        return True

    def sync_badge(self, session, user_id: Any, badge: int) -> None:
        tokens = self.for_user(session, user_id)
        if tokens:
            self.remove(session, self._send_badge(tokens, badge))

    def router(self, *, current_user: Callable, get_session: Callable, path: str = "/device-token"):
        """FastAPI router with POST {path} {token, platform} -> 204. Mount it under the app's /auth prefix."""
        from fastapi import APIRouter, Depends, Response, status

        router = APIRouter(tags=["push"])

        @router.post(path, status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
        def register_device_token(
            body: _device_token_in(),
            user=Depends(current_user),
            session=Depends(get_session),
        ):
            """Register or refresh this device's push token."""
            self.register(session, user.id, body.token, body.platform)
            return Response(status_code=status.HTTP_204_NO_CONTENT)

        return router


def _device_token_in():
    """The request body; built lazily so pydantic is only needed with the router."""
    global _DeviceTokenIn
    if _DeviceTokenIn is None:
        from pydantic import BaseModel, Field

        class DeviceTokenIn(BaseModel):
            token: str = Field(..., min_length=1, max_length=512)
            platform: str = Field(default="android", pattern="^(android|ios|web)$")

        _DeviceTokenIn = DeviceTokenIn
    return _DeviceTokenIn


_DeviceTokenIn = None
