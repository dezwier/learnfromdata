"""The in-app notification inbox, on the app's own ORM model (table ``user_notification``).

The model needs ``id``, ``user_id`` (recipient), ``type``, ``actor_user_id``
(nullable), ``read`` and ``created_at``; other columns (a topic, a site) are the
app's own. Items are newest first; the app turns rows into JSON with ``describe``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Optional

from sqlalchemy import delete, func, or_, select, update


class Inbox:
    """``describe(session, rows)`` returns the app's extra fields per row, in order
    (e.g. a topic name); the base fields come from here. ``tokens`` keeps the app
    icon badge in step when the user reads notifications; ``badge(session, user_id)``
    counts it when the app hides some types (default: every unread row).
    """

    def __init__(
        self,
        model: type,
        user_model: type,
        *,
        describe: Optional[Callable[[Any, list], list[dict]]] = None,
        tokens: Any = None,
        badge: Optional[Callable[[Any, Any], int]] = None,
        name_attr: str = "username",
    ) -> None:
        self.badge = badge
        self.model = model
        self.user_model = user_model
        self.describe = describe
        self.tokens = tokens
        self.name_attr = name_attr

    def _now(self) -> datetime:
        now = datetime.now(timezone.utc)
        column = self.model.__table__.c.created_at
        return now if getattr(column.type, "timezone", False) else now.replace(tzinfo=None)

    def add(self, session, user_id: Any, type: str, *, actor_user_id: Any = None, **fields):
        """Add a notification for ``user_id``. Does not commit (it joins the caller's change)."""
        row = self.model(
            user_id=user_id, type=type, actor_user_id=actor_user_id, read=False, created_at=self._now(), **fields
        )
        session.add(row)
        return row

    def rows(self, session, user_id: Any, *, limit: Optional[int] = None) -> list:
        m = self.model
        q = select(m).where(m.user_id == user_id).order_by(m.created_at.desc(), m.id.desc())
        if limit:
            q = q.limit(limit)
        return list(session.execute(q).scalars())

    def unread(self, session, user_id: Any) -> int:
        m = self.model
        return int(
            session.execute(select(func.count(m.id)).where(m.user_id == user_id, m.read.is_(False))).scalar() or 0
        )

    def badge_count(self, session, user_id: Any) -> int:
        """The app icon badge: the app's ``badge`` count, else every unread row. For a push's ``badge``."""
        return self.badge(session, user_id) if self.badge else self.unread(session, user_id)

    def payload(self, session, rows: list) -> list[dict]:
        """JSON for the app: id, type, actor_user_id, actor_username, read, created_at, plus ``describe``."""
        if not rows:
            return []
        ids = {r.actor_user_id for r in rows if r.actor_user_id is not None}
        names: dict = {}
        if ids:
            u = self.user_model
            names = dict(session.execute(select(u.id, getattr(u, self.name_attr)).where(u.id.in_(ids))).all())
        extra = self.describe(session, rows) if self.describe else [{} for _ in rows]
        return [
            {
                "id": r.id,
                "type": r.type,
                "actor_user_id": r.actor_user_id,
                "actor_username": names.get(r.actor_user_id) or "",
                "read": bool(r.read),
                "created_at": r.created_at,
                **more,
            }
            for r, more in zip(rows, extra)
        ]

    def mark_read(self, session, user_id: Any, notification_id: Any) -> Optional[bool]:
        """True when marked, None when missing, False when it belongs to someone else. Commits."""
        row = session.get(self.model, notification_id)
        if row is None:
            return None
        if row.user_id != user_id:
            return False
        if not row.read:
            row.read = True
            session.add(row)
            session.commit()
            self.sync_badge(session, user_id)
        return True

    def mark_all_read(self, session, user_id: Any) -> int:
        """Mark every unread notification read; returns how many. Commits."""
        m = self.model
        result = session.execute(update(m).where(m.user_id == user_id, m.read.is_(False)).values(read=True))
        session.commit()
        if result.rowcount:
            self.sync_badge(session, user_id)
        return int(result.rowcount or 0)

    def sync_badge(self, session, user_id: Any, unread: Optional[int] = None) -> None:
        """Silent push with the unread count, so the app icon badge matches. Never raises."""
        if self.tokens is None:
            return
        try:
            if unread is None:
                unread = self.badge_count(session, user_id)
            self.tokens.sync_badge(session, user_id, unread)
        except Exception:  # noqa: BLE001 - the badge is best effort
            pass

    def delete_for_user(self, session, user_id: Any) -> None:
        """For account deletion: notifications to the user, and ones the user caused. Does not commit."""
        m = self.model
        session.execute(delete(m).where(or_(m.user_id == user_id, m.actor_user_id == user_id)))


def router(
    inbox: Inbox,
    *,
    current_user: Callable,
    get_session: Callable,
    view: Optional[Callable[[Any, Any, list], tuple[list, dict]]] = None,
    prefix: str = "/notifications",
):
    """``GET {prefix}``, ``PATCH {prefix}/{id}/read``, ``POST {prefix}/read-all``.

    ``view(session, user, rows) -> (rows, extra)`` lets the app hide rows (turned-off
    types) and add top-level fields to the list response (e.g. a live count).
    """
    from fastapi import APIRouter, Depends, HTTPException

    r = APIRouter(prefix=prefix, tags=["notifications"])

    @r.get("")
    def list_notifications(user=Depends(current_user), session=Depends(get_session)):
        """The user's notifications, newest first."""
        rows = inbox.rows(session, user.id)
        extra: dict = {}
        if view is not None:
            rows, extra = view(session, user, rows)
        return {"notifications": inbox.payload(session, rows), **extra}

    @r.patch("/{notification_id}/read")
    def mark_notification_read(notification_id: int, user=Depends(current_user), session=Depends(get_session)):
        found = inbox.mark_read(session, user.id, notification_id)
        if found is None:
            raise HTTPException(status_code=404, detail="Notification not found")
        if found is False:
            raise HTTPException(status_code=403, detail="Not your notification")
        return {"ok": True}

    @r.post("/read-all")
    def mark_all_notifications_read(user=Depends(current_user), session=Depends(get_session)):
        return {"ok": True, "marked": inbox.mark_all_read(session, user.id)}

    return r
