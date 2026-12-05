"""Friend requests, friends and blocks between two users.

Works on the app's own ORM model (table ``user_user``): one row per unordered pair
with ``user_id1 < user_id2``, ``relationship_type`` (``friend_pending``, ``friend``
or ``blocked``), ``action_user_id`` (who sent the request, accepted it, or owns the
block), ``created_at`` and ``updated_at``. No row means no relationship.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from sqlalchemy import delete, or_, select

PENDING = "friend_pending"
FRIEND = "friend"
BLOCKED = "blocked"
NONE = "none"
SELF = "self"

# Events for the app's notify hook.
REQUEST_RECEIVED = "friend_request_received"
REQUEST_ACCEPTED = "friend_request_accepted"


class SocialError(Exception):
    """A refused action. ``status`` is the HTTP status the router answers with."""

    status = 400

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        if status is not None:
            self.status = status


def _naive_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


@dataclass(frozen=True)
class State:
    """The relationship as one user sees it with another."""

    target_user_id: Any
    relationship_type: str = NONE
    action_user_id: Any = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    def as_dict(self) -> dict:
        return {
            "target_user_id": self.target_user_id,
            "relationship_type": self.relationship_type,
            "action_user_id": self.action_user_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class Relationships:
    """``notify(session, recipient, actor_id, event)`` runs before the commit of a
    request or an acceptance; the app adds its notification row there (and checks
    the recipient's preference). ``now`` returns timestamps as the model stores them.
    """

    def __init__(
        self,
        model: type,
        user_model: type,
        *,
        notify: Optional[Callable[[Any, Any, Any, str], None]] = None,
        now: Callable[[], datetime] = _naive_utc,
    ) -> None:
        self.model = model
        self.user_model = user_model
        self.notify = notify
        self.now = now

    # -- reading ------------------------------------------------------------------

    def row(self, session, a: Any, b: Any):
        lo, hi = (a, b) if a < b else (b, a)
        m = self.model
        return session.execute(select(m).where(m.user_id1 == lo, m.user_id2 == hi)).scalars().first()

    def target(self, session, me: Any, other: Any):
        """The other user; raises when it is yourself or missing."""
        if other == me:
            raise SocialError("Cannot perform this action on yourself")
        user = session.get(self.user_model, other)
        if user is None:
            raise SocialError("Target user not found", 404)
        return user

    def state(self, session, me: Any, other: Any) -> State:
        if other == me:
            return State(other, SELF)
        self.target(session, me, other)
        return self._state(other, self.row(session, me, other))

    @staticmethod
    def _state(other: Any, row) -> State:
        if row is None:
            return State(other)
        return State(other, row.relationship_type, row.action_user_id, row.created_at, row.updated_at)

    def _ids(self, session, me: Any, kind: str, *, by: Any = None) -> list:
        m = self.model
        where = [m.relationship_type == kind, or_(m.user_id1 == me, m.user_id2 == me)]
        if by is not None:
            where.append(m.action_user_id == by)
        rows = session.execute(select(m.user_id1, m.user_id2).where(*where)).all()
        return [b if a == me else a for a, b in rows]

    def friend_ids(self, session, me: Any) -> list:
        return self._ids(session, me, FRIEND)

    def blocked_ids(self, session, me: Any) -> list:
        """Users either side has blocked: hide them from each other in lists and search."""
        return self._ids(session, me, BLOCKED)

    def friends(self, session, me: Any, *, offset: int = 0, limit: int = 20, order_by: str = "username"):
        """``(users, total)``: one page of friends, by ``order_by``."""
        ids = self.friend_ids(session, me)
        if not ids:
            return [], 0
        u = self.user_model
        users = list(
            session.execute(
                select(u).where(u.id.in_(ids)).order_by(getattr(u, order_by).asc()).offset(offset).limit(limit)
            ).scalars()
        )
        return users, len(ids)

    # -- actions --------------------------------------------------------------------

    def _save(self, session, me: Any, other: Any, row, kind: str):
        now = self.now()
        if row is None:
            lo, hi = (me, other) if me < other else (other, me)
            row = self.model(user_id1=lo, user_id2=hi, created_at=now)
        row.relationship_type = kind
        row.action_user_id = me
        row.updated_at = now
        session.add(row)
        return row

    def _done(self, session, other: Any, row=None) -> State:
        session.commit()
        if row is None:
            return State(other)
        session.refresh(row)
        return self._state(other, row)

    def send_request(self, session, me: Any, other: Any) -> State:
        """Ask to be friends. Already friends: no change. They already asked you: you become friends."""
        user = self.target(session, me, other)
        row = self.row(session, me, other)
        if row is not None and row.relationship_type == BLOCKED:
            raise SocialError("Cannot send friend request while blocked", 409)
        if row is not None and row.relationship_type == FRIEND:
            return self._state(other, row)
        if row is not None and row.relationship_type == PENDING and row.action_user_id != me:
            return self.accept(session, me, other)
        row = self._save(session, me, other, row, PENDING)
        if self.notify:
            self.notify(session, user, me, REQUEST_RECEIVED)
        return self._done(session, other, row)

    def _incoming(self, session, me: Any, other: Any):
        row = self.row(session, me, other)
        if row is None or row.relationship_type != PENDING or row.action_user_id == me:
            raise SocialError("No incoming friend request found", 404)
        return row

    def accept(self, session, me: Any, other: Any) -> State:
        user = self.target(session, me, other)
        row = self._save(session, me, other, self._incoming(session, me, other), FRIEND)
        if self.notify:
            self.notify(session, user, me, REQUEST_ACCEPTED)
        return self._done(session, other, row)

    def reject(self, session, me: Any, other: Any) -> State:
        self.target(session, me, other)
        session.delete(self._incoming(session, me, other))
        return self._done(session, other)

    def cancel(self, session, me: Any, other: Any) -> State:
        self.target(session, me, other)
        row = self.row(session, me, other)
        if row is None or row.relationship_type != PENDING or row.action_user_id != me:
            raise SocialError("No outgoing friend request found", 404)
        session.delete(row)
        return self._done(session, other)

    def remove_friend(self, session, me: Any, other: Any) -> State:
        self.target(session, me, other)
        row = self.row(session, me, other)
        if row is None or row.relationship_type != FRIEND:
            raise SocialError("No friendship found", 404)
        session.delete(row)
        return self._done(session, other)

    def block(self, session, me: Any, other: Any) -> State:
        """Ends any friendship or request. A block the other user owns stays theirs."""
        self.target(session, me, other)
        row = self.row(session, me, other)
        if row is not None and row.relationship_type == BLOCKED:
            if row.action_user_id != me:
                raise SocialError("You are blocked by this user", 409)
            return self._state(other, row)
        return self._done(session, other, self._save(session, me, other, row, BLOCKED))

    def unblock(self, session, me: Any, other: Any) -> State:
        self.target(session, me, other)
        row = self.row(session, me, other)
        if row is None or row.relationship_type != BLOCKED or row.action_user_id != me:
            raise SocialError("No block found", 404)
        session.delete(row)
        return self._done(session, other)

    def delete_for_user(self, session, user_id: Any) -> None:
        """For account deletion: every relationship of the user. Does not commit."""
        m = self.model
        session.execute(
            delete(m).where(or_(m.user_id1 == user_id, m.user_id2 == user_id, m.action_user_id == user_id))
        )
