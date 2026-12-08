"""User reports on content and on other users, and the admin review queue.

Works on the app's own ORM model (SQLModel or SQLAlchemy). The model needs:
``id``, ``target_type``, ``target_id``, ``reported_by_user_id``, ``owned_by_user_id``,
``reason_code``, ``reason_text``, ``status``, ``priority``, ``created_at`` (naive UTC)
and ``image_url`` (the screenshot key). Extra columns a target fills in
(``Target.extra``) are the app's own.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional, Sequence

from sqlalchemy import delete, desc, event, func, or_, select
from sqlalchemy.orm import Session as OrmSession

from lfd_moderation.screenshots import Screenshots

logger = logging.getLogger(__name__)

REASONS = (
    "spam",
    "harassment_or_abuse",
    "incorrect_or_misleading",
    "copyright_or_ip",
    "duplicate_or_low_quality",
    "other",
)
STATUSES = ("new", "in_review", "resolved", "dismissed")
# A second report on the same target by the same user waits until these are done.
PENDING = frozenset({"new", "in_review"})


class ReportError(ValueError):
    """Bad input. ``status`` is the HTTP status the routers answer with."""

    status = 400


class NotFound(ReportError):
    status = 404


class AlreadyPending(ReportError):
    status = 409

    def __init__(self, message: str = "A report for this content is already being reviewed.") -> None:
        super().__init__(message)


@dataclass(frozen=True)
class Target:
    """Something users can report.

    ``owner(session, target_id, fields)`` returns the user responsible for it and
    raises ``NotFound`` (or ``ReportError``) when it is missing or does not match
    ``fields``. ``label(session, ids)`` names targets in the admin queue.
    ``extra`` are integer form fields copied onto columns of the same name.
    ``not_self``: a user cannot report their own target (user reports).
    """

    type: str
    owner: Callable[[Any, Any, dict], Any]
    label: Optional[Callable[[Any, list], dict]] = None
    extra: tuple[str, ...] = ()
    not_self: bool = False


def user_target(user_model: type, *, name_attr: str = "username", type: str = "user") -> Target:
    """Reports on another user. The owner is that user; the label is ``@name``."""

    def owner(session, target_id, _fields):
        if session.get(user_model, target_id) is None:
            raise NotFound("reported user not found")
        return target_id

    def label(session, ids):
        rows = session.execute(
            select(user_model.id, getattr(user_model, name_attr)).where(user_model.id.in_(ids))
        ).all()
        return {uid: f"@{name}" for uid, name in rows}

    return Target(type=type, owner=owner, label=label, not_self=True)


@dataclass
class Filters:
    """Admin filters. ``from_day``/``to_day`` are inclusive ``YYYY-MM-DD``; default the last 90 days."""

    from_day: Optional[str] = None
    to_day: Optional[str] = None
    statuses: Sequence[str] = ()
    reasons: Sequence[str] = ()
    target_types: Sequence[str] = ()
    priority_min: Optional[int] = None
    priority_max: Optional[int] = None

    def window(self) -> tuple[datetime, datetime]:
        try:
            to_d = date.fromisoformat(self.to_day.strip()[:10]) if self.to_day else datetime.now(timezone.utc).date()  # created_at is UTC
            from_d = date.fromisoformat(self.from_day.strip()[:10]) if self.from_day else to_d - timedelta(days=89)
        except ValueError as exc:
            raise ReportError("from and to must be YYYY-MM-DD") from exc
        if from_d > to_d:
            raise ReportError("from must be on or before to")
        start = datetime(from_d.year, from_d.month, from_d.day)
        return start, datetime(to_d.year, to_d.month, to_d.day) + timedelta(days=1)


@dataclass
class Reports:
    model: type
    targets: Iterable[Target]
    screenshots: Optional[Screenshots] = None
    reasons: Sequence[str] = REASONS
    _targets: dict = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._targets = {t.type: t for t in self.targets}

    # -- users --------------------------------------------------------------------

    def target(self, target_type: str) -> Target:
        try:
            return self._targets[target_type]
        except KeyError:
            raise ReportError(f"invalid target_type; allowed: {sorted(self._targets)}") from None

    def latest(self, session, reporter_id: Any, target_type: str, target_id: Any):
        """The reporter's most recent report on this target, or None."""
        m = self.model
        return session.execute(
            select(m)
            .where(m.reported_by_user_id == reporter_id, m.target_type == target_type, m.target_id == target_id)
            .order_by(desc(m.created_at))
            .limit(1)
        ).scalars().first()

    def create(
        self,
        session,
        *,
        reporter_id: Any,
        target_type: str,
        target_id: Any,
        reason_code: str,
        reason_text: Optional[str] = None,
        screenshot: Optional[bytes] = None,
        fields: Optional[dict] = None,
    ):
        """File a report. Raises ``ReportError``, ``NotFound`` or ``AlreadyPending``. Commits."""
        target = self.target(target_type)
        reason_code = (reason_code or "").strip()
        if reason_code not in self.reasons:
            raise ReportError("invalid reason_code")
        if target_id is None:
            raise ReportError("target_id is required")
        if target.not_self and target_id == reporter_id:
            raise ReportError("cannot report yourself")
        fields = fields or {}
        owner = target.owner(session, target_id, fields)
        latest = self.latest(session, reporter_id, target_type, target_id)
        if latest is not None and latest.status in PENDING:
            raise AlreadyPending()

        image_url = None
        if screenshot:
            if self.screenshots is None:
                raise ReportError("screenshots are not accepted")
            image_url = self.screenshots.save(screenshot)

        row = self.model(
            target_type=target_type,
            target_id=target_id,
            reported_by_user_id=reporter_id,
            owned_by_user_id=owner,
            reason_code=reason_code,
            reason_text=(reason_text or "").strip() or None,
            status="new",
            priority=None,
            created_at=datetime.now(timezone.utc).replace(tzinfo=None),
            image_url=image_url,
            **{name: fields.get(name) for name in target.extra},
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        logger.info("report %s on %s %s by %s", row.id, target_type, target_id, reporter_id)
        return row

    def cancel(self, session, report_id: Any, reporter_id: Any) -> bool:
        """Withdraw the reporter's own report while it is still new. False when not theirs or missing."""
        row = session.get(self.model, report_id)
        if row is None or row.reported_by_user_id != reporter_id:
            return False
        if row.status != "new":
            raise ReportError("Only reports with status 'new' can be cancelled")
        image_url = row.image_url
        session.delete(row)
        session.commit()
        if image_url and self.screenshots is not None:
            self.screenshots.delete([image_url])
        return True

    def screenshot(self, session, report_id: Any, *, reporter_id: Any = None) -> Optional[bytes]:
        """Screenshot bytes; with ``reporter_id`` only for that user's own report."""
        row = session.get(self.model, report_id)
        if row is None or not row.image_url or self.screenshots is None:
            return None
        if reporter_id is not None and row.reported_by_user_id != reporter_id:
            return None
        return self.screenshots.load(row.image_url)

    def delete_for_user(self, session, user_id: Any) -> None:
        """For account deletion: reports by, about, or owned by the user. Does not commit."""
        m = self.model
        about_user = [t.type for t in self._targets.values() if t.not_self]
        match = [m.reported_by_user_id == user_id, m.owned_by_user_id == user_id]
        if about_user:
            match.append(m.target_type.in_(about_user) & (m.target_id == user_id))
        if self.screenshots is not None:
            refs = [r for r in session.execute(select(m.image_url).where(or_(*match))).scalars() if r]
            if refs:
                _after_commit(session, lambda: self.screenshots.delete(refs))
        session.execute(delete(m).where(or_(*match)))

    # -- admin ----------------------------------------------------------------------

    def _check(self, f: Filters) -> None:
        for s in f.statuses:
            if s not in STATUSES:
                raise ReportError(f"invalid status: {s}; allowed: {list(STATUSES)}")
        for t in f.target_types:
            self.target(t)
        if f.priority_min is not None and f.priority_max is not None and f.priority_min > f.priority_max:
            raise ReportError("priority_min must be <= priority_max")

    def _where(self, f: Filters) -> list:
        self._check(f)
        m = self.model
        start, end = f.window()
        w = [m.created_at >= start, m.created_at < end]
        if f.statuses:
            w.append(m.status.in_(list(f.statuses)))
        if f.reasons:
            w.append(m.reason_code.in_(list(f.reasons)))
        if f.target_types:
            w.append(m.target_type.in_(list(f.target_types)))
        if f.priority_min is not None:
            w.append(m.priority >= f.priority_min)
        if f.priority_max is not None:
            w.append(m.priority <= f.priority_max)
        return w

    def queue(self, session, f: Filters, *, skip: int = 0, limit: int = 50) -> tuple[list[tuple[Any, str]], int]:
        """``[(report, target label)]`` and the total: highest priority first, then oldest."""
        m = self.model
        w = self._where(f)
        total = int(session.execute(select(func.count(m.id)).where(*w)).scalar() or 0)
        rows = list(
            session.execute(
                select(m).where(*w).order_by(desc(m.priority).nulls_last(), m.created_at.asc()).offset(skip).limit(limit)
            ).scalars()
        )
        labels: dict = {}
        for t in self._targets.values():
            ids = [r.target_id for r in rows if r.target_type == t.type]
            if ids and t.label:
                labels[t.type] = t.label(session, ids)
        out = [
            (r, labels.get(r.target_type, {}).get(r.target_id) or f"{r.target_type} {r.target_id} (deleted)")
            for r in rows
        ]
        return out, total

    def per_day(self, session, f: Filters) -> list[tuple[str, int]]:
        """``[(YYYY-MM-DD, count)]`` of reports created per UTC day."""
        m = self.model
        day = func.date(m.created_at)
        rows = session.execute(select(day, func.count(m.id)).where(*self._where(f)).group_by(day).order_by(day)).all()
        return [(str(d)[:10], int(n)) for d, n in rows if d is not None]

    def dimensions(self, session) -> dict:
        """Filter options: reasons (also ones only in old rows), target types and statuses."""
        m = self.model
        stored = {r for r in session.execute(select(m.reason_code).distinct()).scalars() if r}
        return {
            "reason_codes": sorted(set(self.reasons) | stored),
            "target_types": list(self._targets),
            "statuses": list(STATUSES),
        }

    def update(self, session, report_id: Any, *, status: Optional[str] = None, priority: Optional[int] = None):
        """Set status and/or priority. None when the report does not exist. Commits."""
        if status is None and priority is None:
            raise ReportError("at least one of status or priority required")
        if status is not None and status not in STATUSES:
            raise ReportError(f"invalid status: {status}")
        row = session.get(self.model, report_id)
        if row is None:
            return None
        if status is not None:
            row.status = status
        if priority is not None:
            row.priority = priority
        session.add(row)
        session.commit()
        session.refresh(row)
        return row


# Files to delete once the session's transaction commits (a rollback keeps them): account
# deletion runs in the app's transaction and commits later, or not at all.
_PENDING = "lfd_moderation_after_commit"


def _after_commit(session, action) -> None:
    session.info.setdefault(_PENDING, []).append(action)


@event.listens_for(OrmSession, "after_commit")
def _run_after_commit(session) -> None:
    for action in session.info.pop(_PENDING, []):
        action()


@event.listens_for(OrmSession, "after_rollback")
def _drop_after_rollback(session) -> None:
    session.info.pop(_PENDING, None)
