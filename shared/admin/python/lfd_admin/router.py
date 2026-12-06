"""The shared admin endpoints: Users and Ops (see ../../SPEC.md).

Only the admin gateway gets in: nginx on private.learnfromdata.ai adds the gateway key after the
site's own login, and the API acts as the admin named by `gateway_user_email`.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

GATEWAY_HEADER = "X-Admin-Gateway-Key"
DAYS = (30, 90, 365)
FAILED_SHOWN = 20
RUN_WEEK = timedelta(days=7)


@dataclass
class AdminApp:
    """What an app gives the shared admin.

    session: its FastAPI session dependency (SQLAlchemy or SQLModel Session).
    user_model: its User class, with id, email, created_at and is_admin.
    name_fields: attributes shown as the name (first one set wins) and searched, with email.
    delete_user(session, user_id): the app's own account deletion; it commits.
    gateway_key, gateway_user_email: values, or functions read on every request (settings).
    premium_ids(session, ids) -> set of ids with premium; None when the app has no premium.
    user_columns(session, users) -> {user_id: {label: value}}: the app's own columns.
    jobs: its lfd_jobs JobQueue; scheduled() -> its JobDefs; runs: a run log with
    recent(limit=...) (SqlRunLog or the app's own); ops_figures() -> [{label, value, hint}].
    """

    session: Callable[..., Any]
    user_model: Any
    delete_user: Callable[[Session, int], None]
    gateway_key: str | Callable[[], str]
    gateway_user_email: str | Callable[[], str]
    name_fields: tuple[str, ...] = ("full_name", "username")
    premium_ids: Optional[Callable[[Session, list[int]], Iterable[int]]] = None
    user_columns: Optional[Callable[[Session, list[Any]], dict[int, dict[str, Any]]]] = None
    jobs: Any = None
    scheduled: Optional[Callable[[], list[Any]]] = None
    runs: Any = None
    ops_figures: Optional[Callable[[], list[dict[str, Any]]]] = None


class UserItem(BaseModel):
    id: int
    name: Optional[str]
    email: Optional[str]
    created_at: Optional[datetime]
    is_admin: bool
    is_premium: Optional[bool]
    columns: dict[str, Any]


class UserList(BaseModel):
    items: list[UserItem]
    total: int
    columns: list[str]


class AdminUpdate(BaseModel):
    is_admin: bool


def _value(setting: Any) -> Any:
    return setting() if callable(setting) else setting


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _naive_utc(value: Optional[datetime]) -> Optional[datetime]:
    if value is not None and value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def admin_router(app: AdminApp) -> APIRouter:
    User = app.user_model
    router = APIRouter(tags=["admin"])

    def acting_admin(request: Request, session: Session = Depends(app.session)) -> Any:
        sent = request.headers.get(GATEWAY_HEADER)
        key = _value(app.gateway_key) or ""
        email = (_value(app.gateway_user_email) or "").strip().lower()
        refused = HTTPException(status_code=401, detail="Invalid gateway key")
        if not sent or not key or not email or not hmac.compare_digest(sent.encode(), key.encode()):
            raise refused
        user = session.execute(select(User).where(func.lower(User.email) == email)).scalars().first()
        if user is None or not getattr(user, "is_admin", False):
            raise refused
        return user

    def name_of(user: Any) -> Optional[str]:
        for name in app.name_fields:
            value = getattr(user, name, None)
            if value:
                return str(value)
        return None

    def items(session: Session, users: list[Any]) -> tuple[list[UserItem], list[str]]:
        ids = [u.id for u in users]
        premium = set(app.premium_ids(session, ids)) if app.premium_ids else None
        columns = app.user_columns(session, users) if app.user_columns else {}
        labels: list[str] = []
        for row in columns.values():
            for label in row:
                if label not in labels:
                    labels.append(label)
        out = [
            UserItem(
                id=u.id,
                name=name_of(u),
                email=u.email,
                created_at=u.created_at,
                is_admin=bool(u.is_admin),
                is_premium=None if premium is None else u.id in premium,
                columns=columns.get(u.id, {}),
            )
            for u in users
        ]
        return out, labels

    def get_user(session: Session, user_id: int) -> Any:
        user = session.get(User, user_id)
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        return user

    @router.get("/users", response_model=UserList)
    def list_users(
        search: Optional[str] = None,
        sort: Literal["created_at", "email", "id"] = "created_at",
        dir: Literal["asc", "desc"] = "desc",
        skip: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=200),
        _admin: Any = Depends(acting_admin),
        session: Session = Depends(app.session),
    ) -> UserList:
        query = select(User)
        if search and search.strip():
            pattern = f"%{_escape_like(search.strip().lower())}%"
            fields = ["email", *[f for f in app.name_fields if hasattr(User, f)]]
            query = query.where(or_(*[func.lower(getattr(User, f)).like(pattern, escape="\\") for f in fields]))
        total = session.execute(select(func.count()).select_from(query.subquery())).scalar_one()
        column = getattr(User, sort)
        order = column.asc() if dir == "asc" else column.desc()
        tiebreak = User.id.asc() if dir == "asc" else User.id.desc()
        users = list(session.execute(query.order_by(order, tiebreak).offset(skip).limit(limit)).scalars())
        out, labels = items(session, users)
        return UserList(items=out, total=total, columns=labels)

    @router.get("/users/over-time")
    def users_over_time(
        days: int = Query(30),
        _admin: Any = Depends(acting_admin),
        session: Session = Depends(app.session),
    ) -> dict:
        if days not in DAYS:
            raise HTTPException(status_code=422, detail=f"days must be one of {DAYS}")
        today = datetime.now(timezone.utc).date()
        start = today - timedelta(days=days - 1)
        since = datetime(start.year, start.month, start.day)
        day = func.date(User.created_at)
        rows = session.execute(
            select(day, func.count()).where(User.created_at >= since).group_by(day)
        ).all()
        counts: dict[str, int] = {}
        for d, n in rows:
            key = d.isoformat() if isinstance(d, (date, datetime)) else str(d)[:10]
            counts[key] = counts.get(key, 0) + n
        before = session.execute(select(func.count()).select_from(User).where(User.created_at < since)).scalar_one()
        buckets = []
        for i in range(days):
            d = (start + timedelta(days=i)).isoformat()
            buckets.append({"date": d, "count": counts.get(d, 0)})
        return {"buckets": buckets, "before": before}

    @router.patch("/users/{user_id}", response_model=UserItem)
    def set_admin(
        user_id: int,
        body: AdminUpdate,
        admin: Any = Depends(acting_admin),
        session: Session = Depends(app.session),
    ) -> UserItem:
        user = get_user(session, user_id)
        if user.id == admin.id and not body.is_admin:
            raise HTTPException(status_code=400, detail="You can't remove your own admin rights")
        user.is_admin = body.is_admin
        session.add(user)
        session.commit()
        session.refresh(user)
        return items(session, [user])[0][0]

    @router.delete("/users/{user_id}", status_code=204)
    def delete_user(
        user_id: int,
        admin: Any = Depends(acting_admin),
        session: Session = Depends(app.session),
    ) -> Response:
        user = get_user(session, user_id)
        if user.id == admin.id:
            raise HTTPException(status_code=400, detail="You can't delete your own account here")
        app.delete_user(session, user.id)
        return Response(status_code=204)

    @router.get("/ops")
    def ops(_admin: Any = Depends(acting_admin)) -> dict:
        queue = failed = None
        if app.jobs is not None:
            queue = app.jobs.counts(by_kind=True)
            t = app.jobs.table
            with app.jobs.engine.connect() as conn:
                rows = conn.execute(
                    select(t.c.id, t.c.kind, t.c.subject, t.c.error, t.c.error_code, t.c.finished_at)
                    .where(t.c.status == "failed")
                    .order_by(t.c.finished_at.desc())
                    .limit(FAILED_SHOWN)
                ).all()
            failed = [dict(r._mapping) for r in rows]

        scheduled = None
        if app.scheduled is not None:
            week_ago = datetime.now(timezone.utc).replace(tzinfo=None) - RUN_WEEK
            recent = list(app.runs.recent(limit=1000)) if app.runs is not None else []
            scheduled = []
            for job in app.scheduled():
                mine = [r for r in recent if r.get("job_id") == job.id]
                mine.sort(key=lambda r: _naive_utc(r.get("started_at")) or datetime.min, reverse=True)
                scheduled.append({
                    "id": job.id,
                    "schedule": job.schedule,
                    "enabled": bool(job.enabled),
                    "last_run": _run(mine[0]) if mine else None,
                    "runs": [_run(r) for r in mine if (_naive_utc(r.get("started_at")) or datetime.min) >= week_ago],
                })

        figures = list(app.ops_figures()) if app.ops_figures else []
        return {"queue": queue, "failed": failed or [], "scheduled": scheduled, "figures": figures}

    return router


def _run(row: dict) -> dict:
    return {
        "started_at": row.get("started_at"),
        "finished_at": row.get("finished_at"),
        "exit_code": row.get("exit_code"),
        "duration_s": row.get("duration_s"),
        "summary": row.get("summary"),
    }
