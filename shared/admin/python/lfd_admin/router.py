"""The shared admin endpoints: Users, Ops, Config and Analytics (see ../../SPEC.md).

Only the admin gateway gets in: nginx on private.learnfromdata.ai adds the gateway key after the
site's own login. The key is what lets a request in; the API acts as the user named by
`gateway_user_email` when the app has one (refused if that user is not an admin), so nobody
removes their own admin rights or deletes their own account here.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Literal, Optional, Protocol, Union

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

GATEWAY_HEADER = "X-Admin-Gateway-Key"
DAYS = (30, 90, 365)
# The periods of the Users overview: today by the hour, the others by the day (today included).
PERIODS = {"today": 1, "7": 7, "30": 30, "90": 90, "365": 365}
FAILED_SHOWN = 20
RUN_WEEK = timedelta(days=7)

UserId = Union[int, str]


class CronSettings(Protocol):
    """Where the admin keeps scheduled-job settings (lfd_jobs.settings.SqlCronSettings, or the
    app's own store): `overlay()` -> {job_id: {enabled, schedule, params}} for load_jobs."""

    def overlay(self) -> dict[str, dict[str, Any]]: ...

    def put(self, job_id: str, entry: dict[str, Any]) -> None: ...

    def delete(self, job_id: str) -> None: ...


@dataclass
class AdminApp:
    """What an app gives the shared admin.

    session: its FastAPI session dependency (SQLAlchemy or SQLModel Session).
    user_model: its User class, with id (int or UUID), email, the `created_field` and the
    `admin_field` (None: the app has no admin flag; Users then shows no Admin column).
    name_fields: attributes shown as the name (first one set wins) and searched, with email.
    delete_user(session, user_id): the app's own account deletion; it commits.
    gateway_key, gateway_user_email: values, or functions read on every request (settings).
    premium_ids(session, ids) -> set of ids with premium; None when the app has no premium.
    user_columns(session, users) -> {user_id: {label: value}}: the app's own columns.
    user_filters: {label: user attribute}: dropdowns over the Users table (`filter=label=value`
    on GET users); user_filter_names(session) -> {value: name shown} for their options.
    user_activity(session, start, end, bucket) -> {label: rows of (user_id, bucket(column), count)}:
    what the app's users did from `start` up to `end` (naive UTC), grouped per user and per
    `bucket(<its time column>)`, the day or hour the overview draws (Talivo: cards learned,
    lessons, exercises). Each label is a line and a figure on Analytics > Users and a column of
    its table; the users in the rows are in that table.
    jobs: its lfd_jobs JobQueue; scheduled() -> its JobDefs; runs: a run log with
    recent(limit=...) (SqlRunLog or the app's own); ops_figures() -> [{label, value, hint}].
    cron_defaults() -> its JobDefs as in crons.yaml (no admin settings) and cron_settings (see
    CronSettings): together they make the scheduled jobs editable in Ops; `scheduled` should
    then load the jobs with `overlay=cron_settings.overlay`. param_options() -> {job_id: {param:
    [{value, label}]}}: the choices for a list param, which Ops shows as a dropdown of checkboxes
    (none checked: null, "all"). generation_model is a single choice (null uses the app default).
    config: its lfd_config.Config, for the Config page.
    analytics: its lfd_analytics.Analytics, for the Analytics page.
    """

    session: Callable[..., Any]
    user_model: Any
    delete_user: Callable[[Session, int], None]
    gateway_key: str | Callable[[], str]
    gateway_user_email: str | Callable[[], str]
    name_fields: tuple[str, ...] = ("full_name", "username")
    premium_ids: Optional[Callable[[Session, list[int]], Iterable[int]]] = None
    user_columns: Optional[Callable[[Session, list[Any]], dict[int, dict[str, Any]]]] = None
    user_filters: Optional[dict[str, str]] = None
    user_filter_names: Optional[Callable[[Session], dict[str, str]]] = None
    user_activity: Optional[Callable[[Session, datetime, datetime, Callable[[Any], Any]], dict[str, Iterable[tuple]]]] = None
    jobs: Any = None
    scheduled: Optional[Callable[[], list[Any]]] = None
    runs: Any = None
    ops_figures: Optional[Callable[[], list[dict[str, Any]]]] = None
    created_field: str = "created_at"
    admin_field: Optional[str] = "is_admin"
    cron_defaults: Optional[Callable[[], list[Any]]] = None
    cron_settings: Optional[CronSettings] = None
    param_options: Optional[Callable[[], dict[str, dict[str, list[dict[str, Any]]]]]] = None
    config: Any = None
    analytics: Any = None


class UserItem(BaseModel):
    id: UserId
    name: Optional[str]
    email: Optional[str]
    created_at: Optional[datetime]
    is_admin: bool
    is_premium: Optional[bool]
    columns: dict[str, Any]


class UserFilterOption(BaseModel):
    value: str
    label: str
    count: int


class UserFilter(BaseModel):
    label: str
    options: list[UserFilterOption]


class UserList(BaseModel):
    items: list[UserItem]
    total: int
    columns: list[str]
    has_admin: bool = True
    filters: list[UserFilter] = []


class AdminUpdate(BaseModel):
    is_admin: bool


class ConfigUpdate(BaseModel):
    updates: dict[str, Any]


class CronUpdate(BaseModel):
    enabled: bool
    schedule: str
    params: dict[str, Any] = {}


def _value(setting: Any) -> Any:
    return setting() if callable(setting) else setting


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _as_datetime(value: Any) -> Optional[datetime]:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    return value


def _naive_utc(value: Optional[datetime]) -> Optional[datetime]:
    if value is not None and value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _bucket_key(value: Any, unit: str) -> str:
    """A day or hour as the database gave it, as "2026-12-09" or "2026-12-09T14"."""
    if unit == "hour":
        if isinstance(value, datetime):
            return value.strftime("%Y-%m-%dT%H")
        if isinstance(value, date):
            return value.isoformat() + "T00"
        return str(value)[:13].replace(" ", "T")
    if isinstance(value, datetime):
        return value.date().isoformat()
    return value.isoformat() if isinstance(value, date) else str(value)[:10]


def _window(period: str) -> tuple[datetime, datetime, str, list[str]]:
    """The period's start and end (naive UTC), its unit and every bucket in it, up to now."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    midnight = datetime(now.year, now.month, now.day)
    end = midnight + timedelta(days=1)
    if period == "today":
        return midnight, end, "hour", [(midnight + timedelta(hours=h)).strftime("%Y-%m-%dT%H") for h in range(now.hour + 1)]
    days = PERIODS[period]
    start = midnight - timedelta(days=days - 1)
    return start, end, "day", [(start + timedelta(days=i)).date().isoformat() for i in range(days)]


def admin_router(app: AdminApp) -> APIRouter:
    User = app.user_model
    created = getattr(User, app.created_field)
    admin_attr = app.admin_field
    router = APIRouter(tags=["admin"])

    def acting_admin(request: Request, session: Session = Depends(app.session)) -> Any:
        """The gateway's user (None when the app has no account for that email)."""
        sent = request.headers.get(GATEWAY_HEADER)
        key = _value(app.gateway_key) or ""
        email = (_value(app.gateway_user_email) or "").strip().lower()
        refused = HTTPException(status_code=401, detail="Invalid gateway key")
        if not sent or not key or not hmac.compare_digest(sent.encode(), key.encode()):
            raise refused
        if not email:
            return None
        user = session.execute(select(User).where(func.lower(User.email) == email)).scalars().first()
        if user is not None and admin_attr and not getattr(user, admin_attr, False):
            raise HTTPException(status_code=401, detail="The gateway user is not an admin in this app")
        return user

    def same(a: Any, b: Any) -> bool:
        return a is not None and b is not None and str(a) == str(b)

    def coerce_id(user_id: str) -> Any:
        try:
            kind = User.__table__.c.id.type.python_type
        except (AttributeError, NotImplementedError):
            return user_id
        try:
            return kind(user_id)
        except (TypeError, ValueError):
            raise HTTPException(status_code=404, detail="User not found") from None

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
                id=u.id if isinstance(u.id, int) else str(u.id),
                name=name_of(u),
                email=u.email,
                created_at=_as_datetime(getattr(u, app.created_field, None)),
                is_admin=bool(getattr(u, admin_attr, False)) if admin_attr else False,
                is_premium=None if premium is None else u.id in premium,
                columns=columns.get(u.id, columns.get(str(u.id), {})),
            )
            for u in users
        ]
        return out, labels

    def get_user(session: Session, user_id: str) -> Any:
        user = session.get(User, coerce_id(user_id))
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        return user

    def filter_options(session: Session) -> list[UserFilter]:
        """Each filter's values among all users, most used first, with how many have it."""
        if not app.user_filters:
            return []
        names = app.user_filter_names(session) if app.user_filter_names else {}
        out = []
        for label, attr in app.user_filters.items():
            column = getattr(User, attr)
            rows = session.execute(
                select(column, func.count()).where(column.isnot(None), column != "").group_by(column)
            ).all()
            options = [
                UserFilterOption(value=str(v), label=names.get(str(v), str(v)), count=int(n)) for v, n in rows
            ]
            out.append(UserFilter(label=label, options=sorted(options, key=lambda o: (-o.count, o.label.lower()))))
        return out

    @router.get("/users", response_model=UserList)
    def list_users(
        search: Optional[str] = None,
        filter: Optional[list[str]] = Query(None, description="label=value, a filter of the app's"),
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
        for one in filter or []:
            label, _, value = one.partition("=")
            attr = (app.user_filters or {}).get(label)
            if attr is None:
                raise HTTPException(status_code=400, detail=f"Unknown filter {label!r}")
            if value:
                query = query.where(getattr(User, attr) == value)
        total = session.execute(select(func.count()).select_from(query.subquery())).scalar_one()
        column = created if sort == "created_at" else getattr(User, sort)
        order = column.asc() if dir == "asc" else column.desc()
        tiebreak = User.id.asc() if dir == "asc" else User.id.desc()
        users = list(session.execute(query.order_by(order, tiebreak).offset(skip).limit(limit)).scalars())
        out, labels = items(session, users)
        return UserList(
            items=out, total=total, columns=labels, has_admin=admin_attr is not None,
            filters=filter_options(session),
        )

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
        day = func.date(created)
        rows = session.execute(
            select(day, func.count()).where(created >= since).group_by(day)
        ).all()
        counts: dict[str, int] = {}
        for d, n in rows:
            key = d.isoformat() if isinstance(d, (date, datetime)) else str(d)[:10]
            counts[key] = counts.get(key, 0) + n
        before = session.execute(select(func.count()).select_from(User).where(created < since)).scalar_one()
        buckets = []
        for i in range(days):
            d = (start + timedelta(days=i)).isoformat()
            buckets.append({"date": d, "count": counts.get(d, 0)})
        return {"buckets": buckets, "before": before}

    # ---- Analytics > Users: the figures, the lines and the people of one period

    def bucket_of(session: Session, unit: str) -> Callable[[Any], Any]:
        postgres = session.get_bind().dialect.name == "postgresql"

        def bucket(column: Any) -> Any:
            if unit == "day":
                return func.date(column)
            return func.date_trunc("hour", column) if postgres else func.strftime("%Y-%m-%dT%H", column)

        return bucket

    def own_activity(session: Session, start: datetime, end: datetime, unit: str) -> dict[str, dict[str, Any]]:
        """The app's own figures: {label: {buckets: {bucket: n}, users: {id: n}, last: {id: bucket}}}."""
        if app.user_activity is None:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for label, rows in app.user_activity(session, start, end, bucket_of(session, unit)).items():
            buckets: dict[str, int] = {}
            users: dict[str, int] = {}
            last: dict[str, str] = {}
            for user_id, value, n in rows:
                key, uid, n = _bucket_key(value, unit), str(user_id), int(n or 0)
                buckets[key] = buckets.get(key, 0) + n
                users[uid] = users.get(uid, 0) + n
                last[uid] = max(last.get(uid, ""), key)
            out[label] = {"buckets": buckets, "users": users, "last": last}
        return out

    def joined(session: Session, start: datetime, end: datetime) -> list[tuple[Any, Any]]:
        return list(session.execute(select(User.id, created).where(created >= start, created < end)).all())

    @router.get("/users/overview")
    def users_overview(
        period: str = Query("30"),
        _admin: Any = Depends(acting_admin),
        session: Session = Depends(app.session),
    ) -> dict:
        """Each figure of the period with its line: every account so far, active people and the
        signed-in ones (with analytics), new accounts, and the app's own (`user_activity`)."""
        if period not in PERIODS:
            raise HTTPException(status_code=422, detail=f"period must be one of {tuple(PERIODS)}")
        start, end, unit, keys = _window(period)
        new: dict[str, int] = {}
        for _id, at in joined(session, start, end):
            key = _bucket_key(at, unit)
            new[key] = new.get(key, 0) + 1
        before = session.execute(select(func.count()).select_from(User).where(created < start)).scalar_one()
        running, total = [], before
        for key in keys:
            total += new.get(key, 0)
            running.append(total)

        def line(key: str, label: str, hint: str, axis: str, values: dict[str, int], total: Optional[int] = None) -> dict:
            data = [values.get(k, 0) for k in keys]
            return {"key": key, "label": label, "hint": hint, "axis": axis, "data": data,
                    "total": sum(data) if total is None else total}

        series = [{"key": "users", "label": "All users", "hint": "accounts so far", "axis": "count",
                   "data": running, "total": total}]
        stickiness = None
        if app.analytics is not None:
            seen = app.analytics.activity(start, end, unit)
            series.append(line("active", "Active people", "an install counts before sign-in", "people",
                               seen["people"], seen["total_people"]))
            series.append(line("signed_in", "Signed in", "active with an account", "people",
                               seen["signed_in"], seen["total_signed_in"]))
            stickiness = app.analytics.active(days=30)["stickiness"]
        series.append(line("new", "New users", "accounts created", "people", new))
        for label, figures in own_activity(session, start, end, unit).items():
            series.append(line(label, label, "", "count", figures["buckets"]))
        return {"period": period, "unit": unit, "labels": keys, "series": series, "stickiness": stickiness,
                "has_analytics": app.analytics is not None}

    @router.get("/users/active")
    def users_active(
        period: str = Query("30"),
        sort: str = "last_active",
        dir: Literal["asc", "desc"] = "desc",
        skip: int = Query(0, ge=0),
        limit: int = Query(25, ge=1, le=200),
        _admin: Any = Depends(acting_admin),
        session: Session = Depends(app.session),
    ) -> dict:
        """The users of the period's lines: whoever had an event, joined, or did something the
        app counts (`user_activity`). `sort`: last_active, created_at, events, or one of `labels`."""
        if period not in PERIODS:
            raise HTTPException(status_code=422, detail=f"period must be one of {tuple(PERIODS)}")
        start, end, unit, _keys = _window(period)
        seen = app.analytics.people(start, end) if app.analytics is not None else {}
        own = own_activity(session, start, end, unit)
        labels = list(own)
        if sort not in ("last_active", "created_at", "events", *labels):
            raise HTTPException(status_code=400, detail=f"Unknown sort {sort!r}")
        newcomers = {str(uid): _as_datetime(at) for uid, at in joined(session, start, end)}

        # When each was last active: the latest event; else the day (or hour) the app last counted
        # something, or the moment they joined.
        last: dict[str, str] = {}
        for uid, at in newcomers.items():
            last[uid] = at.isoformat() if isinstance(at, datetime) else str(at)
        for figures in own.values():
            for uid, key in figures["last"].items():
                if key > last.get(uid, "")[: len(key)]:
                    last[uid] = key
        for uid, row in seen.items():
            stamp = _naive_utc(row["last"]).isoformat()
            if stamp[:13] >= last.get(uid, "")[:13]:
                last[uid] = stamp

        candidates = []
        for uid in last:
            try:
                candidates.append(coerce_id(uid))
            except HTTPException:  # a `who` that is not a user id
                continue
        existing = {str(i) for (i,) in session.execute(select(User.id).where(User.id.in_(candidates)))} if candidates else set()

        def rank(uid: str) -> Any:
            if sort == "last_active":
                return last[uid]
            if sort == "events":
                return seen.get(uid, {}).get("events", 0)
            return own[sort]["users"].get(uid, 0)

        ids = sorted(existing, key=lambda uid: (last[uid], uid), reverse=True)
        if sort == "created_at":
            order = created.asc() if dir == "asc" else created.desc()
            ids = [str(i) for (i,) in session.execute(
                select(User.id).where(User.id.in_([coerce_id(uid) for uid in ids])).order_by(order, User.id.desc())
            )] if ids else []
        else:
            ids.sort(key=rank, reverse=dir == "desc")
        page = ids[skip: skip + limit]
        users = {str(u.id): u for u in session.execute(
            select(User).where(User.id.in_([coerce_id(uid) for uid in page]))
        ).scalars()} if page else {}
        shown, _labels = items(session, [users[uid] for uid in page if uid in users])
        out = []
        for item in shown:
            uid = str(item.id)
            row = seen.get(uid)
            out.append({
                "id": item.id, "name": item.name, "email": item.email, "created_at": item.created_at,
                "is_premium": item.is_premium, "new": uid in newcomers, "last_active": last[uid],
                "events": row["events"] if row else (0 if app.analytics is not None else None),
                "active_days": row["days"] if row else (0 if app.analytics is not None else None),
                "activity": {label: own[label]["users"].get(uid, 0) for label in labels},
            })
        return {"items": out, "total": len(ids), "labels": labels, "has_analytics": app.analytics is not None}

    @router.patch("/users/{user_id}", response_model=UserItem)
    def set_admin(
        user_id: str,
        body: AdminUpdate,
        admin: Any = Depends(acting_admin),
        session: Session = Depends(app.session),
    ) -> UserItem:
        if not admin_attr:
            raise HTTPException(status_code=400, detail="This app has no admin users")
        user = get_user(session, user_id)
        if same(user.id, getattr(admin, "id", None)) and not body.is_admin:
            raise HTTPException(status_code=400, detail="You can't remove your own admin rights")
        setattr(user, admin_attr, body.is_admin)
        session.add(user)
        session.commit()
        session.refresh(user)
        return items(session, [user])[0][0]

    @router.delete("/users/{user_id}", status_code=204)
    def delete_user(
        user_id: str,
        admin: Any = Depends(acting_admin),
        session: Session = Depends(app.session),
    ) -> Response:
        user = get_user(session, user_id)
        if same(user.id, getattr(admin, "id", None)):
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
            defaults = {j.id: _entry(j) for j in app.cron_defaults()} if editable() else {}
            stored = _overlay() if editable() else {}
            options = app.param_options() if app.param_options and editable() else {}
            scheduled = []
            for job in app.scheduled():
                mine = [r for r in recent if r.get("job_id") == job.id]
                mine.sort(key=lambda r: _naive_utc(r.get("started_at")) or datetime.min, reverse=True)
                default = defaults.get(job.id)
                scheduled.append({
                    "id": job.id,
                    "schedule": job.schedule,
                    "enabled": bool(job.enabled),
                    "params": dict(job.params or {}),
                    "default": default,
                    # Custom: the admin's setting differs from crons.yaml (a stored copy of the
                    # defaults is not custom).
                    "custom": bool(default and job.id in stored and _normal(stored[job.id], default) != default),
                    "last_run": _run(mine[0]) if mine else None,
                    "runs": [_run(r) for r in mine if (_naive_utc(r.get("started_at")) or datetime.min) >= week_ago],
                    "options": options.get(job.id) or {},
                })

        figures = list(app.ops_figures()) if app.ops_figures else []
        return {"queue": queue, "failed": failed or [], "scheduled": scheduled, "figures": figures,
                "editable": editable() and scheduled is not None}

    # ---- config (lfd_config.Config)

    def config() -> Any:
        if app.config is None:
            raise HTTPException(status_code=404, detail="This app has no admin settings")
        return app.config

    @router.get("/config")
    def list_config(_admin: Any = Depends(acting_admin)) -> dict:
        return {"items": config().items()}

    @router.patch("/config")
    def update_config(body: ConfigUpdate, admin: Any = Depends(acting_admin)) -> dict:
        from lfd_config import ConfigError

        by = getattr(admin, "email", None) or (_value(app.gateway_user_email) or "").strip() or "admin"
        try:
            config().update(body.updates, by=by)
        except ConfigError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"items": config().items()}

    @router.get("/config/history")
    def config_history(
        key: Optional[str] = None,
        limit: int = Query(50, ge=1, le=500),
        _admin: Any = Depends(acting_admin),
    ) -> dict:
        return {"items": config().history(key=key, limit=limit)}

    # ---- analytics (lfd_analytics.Analytics)

    def analytics() -> Any:
        if app.analytics is None:
            raise HTTPException(status_code=404, detail="This app has no analytics")
        return app.analytics

    @router.get("/analytics/active")
    def analytics_active(
        days: int = Query(30),
        signed_in: bool = False,
        _admin: Any = Depends(acting_admin),
    ) -> dict:
        if days not in DAYS:
            raise HTTPException(status_code=422, detail=f"days must be one of {DAYS}")
        return analytics().active(days=days, signed_in_only=signed_in)

    @router.get("/analytics/retention")
    def analytics_retention(weeks: int = Query(8, ge=2, le=26), _admin: Any = Depends(acting_admin)) -> dict:
        return analytics().retention(weeks=weeks)

    @router.get("/analytics/events")
    def analytics_events(days: int = Query(7), _admin: Any = Depends(acting_admin)) -> dict:
        if days not in (7, 30):
            raise HTTPException(status_code=422, detail="days must be 7 or 30")
        return analytics().events(days=days)

    # ---- scheduled-job settings (cron_defaults + cron_settings)

    def editable() -> bool:
        return app.cron_defaults is not None and app.cron_settings is not None

    def _overlay() -> dict[str, dict[str, Any]]:
        try:
            return app.cron_settings.overlay() or {}
        except Exception:  # no table yet: nothing stored
            return {}

    def default_of(job_id: str) -> dict[str, Any]:
        if not editable():
            raise HTTPException(status_code=404, detail="Scheduled jobs are not editable in this app")
        for job in app.cron_defaults():
            if job.id == job_id:
                return _entry(job)
        raise HTTPException(status_code=404, detail=f"No scheduled job {job_id!r}")

    @router.put("/ops/scheduled/{job_id}")
    def set_scheduled(job_id: str, body: CronUpdate, _admin: Any = Depends(acting_admin)) -> dict:
        default = default_of(job_id)
        entry = {"enabled": body.enabled, "schedule": " ".join(body.schedule.split()), "params": body.params}
        _check_schedule(entry["schedule"])
        selected = body.params.get("generation_model")
        if selected is not None:
            options = app.param_options() if app.param_options else {}
            allowed = options.get(job_id, {}).get("generation_model", [])
            if not any(item["value"] == selected for item in allowed):
                raise HTTPException(status_code=422, detail="Unsupported generation model for this job")
        if entry == default:
            app.cron_settings.delete(job_id)
        else:
            app.cron_settings.put(job_id, entry)
        return {"id": job_id, **entry, "custom": entry != default}

    @router.delete("/ops/scheduled/{job_id}", status_code=204)
    def reset_scheduled(job_id: str, _admin: Any = Depends(acting_admin)) -> Response:
        default_of(job_id)
        app.cron_settings.delete(job_id)
        return Response(status_code=204)

    return router


def _entry(job: Any) -> dict[str, Any]:
    return {"enabled": bool(job.enabled), "schedule": str(job.schedule), "params": dict(job.params or {})}


def _normal(entry: dict[str, Any], default: dict[str, Any]) -> dict[str, Any]:
    return {
        "enabled": bool(entry.get("enabled", default["enabled"])),
        "schedule": str(entry.get("schedule", default["schedule"])),
        "params": dict(entry.get("params", default["params"]) or {}),
    }


def _check_schedule(schedule: str) -> None:
    """Five fields, UTC; croniter (lfd-jobs needs it) checks each one when it is installed."""
    if len(schedule.split()) != 5:
        raise HTTPException(status_code=422, detail="A schedule has five fields: minute hour day month weekday")
    try:
        from croniter import croniter
    except ImportError:
        return
    if not croniter.is_valid(schedule):
        raise HTTPException(status_code=422, detail=f"Not a valid schedule: {schedule}")


def _run(row: dict) -> dict:
    return {
        "started_at": row.get("started_at"),
        "finished_at": row.get("finished_at"),
        "exit_code": row.get("exit_code"),
        "duration_s": row.get("duration_s"),
        "summary": row.get("summary"),
    }
