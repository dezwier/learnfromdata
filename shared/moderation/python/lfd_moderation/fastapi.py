"""FastAPI routers: one for users filing reports, one for the admin queue."""

from __future__ import annotations

from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel

from lfd_moderation.reports import Filters, ReportError, Reports


def _http(exc: ReportError) -> HTTPException:
    return HTTPException(status_code=exc.status, detail=str(exc))


def _image_type(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _screenshot_response(data: Optional[bytes]) -> Response:
    if not data:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screenshot not found")
    return Response(content=data, media_type=_image_type(data))


def my_report(row) -> Optional[dict]:
    """What a user sees of their own report (no storage keys)."""
    if row is None:
        return None
    return {
        "id": row.id,
        "target_type": row.target_type,
        "target_id": row.target_id,
        "status": row.status,
        "reason_code": row.reason_code,
        "reason_text": row.reason_text,
        "created_at": row.created_at,
        "has_screenshot": bool(row.image_url),
    }


def user_router(
    reports: Reports,
    *,
    current_user: Callable,
    get_session: Callable,
    parse_id: Callable[[str], Any] = int,
    aliases: Optional[dict[str, str]] = None,
    default_type: Optional[str] = None,
) -> APIRouter:
    """``GET /me``, ``GET /me/screenshot``, ``POST ""`` (multipart) and ``DELETE /me``.

    Mount under the app's prefix, e.g. ``/api/v1/content-reports``. ``aliases`` maps
    older field names onto ``target_type``/``target_id`` for released app builds;
    ``default_type`` is used when a request names no type.
    """
    aliases = aliases or {}
    router = APIRouter(tags=["moderation"])

    def normalize(values) -> dict:
        out: dict = {}
        for key, value in values.items():
            if isinstance(value, str) and value.strip() == "":
                continue
            name = aliases.get(key, key)
            out.setdefault(name, value)
        out.setdefault("target_type", default_type)
        return out

    def target_of(values: dict) -> tuple[str, Any]:
        target_type = values.get("target_type")
        if not target_type:
            raise ReportError("target_type is required")
        raw = values.get("target_id")
        if raw is None:
            raise ReportError("target_id is required")
        try:
            return target_type, parse_id(raw)
        except (TypeError, ValueError):
            raise ReportError("invalid target_id") from None

    @router.get("/me")
    def get_my_report(request: Request, user=Depends(current_user), session=Depends(get_session)):
        """The current user's latest report on a target, or null."""
        try:
            target_type, target_id = target_of(normalize(request.query_params))
            reports.target(target_type)
        except ReportError as exc:
            raise _http(exc) from exc
        return my_report(reports.latest(session, user.id, target_type, target_id))

    @router.get("/me/screenshot")
    def get_my_screenshot(
        report_id: int = Query(..., ge=1), user=Depends(current_user), session=Depends(get_session)
    ):
        return _screenshot_response(reports.screenshot(session, report_id, reporter_id=user.id))

    @router.post("", status_code=status.HTTP_201_CREATED)
    async def submit_report(request: Request, user=Depends(current_user), session=Depends(get_session)):
        """Multipart form: target_type, target_id, reason_code, reason_text, optional file ``screenshot``."""
        form = await request.form()
        upload = form.get("screenshot")
        values = normalize({k: v for k, v in form.items() if k != "screenshot"})
        screenshot = await upload.read() if upload is not None and hasattr(upload, "read") else None
        try:
            target_type, target_id = target_of(values)
            target = reports.target(target_type)
            extra = {}
            for name in target.extra:
                if values.get(name) is not None:
                    try:
                        extra[name] = parse_id(values[name])
                    except (TypeError, ValueError):
                        raise ReportError(f"invalid {name}") from None
            row = reports.create(
                session,
                reporter_id=user.id,
                target_type=target_type,
                target_id=target_id,
                reason_code=values.get("reason_code") or "",
                reason_text=values.get("reason_text"),
                screenshot=screenshot or None,
                fields=extra,
            )
        except ReportError as exc:
            raise _http(exc) from exc
        return {"id": row.id}

    @router.delete("/me", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
    def cancel_my_report(report_id: int = Query(..., ge=1), user=Depends(current_user), session=Depends(get_session)):
        """Withdraw a report that nobody has picked up yet."""
        try:
            ok = reports.cancel(session, report_id, user.id)
        except ReportError as exc:
            raise _http(exc) from exc
        if not ok:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return router


class ReportUpdate(BaseModel):
    status: Optional[str] = None
    priority: Optional[int] = None


def admin_router(reports: Reports, *, admin_user: Callable, get_session: Callable) -> APIRouter:
    """The review queue. Mount under e.g. ``/api/v1/admin/content-reports``."""
    router = APIRouter(tags=["moderation-admin"])

    def filters(
        from_: Optional[str] = Query(None, alias="from", description="YYYY-MM-DD, inclusive"),
        to: Optional[str] = Query(None, description="YYYY-MM-DD, inclusive"),
        status: Optional[list[str]] = Query(None),
        reason_code: Optional[list[str]] = Query(None),
        target_type: Optional[list[str]] = Query(None),
        priority_min: Optional[int] = Query(None),
        priority_max: Optional[int] = Query(None),
    ) -> Filters:
        return Filters(
            from_day=from_,
            to_day=to,
            statuses=status or (),
            reasons=reason_code or (),
            target_types=target_type or (),
            priority_min=priority_min,
            priority_max=priority_max,
        )

    def item(row, label: str) -> dict:
        target = reports._targets.get(row.target_type)
        return {
            "id": row.id,
            "target_type": row.target_type,
            "target_id": row.target_id,
            "target_label": label,
            "extra": {name: getattr(row, name, None) for name in (target.extra if target else ())},
            "reason_code": row.reason_code,
            "reason_text": row.reason_text,
            "status": row.status,
            "priority": row.priority,
            "created_at": row.created_at,
            "has_screenshot": bool(row.image_url),
            "reported_by_user_id": row.reported_by_user_id,
            "owned_by_user_id": row.owned_by_user_id,
        }

    @router.get("")
    def list_reports(
        f: Filters = Depends(filters),
        skip: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=200),
        _admin=Depends(admin_user),
        session=Depends(get_session),
    ):
        """Highest priority first, then oldest."""
        try:
            rows, total = reports.queue(session, f, skip=skip, limit=limit)
        except ReportError as exc:
            raise _http(exc) from exc
        return {"items": [item(r, label) for r, label in rows], "total": total}

    @router.get("/over-time")
    def reports_over_time(f: Filters = Depends(filters), _admin=Depends(admin_user), session=Depends(get_session)):
        """New reports per UTC day."""
        try:
            pairs = reports.per_day(session, f)
        except ReportError as exc:
            raise _http(exc) from exc
        return {"buckets": [{"date": d, "count": n} for d, n in pairs]}

    @router.get("/dimensions")
    def report_dimensions(_admin=Depends(admin_user), session=Depends(get_session)):
        return reports.dimensions(session)

    @router.get("/{report_id}/screenshot")
    def report_screenshot(report_id: int, _admin=Depends(admin_user), session=Depends(get_session)):
        return _screenshot_response(reports.screenshot(session, report_id))

    @router.patch("/{report_id}")
    def update_report(report_id: int, body: ReportUpdate, _admin=Depends(admin_user), session=Depends(get_session)):
        try:
            row = reports.update(session, report_id, status=body.status, priority=body.priority)
        except ReportError as exc:
            raise _http(exc) from exc
        if row is None:
            raise HTTPException(status_code=404, detail="Report not found")
        return {"id": row.id, "status": row.status, "priority": row.priority}

    return router
