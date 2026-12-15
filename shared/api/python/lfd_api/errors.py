"""The app's own errors and how every error becomes JSON (``{"detail", "type"}``).

Raise ``NotFoundError("Topic not found")`` anywhere; ``add_error_handlers(app)`` answers
404 ``{"detail": "Topic not found", "type": "NotFoundError"}``. An app may subclass these
(the type is the class name); ``AppError`` itself and unknown subclasses answer 500.
"""
from __future__ import annotations

import logging
import traceback
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base of the app's own errors."""

    status_code = 500


class ValidationError(AppError):
    """Invalid input or a broken business rule: 400."""

    status_code = 400


class NotFoundError(AppError):
    status_code = 404


class ConflictError(AppError):
    """For example a duplicate entry: 409."""

    status_code = 409


class AuthenticationError(AppError):
    status_code = 401


class AuthorizationError(AppError):
    status_code = 403


class InfrastructureError(AppError):
    """Storage or an upstream service failed: 500."""

    status_code = 500


INTERNAL_ERROR = "An internal server error occurred."


def add_error_handlers(
    app,
    *,
    development: bool = False,
    internal_detail: str = INTERNAL_ERROR,
    echo_validation_body: bool = False,
    database_errors: bool = False,
    report: Optional[Callable[[BaseException], None]] = None,
) -> None:
    """422 for invalid requests, the ``AppError`` statuses, and 500 for anything else.

    - ``development``: a 500 shows the exception and its traceback.
    - ``internal_detail``: what a 500 says otherwise.
    - ``echo_validation_body``: a 422 also logs and returns the request ``body`` (not for uploads).
    - ``database_errors``: a full connection pool or a dropped connection answers 503 (retry) instead of 500.
    - ``report``: called with every unexpected exception (``lfd_errors.capture``).
    """
    from fastapi import Request, status
    from fastapi.encoders import jsonable_encoder
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        # A validator's ValueError sits in ctx as an exception object: encode it, or the 422 is a 500.
        # Warnings, not errors: a bad request is the caller's mistake (often a bot), not a crash for Sentry.
        errors = jsonable_encoder(exc.errors())
        if not echo_validation_body:
            logger.warning("Validation error on %s %s: %s", request.method, request.url.path, exc.errors())
            return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content={"detail": errors})
        body_content = None
        if "multipart/form-data" not in request.headers.get("content-type", ""):
            try:
                body = await request.body()
                body_content = body.decode("utf-8") if body else None
            except Exception:  # noqa: BLE001
                body_content = None
        logger.warning("Validation error on %s %s", request.method, request.url.path)
        logger.warning("Request body: %s", body_content if body_content else "empty or multipart")
        logger.warning("Validation errors: %s", exc.errors())
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": errors, "body": body_content},
        )

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError):
        logger.warning(
            "Application exception on %s %s: %s: %s", request.method, request.url.path, type(exc).__name__, exc
        )
        return JSONResponse(
            status_code=getattr(exc, "status_code", 500),
            content={"detail": str(exc), "type": type(exc).__name__},
        )

    if database_errors:
        from sqlalchemy.exc import OperationalError
        from sqlalchemy.exc import TimeoutError as PoolTimeout

        @app.exception_handler(PoolTimeout)
        async def pool_timeout_handler(request: Request, exc: PoolTimeout):
            logger.error("DB pool exhausted on %s %s: %s", request.method, request.url.path, exc)
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "detail": (
                        "Database connection pool exhausted — too many concurrent "
                        "requests. Wait a moment and try again."
                    ),
                    "type": "DatabasePoolTimeout",
                },
            )

        @app.exception_handler(OperationalError)
        async def operational_error_handler(request: Request, exc: OperationalError):
            logger.error("DB operational error on %s %s: %s", request.method, request.url.path, exc)
            detail = str(exc.orig) if getattr(exc, "orig", None) else str(exc)
            # Statement timeout or SSL drop: the client should retry rather than see a 500.
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "detail": f"Database temporarily unavailable. {detail[:180]}",
                    "type": "DatabaseOperationalError",
                },
            )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled exception on %s %s", request.method, request.url.path, exc_info=exc)
        if report is not None:
            report(exc)
        if development:
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": str(exc), "type": type(exc).__name__, "traceback": traceback.format_exc()},
            )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": internal_detail, "type": "InternalServerError"},
        )
