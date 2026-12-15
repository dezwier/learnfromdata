"""POST /auth/firebase for an app's model: verify, find or create, save.

The app gives its user model (with `firebase_uid` and `email` columns), how to
create a user, and how to answer. Works with SQLModel and SQLAlchemy sessions.
"""

from __future__ import annotations

from typing import Any, Callable

from sqlalchemy import func, select

from lfd_account import firebase
from lfd_account.firebase import Claims
from lfd_account.sign_in import SignIn, sign_in


def sign_in_with_token(
    session,
    id_token: str,
    *,
    model: type,
    create: Callable[[Claims], Any],
    verify: Callable[[str], Claims] | None = None,
    uid_exists: Callable[[str], bool] | None = None,
) -> SignIn:
    """The user of a Firebase ID token, added to the session and flushed (not committed).

    Raises InvalidToken (answer 401), EmailInUse (409) or FirebaseUnavailable (503).
    `verify` defaults to lfd_account.firebase.verify_id_token and `uid_exists` to
    lfd_account.firebase.user_exists (tests patch those).
    """
    claims = (verify or firebase.verify_id_token)(id_token)

    def first(stmt):
        return session.execute(stmt).scalars().first()

    result = sign_in(
        claims,
        by_uid=lambda uid: first(select(model).where(model.firebase_uid == uid)),
        by_email=lambda email: first(select(model).where(func.lower(model.email) == email)),
        create=create,
        uid_exists=uid_exists or firebase.user_exists,
    )
    session.add(result.user)
    session.flush()
    return result


def firebase_router(
    *,
    model: type,
    get_session: Callable,
    create: Callable[[Any, Claims, Any], Any],
    respond: Callable[[Any, Any], Any],
    response_model: Any = None,
    body_model: type | None = None,
    after_create: Callable[[Any, Any], None] | None = None,
    path: str = "/auth/firebase",
):
    """FastAPI router with POST {path}: 401 bad token, 409 EMAIL_IN_USE, 503 no Firebase.

    - `create(session, claims, body)` builds a new user (not yet added).
    - `after_create(session, user)` runs after the first commit of a new user.
    - `respond(session, user)` returns the app session (token and user).
    - `body_model` must have `id_token`; extra fields (for example languages) reach `create`.
    """
    from fastapi import APIRouter, Depends, HTTPException, status

    from lfd_account.firebase import FirebaseUnavailable, InvalidToken
    from lfd_account.sign_in import EMAIL_IN_USE, EmailInUse

    body_model = body_model or _firebase_login()
    router = APIRouter(tags=["auth"])

    def login_firebase(body, session=Depends(get_session)):
        """Exchange a Firebase ID token for an app session, creating the user if new."""
        try:
            result = sign_in_with_token(
                session, body.id_token, model=model, create=lambda c: create(session, c, body)
            )
        except InvalidToken as error:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(error)) from error
        except EmailInUse as error:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=EMAIL_IN_USE) from error
        except FirebaseUnavailable as error:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
        session.commit()
        session.refresh(result.user)
        if result.created and after_create is not None:
            after_create(session, result.user)
        return respond(session, result.user)

    login_firebase.__annotations__["body"] = body_model
    router.add_api_route(path, login_firebase, methods=["POST"], response_model=response_model)
    return router


_FirebaseLogin = None


def _firebase_login():
    global _FirebaseLogin
    if _FirebaseLogin is None:
        from pydantic import BaseModel

        class FirebaseLogin(BaseModel):
            id_token: str

        _FirebaseLogin = FirebaseLogin
    return _FirebaseLogin
