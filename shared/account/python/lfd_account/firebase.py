"""Firebase Admin, initialised once per process.

Credentials: the FIREBASE_SERVICE_ACCOUNT_JSON environment variable (the raw
key JSON of the app's Firebase project), else Application Default
Credentials. FIREBASE_AUTH_EMULATOR_HOST is honoured by firebase_admin itself.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_app = None


class FirebaseUnavailable(RuntimeError):
    """Firebase Admin could not start (missing or broken credentials)."""


class InvalidToken(ValueError):
    """The ID token is expired, malformed or from another project."""


@dataclass(frozen=True)
class Claims:
    """What the app needs from a verified ID token. Email is lowercased."""

    uid: str
    email: str | None
    email_verified: bool
    name: str | None = None
    picture: str | None = None
    provider: str | None = None


def firebase_app(service_account_json: str | None = None):
    """The Firebase Admin app. Pass the key JSON to override the env variable."""
    global _app
    if _app is not None:
        return _app
    try:
        import firebase_admin
        from firebase_admin import credentials

        if firebase_admin._apps:
            _app = firebase_admin.get_app()
            return _app
        raw = (service_account_json or os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "")).strip()
        cred = credentials.Certificate(json.loads(raw)) if raw else None
        try:
            _app = firebase_admin.initialize_app(cred) if cred else firebase_admin.initialize_app()
        except ValueError:
            # lfd-app-check started the default app meanwhile, on another thread: use that one
            if not firebase_admin._apps:
                raise
            _app = firebase_admin.get_app()
    except Exception as exc:
        logger.exception("Firebase Admin init failed")
        raise FirebaseUnavailable("Firebase is not configured") from exc
    return _app


def verify_id_token(id_token: str) -> Claims:
    """Claims of a valid Firebase ID token; InvalidToken otherwise."""
    from firebase_admin import auth

    firebase_app()
    try:
        decoded = auth.verify_id_token(id_token)
    except auth.ExpiredIdTokenError as exc:
        raise InvalidToken("Firebase token has expired") from exc
    except Exception as exc:
        logger.warning("Firebase token verification failed: %s", exc)
        raise InvalidToken("Invalid Firebase token") from exc
    uid = decoded.get("uid") or decoded.get("user_id")
    if not uid:
        raise InvalidToken("Firebase token has no uid")
    return Claims(
        uid=uid,
        email=(decoded.get("email") or "").strip().lower() or None,
        email_verified=bool(decoded.get("email_verified")),
        name=decoded.get("name"),
        picture=decoded.get("picture"),
        provider=(decoded.get("firebase") or {}).get("sign_in_provider"),
    )


def user_exists(uid: str) -> bool:
    """Whether Firebase still has this uid. When Firebase cannot answer, assume it does:
    callers use False to hand the uid's app user to someone else."""
    from firebase_admin import auth

    try:
        firebase_app()
        auth.get_user(uid)
    except auth.UserNotFoundError:
        return False
    except Exception:
        logger.exception("Could not look up Firebase user %s; treating it as existing", uid)
        return True
    return True


def delete_user(uid: str | None) -> None:
    """Delete the Firebase user. No uid or an already deleted user is fine."""
    if not uid:
        return
    from firebase_admin import auth

    firebase_app()
    try:
        auth.delete_user(uid)
    except auth.UserNotFoundError:
        return


def delete_user_after_rows(uid: str | None) -> bool:
    """Delete the Firebase user once the app's rows are committed; True when it is gone.

    Account deletion deletes the rows first: Firebase first would leave, when the rows then fail,
    a user who cannot sign in (a new sign-in's email still belongs to the old row) and whose data
    stays. Here a failure is logged, never raised: the data is gone, so the request succeeded, and
    the leftover sign-in can only open a new, empty account.
    """
    try:
        delete_user(uid)
    except Exception:
        logger.exception("Account rows deleted but Firebase user %s was not; delete it in the console", uid)
        return False
    return True
