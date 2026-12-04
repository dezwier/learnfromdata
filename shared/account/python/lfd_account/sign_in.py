"""Which app user a Firebase sign-in belongs to (SPEC.md, rules for POST /auth/firebase).

ORM-free: the app passes lookups and a constructor. Users need `firebase_uid`
and `email` attributes; the app adds new users to its session and commits.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

from lfd_account.firebase import Claims

logger = logging.getLogger(__name__)

U = TypeVar("U")

EMAIL_IN_USE = {
    "code": "email_in_use",
    "message": "This email already belongs to another account. Sign in with that account instead.",
}


class EmailInUse(Exception):
    """Answer 409 with EMAIL_IN_USE as the detail."""


@dataclass
class SignIn(Generic[U]):
    user: U
    created: bool


def sign_in(
    claims: Claims,
    *,
    by_uid: Callable[[str], U | None],
    by_email: Callable[[str], U | None],
    create: Callable[[Claims], U],
) -> SignIn[U]:
    """Find the user of a Firebase uid, adopting or creating it.

    - The uid is the identity.
    - A user from before Firebase (no uid) with the token's email is adopted
      when that email is verified.
    - Any other new uid whose email has a user raises EmailInUse.
    - A verified email nobody else has overwrites the stored one.

    `by_email` gets a lowercased email and should match case-insensitively.
    """
    user = by_uid(claims.uid)
    if user is not None:
        _sync_email(user, claims, by_email)
        return SignIn(user, created=False)

    if claims.email:
        existing = by_email(claims.email)
        if existing is not None:
            if getattr(existing, "firebase_uid", None) or not claims.email_verified:
                raise EmailInUse()
            existing.firebase_uid = claims.uid
            return SignIn(existing, created=False)

    return SignIn(create(claims), created=True)


def _sync_email(user, claims: Claims, by_email) -> None:
    email = claims.email
    if not email or not claims.email_verified or (user.email or "").lower() == email:
        return
    owner = by_email(email)
    if owner is not None and owner is not user:
        logger.warning("Verified email of uid %s belongs to another user; not synced", claims.uid)
        return
    user.email = email
