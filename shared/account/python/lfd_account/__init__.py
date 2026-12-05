"""Backend side of shared/account/SPEC.md, for every app's API.

- `verify_id_token` and `delete_user` talk to Firebase Admin.
- `sign_in` decides which app user a Firebase token belongs to.
- `sign_in_with_token` and `firebase_router` do POST /auth/firebase for an app's model.

The app keeps its own models and session tokens.
"""

from lfd_account.firebase import (
    Claims,
    FirebaseUnavailable,
    InvalidToken,
    delete_user,
    firebase_app,
    verify_id_token,
)
from lfd_account.session import firebase_router, sign_in_with_token
from lfd_account.sign_in import EMAIL_IN_USE, EmailInUse, SignIn, sign_in

__all__ = [
    "Claims",
    "EMAIL_IN_USE",
    "EmailInUse",
    "FirebaseUnavailable",
    "InvalidToken",
    "SignIn",
    "delete_user",
    "firebase_app",
    "firebase_router",
    "sign_in",
    "sign_in_with_token",
    "verify_id_token",
]
