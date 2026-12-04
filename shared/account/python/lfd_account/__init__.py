"""Backend side of shared/account/SPEC.md, for every app's API.

- `verify_id_token` and `delete_user` talk to Firebase Admin.
- `sign_in` decides which app user a Firebase token belongs to.

The app keeps its own models, routes and session tokens.
"""

from lfd_account.firebase import (
    Claims,
    FirebaseUnavailable,
    InvalidToken,
    delete_user,
    firebase_app,
    verify_id_token,
)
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
    "sign_in",
    "verify_id_token",
]
