"""Backend side of shared/account/SPEC.md, for every app's API.

- `verify_id_token`, `delete_user` and `delete_user_after_rows` talk to Firebase Admin.
- `sign_in` decides which app user a Firebase token belongs to.
- `sign_in_with_token` and `firebase_router` do POST /auth/firebase for an app's model.
- `AppTokens` issues and checks the app's own JWT; `UserAuth` turns it into the signed-in user.
- `account_router`, `username_router` and `profile_jpeg` are the account and profile routes.

The app keeps its own models.
"""

from lfd_account.firebase import (
    Claims,
    FirebaseUnavailable,
    InvalidToken,
    delete_user,
    delete_user_after_rows,
    firebase_app,
    verify_id_token,
)
from lfd_account.routes import account_router, profile_jpeg, unique_username, username_router, username_taken
from lfd_account.session import firebase_router, sign_in_with_token
from lfd_account.sign_in import EMAIL_IN_USE, EmailInUse, SignIn, sign_in
from lfd_account.tokens import AppTokens, UserAuth

__all__ = [
    "AppTokens",
    "Claims",
    "EMAIL_IN_USE",
    "EmailInUse",
    "FirebaseUnavailable",
    "InvalidToken",
    "SignIn",
    "UserAuth",
    "account_router",
    "delete_user",
    "delete_user_after_rows",
    "firebase_app",
    "firebase_router",
    "profile_jpeg",
    "sign_in",
    "sign_in_with_token",
    "unique_username",
    "username_router",
    "username_taken",
    "verify_id_token",
]
