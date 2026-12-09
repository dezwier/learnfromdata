"""Backend side of shared/account/SPEC.md, for every app's API.

- `verify_id_token`, `delete_user` and `delete_user_after_rows` talk to Firebase Admin.
- `sign_in` decides which app user a Firebase token belongs to.
- `sign_in_with_token` and `firebase_router` do POST /auth/firebase for an app's model.
- `AppTokens` issues and checks the app's own JWT; `UserAuth` turns it into the signed-in user.
- `account_router` and `username_router` are the account and profile routes.
- `AVATAR_IDS`, `resolve_avatar` and `check_avatar`: the avatar a user picks instead of a photo.

The app keeps its own models.
"""

from lfd_account.avatars import AVATAR_IDS, check_avatar, fallback_avatar, is_avatar, resolve_avatar
from lfd_account.firebase import (
    Claims,
    FirebaseUnavailable,
    InvalidToken,
    delete_user,
    delete_user_after_rows,
    firebase_app,
    verify_id_token,
)
from lfd_account.routes import account_router, unique_username, username_router, username_taken
from lfd_account.session import firebase_router, sign_in_with_token
from lfd_account.sign_in import EMAIL_IN_USE, EmailInUse, SignIn, sign_in
from lfd_account.tokens import AppTokens, UserAuth

__all__ = [
    "AVATAR_IDS",
    "AppTokens",
    "Claims",
    "EMAIL_IN_USE",
    "EmailInUse",
    "FirebaseUnavailable",
    "InvalidToken",
    "SignIn",
    "UserAuth",
    "account_router",
    "check_avatar",
    "fallback_avatar",
    "is_avatar",
    "resolve_avatar",
    "delete_user",
    "delete_user_after_rows",
    "firebase_app",
    "firebase_router",
    "sign_in",
    "sign_in_with_token",
    "unique_username",
    "username_router",
    "username_taken",
    "verify_id_token",
]
