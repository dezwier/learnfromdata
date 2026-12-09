# lfd-account (Python)

The backend side of [../SPEC.md](../SPEC.md), shared by the apps' FastAPI backends: Firebase Admin (verify ID tokens, delete users), the sign-in rules of `POST /auth/firebase`, the app's own JWT (`AppTokens`) and signed-in user (`UserAuth`), and the account and profile routes (`account_router`, `username_router`, `profile_jpeg`). Each app keeps its models.

## Install

Pin a commit of this repo (Railway images have no git, so use the archive URL):

```
lfd-account @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/account/python
```

Set `FIREBASE_SERVICE_ACCOUNT_JSON` to the key JSON of the app's Firebase project.

## Use

`POST /auth/firebase` in one call; the app gives its model, how to create a user and how to answer:

```python
from lfd_account import firebase_router

app.include_router(
    firebase_router(
        model=User,                      # needs firebase_uid and email columns
        get_session=get_session,
        create=lambda session, claims, body: User(firebase_uid=claims.uid, email=claims.email, ...),
        respond=lambda session, user: AuthResponse(user=..., access_token=create_access_token(user.id)),
        response_model=AuthResponse,
        body_model=FirebaseLoginRequest,  # optional: id_token plus app fields, passed to create
        after_create=None,               # optional: (session, user) after a new user's first commit
    ),
    prefix="/api/v1",
)
```

Errors: 401 bad token, 409 `EMAIL_IN_USE`, 503 Firebase not configured. An app with its own error format calls `sign_in_with_token(session, id_token, model=User, create=...)` and maps `InvalidToken`, `EmailInUse` and `FirebaseUnavailable` itself. Tests patch `lfd_account.firebase.verify_id_token`.

The session and the signed-in user:

```python
from lfd_account import AppTokens, UserAuth, account_router, username_router

tokens = AppTokens(settings)                     # secret_key, algorithm, access_token_expire_minutes
auth = UserAuth(tokens, User, get_session)       # 401 "Not authenticated" without a token; options for the app's own answers
create_access_token, verify_token = tokens.create, tokens.verify
get_current_user, get_current_user_optional, get_current_admin_user = auth.current_user, auth.optional_user, auth.admin_user

app.include_router(account_router(current_user=get_current_user, get_session=get_session,
                                  delete_data=delete_user_data, delete_account=delete_user_account), prefix="/api/v1")
app.include_router(username_router(model=User, current_user=get_current_user, get_session=get_session), prefix="/api/v1")
```

Account deletion: commit the app rows, then `delete_user_after_rows(firebase_uid)` (a Firebase failure is logged, not raised).

Avatars (no photo uploads): store the id the phone sends in `PATCH /auth/update-profile` `{avatar}` after `check_avatar(value)`, and return `avatar: resolve_avatar(user.avatar, user.id)` with the user, so everyone has one.

Install with `[fastapi]` for the router: `lfd-account[fastapi] @ ...`.

## Test

```bash
pip install -e . pytest && pytest
```
