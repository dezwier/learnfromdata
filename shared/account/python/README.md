# lfd-account (Python)

The backend side of [../SPEC.md](../SPEC.md), shared by the apps' FastAPI backends: Firebase Admin (verify ID tokens, delete users) and the sign-in rules of `POST /auth/firebase`. No models, routes or session tokens; each app keeps those.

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

Account deletion: `delete_user(firebase_uid)` before deleting the app rows.

Install with `[fastapi]` for the router: `lfd-account[fastapi] @ ...`.

## Test

```bash
pip install -e . pytest && pytest
```
