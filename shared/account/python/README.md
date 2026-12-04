# lfd-account (Python)

The backend side of [../SPEC.md](../SPEC.md), shared by the apps' FastAPI backends: Firebase Admin (verify ID tokens, delete users) and the sign-in rules of `POST /auth/firebase`. No models, routes or session tokens; each app keeps those.

## Install

Pin a commit of this repo (Railway images have no git, so use the archive URL):

```
lfd-account @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/account/python
```

Set `FIREBASE_SERVICE_ACCOUNT_JSON` to the key JSON of the app's Firebase project.

## Use

```python
from lfd_account import EMAIL_IN_USE, EmailInUse, InvalidToken, delete_user, sign_in, verify_id_token

@router.post("/auth/firebase")
def login_firebase(body: FirebaseLogin, db: Session = Depends(get_db)):
    try:
        claims = verify_id_token(body.id_token)
    except InvalidToken as error:
        raise HTTPException(401, str(error))
    try:
        result = sign_in(
            claims,
            by_uid=lambda uid: db.query(User).filter(User.firebase_uid == uid).first(),
            by_email=lambda email: db.query(User).filter(func.lower(User.email) == email).first(),
            create=lambda c: User(firebase_uid=c.uid, email=c.email, name=c.name),
        )
    except EmailInUse:
        raise HTTPException(409, EMAIL_IN_USE)
    db.add(result.user)
    db.commit()
    return session_for(result.user)
```

`DELETE /account` calls `delete_user(user.firebase_uid)` before deleting the app's rows, so a Firebase failure deletes nothing.

## Test

```bash
pip install -e . pytest && pytest
```
