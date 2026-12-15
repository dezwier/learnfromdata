"""Edge rules of POST /auth/firebase (SPEC.md, Rules for POST /auth/firebase): repeated sign-ins,
case of emails, adoption, the error shapes, and the route's 401/409/503/422."""

from dataclasses import dataclass

import pytest
from lfd_account import (
    EMAIL_IN_USE,
    Claims,
    EmailInUse,
    FirebaseUnavailable,
    InvalidToken,
    firebase,
    firebase_router,
    sign_in,
    sign_in_with_token,
)
from sqlalchemy import Integer, String, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool

# --- sign_in, ORM-free --------------------------------------------------------------------------


@dataclass
class Person:
    email: str | None
    firebase_uid: str | None = None


class Store:
    def __init__(self, *users):
        self.users = list(users)
        self.created = 0

    def by_uid(self, uid):
        return next((u for u in self.users if u.firebase_uid == uid), None)

    def by_email(self, email):
        return next((u for u in self.users if (u.email or "").lower() == email), None)

    def create(self, claims):
        self.created += 1
        user = Person(email=claims.email, firebase_uid=claims.uid)
        self.users.append(user)
        return user

    def sign_in(self, claims):
        return sign_in(claims, by_uid=self.by_uid, by_email=self.by_email, create=self.create)


def claims(uid, email, verified=True):
    return Claims(uid=uid, email=email, email_verified=verified)


def test_repeated_sign_in_creates_one_user():
    store = Store()
    first = store.sign_in(claims("u1", "a@x.com"))
    second = store.sign_in(claims("u1", "a@x.com"))
    assert first.created and not second.created
    assert second.user is first.user and store.created == 1


def test_adopted_user_is_found_by_uid_next_time():
    old = Person("old@x.com")
    store = Store(old)
    assert not store.sign_in(claims("u2", "old@x.com")).created
    again = store.sign_in(claims("u2", "old@x.com"))
    assert again.user is old and not again.created and store.created == 0


def test_adopted_user_cannot_be_adopted_again_by_another_uid():
    store = Store(Person("old@x.com"))
    store.sign_in(claims("u2", "old@x.com"))
    with pytest.raises(EmailInUse):
        store.sign_in(claims("u3", "old@x.com"))


def test_known_uid_wins_over_an_email_of_someone_else():
    # The uid is the identity: a known uid signs in even when the token's email is another user's.
    me, other = Person("me@x.com", "u1"), Person("other@x.com", "u2")
    result = Store(me, other).sign_in(claims("u1", "other@x.com"))
    assert result.user is me and me.email == "me@x.com" and other.email == "other@x.com"


def test_known_uid_without_email_in_token_keeps_the_email():
    me = Person("me@x.com", "u1")
    Store(me).sign_in(claims("u1", None, verified=False))
    assert me.email == "me@x.com"


def test_case_only_difference_is_not_rewritten():
    me = Person("Me@X.com", "u1")
    Store(me).sign_in(claims("u1", "me@x.com"))
    assert me.email == "Me@X.com"


def test_user_without_stored_email_gets_the_verified_one():
    me = Person(None, "u1")
    Store(me).sign_in(claims("u1", "new@x.com"))
    assert me.email == "new@x.com"


def test_unverified_new_email_of_nobody_creates_a_user():
    # Without a matching user, verification does not matter: the uid gets a new account.
    result = Store().sign_in(claims("u1", "new@x.com", verified=False))
    assert result.created and result.user.email == "new@x.com"


def test_email_in_use_does_not_create_or_change_anything():
    other = Person("a@x.com", "u1")
    store = Store(other)
    with pytest.raises(EmailInUse):
        store.sign_in(claims("u2", "a@x.com"))
    assert store.created == 0 and other.firebase_uid == "u1" and len(store.users) == 1


def test_unverified_email_does_not_adopt_a_pre_firebase_user():
    old = Person("old@x.com")
    with pytest.raises(EmailInUse):
        Store(old).sign_in(claims("u2", "old@x.com", verified=False))
    assert old.firebase_uid is None


def test_email_in_use_shape():
    assert EMAIL_IN_USE["code"] == "email_in_use"
    assert isinstance(EMAIL_IN_USE["message"], str) and EMAIL_IN_USE["message"]


# --- sign_in_with_token and firebase_router, on SQLAlchemy --------------------------------------


class Base(DeclarativeBase):
    pass


class Account(Base):
    __tablename__ = "account"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str | None] = mapped_column(String, nullable=True)
    firebase_uid: Mapped[str | None] = mapped_column(String, nullable=True)


TOKENS = {
    "new": Claims(uid="u1", email="new@x.com", email_verified=True),
    "legacy": Claims(uid="u5", email="legacy@x.com", email_verified=True),
    "legacy-unverified": Claims(uid="u6", email="legacy@x.com", email_verified=False),
    "moved": Claims(uid="u1", email="moved@x.com", email_verified=True),
}


def verify(token):
    if token == "down":
        raise FirebaseUnavailable("Firebase is not configured")
    if token not in TOKENS:
        raise InvalidToken("Invalid Firebase token")
    return TOKENS[token]


@pytest.fixture
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = Session(engine)
    session.add(Account(email="Legacy@X.com"))  # from before Firebase: no uid, mixed case
    session.commit()
    return session


def create(c):
    return Account(email=c.email, firebase_uid=c.uid)


def test_legacy_email_is_matched_case_insensitively(db):
    result = sign_in_with_token(db, "legacy", model=Account, create=create, verify=verify)
    assert not result.created and result.user.firebase_uid == "u5"
    assert db.execute(select(func.count()).select_from(Account)).scalar() == 1


def test_sign_in_with_token_flushes_but_does_not_commit(db):
    result = sign_in_with_token(db, "new", model=Account, create=create, verify=verify)
    assert result.user.id is not None
    db.rollback()
    assert db.execute(select(Account).where(Account.firebase_uid == "u1")).scalars().first() is None


def test_sign_in_with_token_passes_refusals_on(db):
    with pytest.raises(InvalidToken):
        sign_in_with_token(db, "nope", model=Account, create=create, verify=verify)
    with pytest.raises(FirebaseUnavailable):
        sign_in_with_token(db, "down", model=Account, create=create, verify=verify)
    with pytest.raises(EmailInUse):
        sign_in_with_token(db, "legacy-unverified", model=Account, create=create, verify=verify)


@pytest.fixture
def client(db, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setattr(firebase, "verify_id_token", verify)
    monkeypatch.setattr(firebase, "user_exists", lambda uid: True)
    created = []
    app = FastAPI()
    app.include_router(
        firebase_router(
            model=Account,
            get_session=lambda: db,
            create=lambda s, c, body: Account(email=c.email, firebase_uid=c.uid),
            respond=lambda s, u: {"id": u.id, "email": u.email},
            after_create=lambda s, u: created.append(u.id),
        )
    )
    c = TestClient(app)
    c.db, c.created = db, created
    return c


def test_route_error_shapes(client):
    bad = client.post("/auth/firebase", json={"id_token": "nope"})
    assert bad.status_code == 401 and bad.json() == {"detail": "Invalid Firebase token"}
    down = client.post("/auth/firebase", json={"id_token": "down"})
    assert down.status_code == 503 and down.json() == {"detail": "Firebase is not configured"}
    taken = client.post("/auth/firebase", json={"id_token": "legacy-unverified"})
    assert taken.status_code == 409 and taken.json() == {"detail": EMAIL_IN_USE}
    assert client.created == []


@pytest.mark.parametrize("body", [{}, {"id_token": None}, {"token": "new"}])
def test_route_needs_an_id_token(client, body):
    assert client.post("/auth/firebase", json=body).status_code == 422


def test_after_create_runs_once_and_not_for_adoption(client):
    first = client.post("/auth/firebase", json={"id_token": "new"}).json()
    client.post("/auth/firebase", json={"id_token": "new"})
    client.post("/auth/firebase", json={"id_token": "legacy"})
    assert client.created == [first["id"]]


def test_adoption_is_committed(client):
    r = client.post("/auth/firebase", json={"id_token": "legacy"})
    assert r.status_code == 200 and r.json()["email"] == "Legacy@X.com"
    client.db.expire_all()
    assert client.db.execute(select(Account).where(Account.firebase_uid == "u5")).scalars().one().id == r.json()["id"]


def test_email_change_reaches_the_app_on_the_next_exchange(client):
    first = client.post("/auth/firebase", json={"id_token": "new"}).json()
    moved = client.post("/auth/firebase", json={"id_token": "moved"}).json()
    assert moved == {"id": first["id"], "email": "moved@x.com"}


def test_failed_sign_in_leaves_no_row(client):
    client.post("/auth/firebase", json={"id_token": "legacy-unverified"})
    assert client.db.execute(select(func.count()).select_from(Account)).scalar() == 1
