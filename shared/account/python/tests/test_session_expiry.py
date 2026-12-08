"""The app's own JWT: expiry timing, refused tokens, and what the auth dependencies answer for them."""

import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import jwt
import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from lfd_account import AppTokens, UserAuth, account_router, username_router
from sqlalchemy import Boolean, Column, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base

Base = declarative_base()


class User(Base):
    __tablename__ = "user"
    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True)
    is_admin = Column(Boolean, default=False)


SECRET = "test-secret-long-enough-for-hmac-sha-256-and-512-keys-0123456789"
WEEK = 7 * 24 * 60


def make_tokens(minutes=WEEK, **kw):
    return AppTokens(SimpleNamespace(secret_key=SECRET, algorithm="HS256", access_token_expire_minutes=minutes), **kw)


# --- AppTokens --------------------------------------------------------------------------------


def test_default_lifetime_comes_from_settings():
    tokens = make_tokens(WEEK)
    before = datetime.now(timezone.utc)
    exp = tokens.verify(tokens.create({"sub": "1"}))["exp"]
    expected = (before + timedelta(minutes=WEEK)).timestamp()
    assert expected - 5 <= exp <= expected + 5


def test_settings_are_read_on_every_call():
    settings = SimpleNamespace(secret_key="one" * 11, algorithm="HS256", access_token_expire_minutes=60)
    tokens = AppTokens(settings)
    token = tokens.create({"sub": "1"})
    settings.secret_key = "two" * 11  # a rotated secret refuses tokens signed with the old one
    assert tokens.verify(token) is None
    settings.access_token_expire_minutes = 1
    exp = tokens.verify(tokens.create({"sub": "1"}))["exp"]
    assert exp <= time.time() + 61


def test_expires_delta_overrides_settings():
    tokens = make_tokens(WEEK)
    exp = tokens.verify(tokens.create({"sub": "1"}, expires_delta=timedelta(minutes=5)))["exp"]
    assert exp <= time.time() + 5 * 60 + 1


def test_token_is_valid_just_before_expiry_and_refused_just_after():
    tokens = make_tokens()
    assert tokens.verify(tokens.create({"sub": "1"}, expires_delta=timedelta(seconds=30))) is not None
    assert tokens.verify(tokens.create({"sub": "1"}, expires_delta=timedelta(seconds=-1))) is None


def test_expiry_has_no_leeway():
    # No leeway: a session one second past its exp is refused.
    tokens = make_tokens()
    now = int(time.time())
    token = jwt.encode({"sub": "1", "exp": now - 1}, SECRET, algorithm="HS256")
    assert tokens.verify(token) is None


def test_create_does_not_change_the_callers_data():
    data = {"sub": "1"}
    make_tokens().create(data)
    assert data == {"sub": "1"}


def test_exp_in_data_is_replaced_by_the_lifetime():
    tokens = make_tokens(60)
    far = int(time.time()) + 10 * 365 * 24 * 3600
    exp = tokens.verify(tokens.create({"sub": "1", "exp": far}))["exp"]
    assert exp <= time.time() + 3601


@pytest.mark.parametrize(
    "token",
    [
        "",
        "abc",
        "a.b.c",
        jwt.encode({"sub": "1"}, SECRET, algorithm="HS512"),  # other algorithm
        jwt.encode({"sub": "1"}, "wrong" * 8, algorithm="HS256"),  # other secret
    ],
)
def test_refused_tokens(token):
    assert make_tokens().verify(token) is None


def test_unsigned_alg_none_token_is_refused():
    header = jwt.utils.base64url_encode(b'{"alg":"none","typ":"JWT"}').decode()
    body = jwt.utils.base64url_encode(b'{"sub":"2"}').decode()
    assert make_tokens().verify(f"{header}.{body}.") is None


def test_tampered_payload_is_refused():
    tokens = make_tokens()
    head, _, sig = tokens.create({"sub": "1"}).split(".")
    forged = jwt.utils.base64url_encode(b'{"sub":"2","exp":9999999999}').decode()
    assert tokens.verify(f"{head}.{forged}.{sig}") is None


def test_token_without_exp_is_accepted():
    # Not issued by create(), but a correctly signed token without exp never expires.
    assert make_tokens().verify(jwt.encode({"sub": "1"}, SECRET, algorithm="HS256")) == {"sub": "1"}


@pytest.mark.parametrize("data", [{}, {"sub": None}, {"sub": "abc"}, {"sub": "1.5"}])
def test_user_id_none_without_an_integer_sub(data):
    tokens = make_tokens()
    assert tokens.user_id(tokens.create(data)) is None


def test_user_id_of_refused_token_is_none():
    assert make_tokens().user_id("nope") is None


def test_failures_are_logged_without_the_token(caplog):
    tokens = make_tokens(log_failures=True)
    secret_looking = jwt.encode({"sub": "1"}, "wrong" * 8, algorithm="HS256")
    with caplog.at_level("WARNING"):
        assert tokens.verify(secret_looking) is None
    assert "JWT verification failed" in caplog.text
    assert secret_looking not in caplog.text


def test_failures_are_quiet_by_default(caplog):
    with caplog.at_level("WARNING"):
        make_tokens().verify("nope")
    assert caplog.text == ""


# --- UserAuth and the account routes -----------------------------------------------------------


@pytest.fixture
def app(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/a.db")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all([User(id=1, username="rex"), User(id=2, username="boss", is_admin=True)])
        session.commit()

    def get_session():
        with Session(engine) as session:
            yield session

    tokens = make_tokens(60)
    auth = UserAuth(tokens, User, get_session)
    api = FastAPI()

    @api.get("/me")
    def me(user=Depends(auth.current_user)):
        return {"id": user.id}

    @api.get("/maybe")
    def maybe(user=Depends(auth.optional_user)):
        return {"id": user.id if user else None}

    @api.get("/admin")
    def admin(user=Depends(auth.admin_user)):
        return {"id": user.id}

    deleted = []
    api.include_router(
        account_router(
            current_user=auth.current_user,
            get_session=get_session,
            delete_data=lambda s, u: deleted.append(("data", u.id)),
            delete_account=lambda s, u: deleted.append(("account", u.id)),
        )
    )
    api.include_router(username_router(model=User, current_user=auth.current_user, get_session=get_session))
    client = TestClient(api)
    client.tokens, client.deleted = tokens, deleted
    return client


def header(token):
    return {"Authorization": f"Bearer {token}"}


def expired(tokens, user_id=1):
    return tokens.create({"sub": str(user_id)}, expires_delta=timedelta(seconds=-1))


def test_expired_session_is_401_with_bearer_challenge(app):
    r = app.get("/me", headers=header(expired(app.tokens)))
    assert r.status_code == 401
    assert r.json() == {"detail": "Invalid authentication credentials"}
    assert r.headers["WWW-Authenticate"] == "Bearer"


def test_renewed_session_works_again(app):
    assert app.get("/me", headers=header(expired(app.tokens))).status_code == 401
    assert app.get("/me", headers=header(app.tokens.create({"sub": "1"}))).json() == {"id": 1}


def test_expired_session_is_signed_out_for_optional_user(app):
    assert app.get("/maybe", headers=header(expired(app.tokens))).json() == {"id": None}


def test_optional_user_of_a_deleted_user_is_none(app):
    assert app.get("/maybe", headers=header(app.tokens.create({"sub": "99"}))).json() == {"id": None}


def test_optional_user_with_a_non_integer_sub_is_none(app):
    assert app.get("/maybe", headers=header(app.tokens.create({"sub": "rex"}))).json() == {"id": None}


@pytest.mark.parametrize("value", ["Basic abc", "Bearer", "Token abc", "bearer"])
def test_other_authorization_schemes_count_as_missing(app, value):
    r = app.get("/me", headers={"Authorization": value})
    assert r.status_code == 401 and r.json() == {"detail": "Not authenticated"}


def test_sub_that_is_not_an_id_is_invalid_by_default(app):
    r = app.get("/me", headers=header(app.tokens.create({"sub": "rex"})))
    assert r.status_code == 401 and r.json() == {"detail": "Invalid authentication credentials"}


def test_admin_route_without_a_session_is_401_not_403(app):
    assert app.get("/admin").status_code == 401
    assert app.get("/admin", headers=header(expired(app.tokens, 2))).status_code == 401


def test_is_admin_claim_in_the_token_does_not_make_an_admin(app):
    # Admin comes from the user row, never from what the token says.
    r = app.get("/admin", headers=header(app.tokens.create({"sub": "1", "is_admin": True})))
    assert r.status_code == 403


@pytest.mark.parametrize("path", ["/account", "/account/data"])
def test_account_deletion_needs_a_valid_session(app, path):
    assert app.delete(path).status_code == 401
    assert app.delete(path, headers=header(expired(app.tokens))).status_code == 401
    assert app.delete(path, headers=header("forged")).status_code == 401
    assert app.deleted == []


def test_account_deletion_acts_on_the_token_user_only(app):
    assert app.delete("/account", headers=header(app.tokens.create({"sub": "2"}))).status_code == 204
    assert app.deleted == [("account", 2)]
    assert app.delete("/account", headers=header(app.tokens.create({"sub": "2"}))).content == b""


def test_deleted_account_session_is_refused(app):
    r = app.delete("/account/data", headers=header(app.tokens.create({"sub": "99"})))
    assert r.status_code == 401 and r.json() == {"detail": "User not found"}
    assert app.deleted == []


def test_check_username_needs_a_session(app):
    assert app.get("/auth/check-username?username=newname").status_code == 401


def test_check_username_length_bounds(app):
    me = header(app.tokens.create({"sub": "1"}))
    assert app.get("/auth/check-username?username=abc", headers=me).status_code == 200
    assert app.get("/auth/check-username?username=" + "a" * 50, headers=me).status_code == 200
    assert app.get("/auth/check-username?username=" + "a" * 51, headers=me).status_code == 422
    assert app.get("/auth/check-username", headers=me).status_code == 422


def test_check_username_is_exact_match(app):
    me = header(app.tokens.create({"sub": "1"}))
    # "Boss" is a different name from "boss" for username_taken (exact match).
    assert app.get("/auth/check-username?username=Boss", headers=me).json() == {"available": True}


def test_gateway_none_falls_back_to_the_token(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/g.db")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(User(id=1, username="rex"))
        session.commit()

    def get_session():
        with Session(engine) as session:
            yield session

    tokens = make_tokens()
    seen = []

    def gateway(request: Request, session):
        seen.append(request.url.path)
        return None

    auth = UserAuth(tokens, User, get_session, gateway=gateway)
    api = FastAPI()

    @api.get("/me")
    def me(user=Depends(auth.current_user)):
        return {"id": user.id}

    client = TestClient(api)
    assert client.get("/me", headers=header(tokens.create({"sub": "1"}))).json() == {"id": 1}
    assert client.get("/me").status_code == 401
    assert seen == ["/me", "/me"]
