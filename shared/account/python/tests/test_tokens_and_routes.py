import io
from datetime import timedelta
from types import SimpleNamespace

import jwt
import pytest
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from lfd_account import AppTokens, UserAuth, account_router, profile_jpeg, unique_username, username_router
from sqlalchemy import Boolean, Column, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base

Base = declarative_base()


class User(Base):
    __tablename__ = "user"
    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True)
    is_admin = Column(Boolean, default=False)


settings = SimpleNamespace(secret_key="test-secret", algorithm="HS256", access_token_expire_minutes=60)
tokens = AppTokens(settings)


@pytest.fixture
def engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/a.db")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all([User(id=1, username="rex"), User(id=2, username="boss", is_admin=True)])
        session.commit()
    return engine


def build(engine, **options):
    def get_session():
        with Session(engine) as session:
            yield session

    auth = UserAuth(tokens, User, get_session, **options)
    app = FastAPI()

    @app.get("/me")
    def me(user=Depends(auth.current_user)):
        return {"id": user.id}

    @app.get("/maybe")
    def maybe(user=Depends(auth.optional_user)):
        return {"id": user.id if user else None}

    @app.get("/admin")
    def admin(user=Depends(auth.admin_user)):
        return {"id": user.id}

    deleted = []
    app.include_router(
        account_router(
            current_user=auth.current_user,
            get_session=get_session,
            delete_data=lambda s, u: deleted.append(("data", u.id)),
            delete_account=lambda s, u: deleted.append(("account", u.id)),
        )
    )
    app.include_router(username_router(model=User, current_user=auth.current_user, get_session=get_session))
    return TestClient(app), deleted, app


def bearer(user_id, **claims):
    return {"Authorization": f"Bearer {tokens.create({'sub': str(user_id), **claims})}"}


def test_tokens_roundtrip_and_refusals():
    token = tokens.create({"sub": "42"})
    assert tokens.verify(token)["sub"] == "42"
    assert tokens.user_id(token) == 42
    expired = tokens.create({"sub": "1"}, expires_delta=timedelta(seconds=-5))
    assert tokens.verify(expired) is None
    assert tokens.verify(jwt.encode({"sub": "1"}, "other", algorithm="HS256")) is None
    assert tokens.verify("not.a.token") is None
    assert tokens.user_id(tokens.create({"sub": "x"})) is None


def test_current_user_default_answers(engine):
    client, _, _ = build(engine)
    assert client.get("/me", headers=bearer(1)).json() == {"id": 1}
    missing = client.get("/me")
    assert missing.status_code == 401 and missing.json() == {"detail": "Not authenticated"}
    assert missing.headers["WWW-Authenticate"] == "Bearer"
    bad = client.get("/me", headers={"Authorization": "Bearer nope"})
    assert bad.json() == {"detail": "Invalid authentication credentials"}
    gone = client.get("/me", headers=bearer(99))
    assert gone.status_code == 401 and gone.json() == {"detail": "User not found"}
    assert client.get("/maybe").json() == {"id": None}
    assert client.get("/maybe", headers=bearer(1)).json() == {"id": 1}
    assert client.get("/maybe", headers={"Authorization": "Bearer nope"}).json() == {"id": None}
    assert client.get("/admin", headers=bearer(1)).json() == {"detail": "Admin only"}
    assert client.get("/admin", headers=bearer(2)).json() == {"id": 2}


def test_current_user_app_answers(engine):
    client, _, _ = build(
        engine,
        missing=(403, "Not authenticated"),
        invalid_detail="Invalid or expired token",
        payload_detail="Invalid token payload",
        www_authenticate=False,
        admin_detail="Admin access required",
    )
    missing = client.get("/me")
    assert missing.status_code == 403 and "WWW-Authenticate" not in missing.headers
    bad = client.get("/me", headers={"Authorization": "Bearer nope"})
    assert bad.status_code == 401 and bad.json() == {"detail": "Invalid or expired token"}
    assert "WWW-Authenticate" not in bad.headers
    no_sub = {"Authorization": f"Bearer {tokens.create({'role': 'x'})}"}
    assert client.get("/me", headers=no_sub).json() == {"detail": "Invalid token payload"}
    assert client.get("/admin", headers=bearer(1)).json() == {"detail": "Admin access required"}


def test_gateway_user(engine):
    def gateway(request: Request, session):
        key = request.headers.get("X-Gateway")
        if key is None:
            return None
        if key != "ok":
            raise HTTPException(status_code=401, detail="Invalid gateway key")
        return session.get(User, 2)

    client, _, _ = build(engine, gateway=gateway)
    assert client.get("/admin", headers={"X-Gateway": "ok"}).json() == {"id": 2}
    assert client.get("/maybe", headers={"X-Gateway": "ok"}).json() == {"id": 2}
    assert client.get("/me", headers={"X-Gateway": "bad"}).status_code == 401


def test_account_and_username_routes(engine):
    client, deleted, app = build(engine)
    assert client.delete("/account/data", headers=bearer(1)).status_code == 204
    assert client.delete("/account", headers=bearer(1)).status_code == 204
    assert deleted == [("data", 1), ("account", 1)]
    assert client.delete("/account").status_code == 401
    paths = app.openapi()["paths"]
    assert paths["/account"]["delete"]["operationId"] == "delete_account_account_delete"
    assert paths["/account/data"]["delete"]["description"].startswith("Delete everything")
    assert client.get("/auth/check-username?username=rex", headers=bearer(1)).json() == {"available": True}
    assert client.get("/auth/check-username?username=boss", headers=bearer(1)).json() == {"available": False}
    assert client.get("/auth/check-username?username=newname", headers=bearer(1)).json() == {"available": True}
    assert client.get("/auth/check-username?username=ab", headers=bearer(1)).status_code == 422


def test_profile_jpeg():
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGBA", (300, 200), (255, 0, 0, 128)).save(buffer, format="PNG")
    square = Image.open(io.BytesIO(profile_jpeg(buffer.getvalue(), square=150, quality=95, exif_transpose=True)))
    assert square.format == "JPEG" and square.size == (150, 150)
    fitted = Image.open(io.BytesIO(profile_jpeg(buffer.getvalue(), max_edge=100)))
    assert fitted.size == (100, 67)
    with pytest.raises(ValueError, match="Invalid image file"):
        profile_jpeg(b"not an image")


def test_unique_username(engine):
    with Session(engine) as session:
        assert unique_username(session, User, "new.one@x.org") == "new_one"
        assert unique_username(session, User, "rex@x.org") == "rex1"
        assert unique_username(session, User, None) == "user"
        session.add(User(id=3, username="rex1"))
        session.commit()
        assert unique_username(session, User, "rex@x.org") == "rex2"
        assert unique_username(session, User, "rex@x.org", numbered=1).startswith("rex_")
