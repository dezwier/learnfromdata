import pytest
from lfd_account import Claims, InvalidToken, firebase, firebase_router
from sqlalchemy import Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "user"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str | None] = mapped_column(String, nullable=True)
    firebase_uid: Mapped[str | None] = mapped_column(String, nullable=True)
    lang: Mapped[str | None] = mapped_column(String, nullable=True)


TOKENS = {
    "new": Claims(uid="u1", email="a@x.com", email_verified=True),
    "taken": Claims(uid="u2", email="old@x.com", email_verified=True),
}


@pytest.fixture
def client(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pydantic import BaseModel

    def verify(token):
        if token not in TOKENS:
            raise InvalidToken("bad")
        return TOKENS[token]

    monkeypatch.setattr(firebase, "verify_id_token", verify)
    monkeypatch.setattr(firebase, "user_exists", lambda uid: True)
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = Session(engine)
    session.add(User(email="old@x.com", firebase_uid="someone-else"))
    session.commit()

    class Login(BaseModel):
        id_token: str
        lang: str | None = None

    created = []
    app = FastAPI()
    app.include_router(
        firebase_router(
            model=User,
            get_session=lambda: session,
            body_model=Login,
            create=lambda s, c, body: User(email=c.email, firebase_uid=c.uid, lang=body.lang),
            respond=lambda s, u: {"id": u.id, "email": u.email, "lang": u.lang},
            after_create=lambda s, u: created.append(u.id),
        ),
        prefix="/api/v1",
    )
    c = TestClient(app)
    c.session, c.created = session, created
    return c


def test_creates_then_finds(client):
    r = client.post("/api/v1/auth/firebase", json={"id_token": "new", "lang": "nl"})
    assert r.status_code == 200 and r.json()["lang"] == "nl"
    again = client.post("/api/v1/auth/firebase", json={"id_token": "new"})
    assert again.json()["id"] == r.json()["id"]
    assert client.created == [r.json()["id"]]
    assert client.session.execute(select(User).where(User.firebase_uid == "u1")).scalars().one()


def test_errors(client):
    assert client.post("/api/v1/auth/firebase", json={"id_token": "nope"}).status_code == 401
    r = client.post("/api/v1/auth/firebase", json={"id_token": "taken"})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "email_in_use"
