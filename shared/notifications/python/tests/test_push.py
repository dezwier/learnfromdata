from datetime import datetime

import pytest
from sqlalchemy import DateTime, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool

from lfd_notifications import DeviceTokens, send, send_badge


class Base(DeclarativeBase):
    pass


class Token(Base):
    __tablename__ = "user_device_token"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer)
    token: Mapped[str] = mapped_column(String, unique=True)
    platform: Mapped[str] = mapped_column(String, default="android")
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


@pytest.fixture
def session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


class FakeMessaging:
    """Just enough of firebase_admin.messaging."""

    class UnregisteredError(Exception):
        pass

    def __init__(self, gone=()):
        self.gone = set(gone)
        self.sent = []

    def __getattr__(self, name):  # APNSConfig, Aps, Message, Notification, ...
        return lambda *a, **kw: {"kind": name, **kw}

    def send(self, message):
        if message["token"] in self.gone:
            raise self.UnregisteredError("gone")
        if message["token"] == "flaky":
            raise RuntimeError("timeout")
        self.sent.append(message)
        return "id"


def test_send_returns_gone_tokens_and_stringifies_data():
    m = FakeMessaging(gone={"b"})
    gone = send(["a", "b", "flaky"], "T", "B", {"site_id": 5}, badge=2, messaging=m)
    assert gone == ["b"]
    assert [x["token"] for x in m.sent] == ["a"]
    assert m.sent[0]["data"] == {"site_id": "5"}
    assert m.sent[0]["apns"]["payload"]["aps"]["badge"] == 2


def test_send_badge_is_silent():
    m = FakeMessaging()
    assert send_badge(["a"], 3, messaging=m) == []
    assert "notification" not in m.sent[0]
    assert m.sent[0]["data"] == {"type": "badge_sync", "badge": "3"}


def test_register_refreshes_and_moves_token(session):
    tokens = DeviceTokens(Token)
    tokens.register(session, 1, "t1", "ios")
    tokens.register(session, 1, "t1", "ios")
    tokens.register(session, 2, "t1", "android")
    assert tokens.for_user(session, 1) == []
    assert tokens.for_user(session, 2) == ["t1"]
    row = session.query(Token).one()
    assert row.platform == "android" and row.last_used_at.tzinfo is None


def test_notify_drops_gone_tokens(session):
    calls = []

    def fake_send(tokens, title, body, data, badge):
        calls.append((tokens, title, body, data, badge))
        return ["old"]

    tokens = DeviceTokens(Token, send=fake_send)
    assert tokens.notify(session, 1, title="T", body="B") is False
    tokens.register(session, 1, "old", "ios")
    tokens.register(session, 1, "new", "ios")
    assert tokens.notify(session, 1, title="T", body="B", data={"type": "x"}, badge=1) is True
    assert calls == [(["old", "new"], "T", "B", {"type": "x"}, 1)]
    assert tokens.for_user(session, 1) == ["new"]


def test_delete_for_user(session):
    tokens = DeviceTokens(Token)
    tokens.register(session, 1, "a", "ios")
    tokens.register(session, 2, "b", "ios")
    tokens.delete_for_user(session, 1)
    session.commit()
    assert tokens.for_user(session, 1) == [] and tokens.for_user(session, 2) == ["b"]


def test_router(session):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    class User:
        id = 7

    tokens = DeviceTokens(Token)
    app = FastAPI()
    app.include_router(tokens.router(current_user=lambda: User(), get_session=lambda: session), prefix="/api/v1/auth")
    c = TestClient(app)
    assert c.post("/api/v1/auth/device-token", json={"token": "x", "platform": "ios"}).status_code == 204
    assert tokens.for_user(session, 7) == ["x"]
    assert c.post("/api/v1/auth/device-token", json={"token": "x", "platform": "pc"}).status_code == 422
