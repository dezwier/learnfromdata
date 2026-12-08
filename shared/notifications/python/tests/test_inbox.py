from datetime import datetime, timedelta
from typing import Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from lfd_notifications import Inbox
from lfd_notifications.inbox import router
from sqlalchemy import Boolean, DateTime, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "user"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String)


class Note(Base):
    __tablename__ = "user_notification"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer)
    type: Mapped[str] = mapped_column(String)
    actor_user_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    topic_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    read: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime)


class Badges:
    def __init__(self):
        self.sent = []

    def sync_badge(self, session, user_id, unread):
        self.sent.append((user_id, unread))


@pytest.fixture
def env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.add_all([User(id=1, username="ann"), User(id=2, username="bob")])
        s.commit()
    badges = Badges()
    inbox = Inbox(Note, User, tokens=badges,
                  describe=lambda s, rows: [{"topic_name": f"t{r.topic_id}" if r.topic_id else ""} for r in rows])
    return engine, inbox, badges


def test_add_list_read_and_delete(env):
    engine, inbox, badges = env
    with Session(engine) as s:
        first = inbox.add(s, 1, "friend_request_received", actor_user_id=2)
        s.commit()
        first.created_at -= timedelta(minutes=1)
        inbox.add(s, 1, "topic_shared", topic_id=7)
        inbox.add(s, 2, "friend_request_accepted", actor_user_id=1)
        s.commit()
        rows = inbox.rows(s, 1)
        out = inbox.payload(s, rows)
        assert [o["type"] for o in out] == ["topic_shared", "friend_request_received"]
        assert out[0]["topic_name"] == "t7" and out[1]["actor_username"] == "bob"
        assert inbox.unread(s, 1) == 2
        assert inbox.mark_read(s, 2, first.id) is False
        assert inbox.mark_read(s, 1, 999) is None
        assert inbox.mark_read(s, 1, first.id) is True
        assert badges.sent == [(1, 1)]
        assert inbox.mark_all_read(s, 1) == 1 and inbox.unread(s, 1) == 0
        assert inbox.mark_all_read(s, 1) == 0 and badges.sent == [(1, 1), (1, 0)]
        inbox.delete_for_user(s, 2)  # their own, and the one bob caused
        s.commit()
        assert inbox.rows(s, 2) == [] and len(inbox.rows(s, 1)) == 1


def test_router_with_view(env):
    engine, inbox, _ = env
    me = {"id": 1}

    class U:
        def __init__(self, uid):
            self.id = uid

    def get_session():
        with Session(engine) as s:
            yield s

    def view(session, user, rows):
        return [r for r in rows if r.type != "hidden"], {"cards_due_count": 3}

    with Session(engine) as s:
        a = inbox.add(s, 1, "topic_shared", topic_id=1)
        inbox.add(s, 1, "hidden")
        s.commit()
        aid = a.id
    app = FastAPI()
    app.include_router(router(inbox, current_user=lambda: U(me["id"]), get_session=get_session, view=view),
                       prefix="/api/v1")
    c = TestClient(app)
    body = c.get("/api/v1/notifications").json()
    assert body["cards_due_count"] == 3 and [n["type"] for n in body["notifications"]] == ["topic_shared"]
    me["id"] = 2
    assert c.patch(f"/api/v1/notifications/{aid}/read").status_code == 403
    me["id"] = 1
    assert c.patch("/api/v1/notifications/999/read").status_code == 404
    assert c.patch(f"/api/v1/notifications/{aid}/read").json() == {"ok": True}
    assert c.post("/api/v1/notifications/read-all").json() == {"ok": True, "marked": 1}


def test_badge_count_is_the_apps_count_or_every_unread(env):
    engine, inbox, _ = env
    with Session(engine) as s:
        inbox.add(s, 1, "topic_shared", topic_id=7)
        inbox.add(s, 1, "cards_due")
        s.commit()
        assert inbox.badge_count(s, 1) == 2
        hiding = Inbox(Note, User, badge=lambda session, user_id: 1)
        assert hiding.badge_count(s, 1) == 1
