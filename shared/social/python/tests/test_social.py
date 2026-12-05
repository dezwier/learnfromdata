from datetime import datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import DateTime, ForeignKey, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool

from lfd_social import REQUEST_ACCEPTED, REQUEST_RECEIVED, Relationships, SocialError
from lfd_social.fastapi import router


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "user"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String)


class UserUser(Base):
    __tablename__ = "user_user"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id1: Mapped[int] = mapped_column(ForeignKey("user.id"))
    user_id2: Mapped[int] = mapped_column(ForeignKey("user.id"))
    relationship_type: Mapped[str] = mapped_column(String(32))
    action_user_id: Mapped[int] = mapped_column(ForeignKey("user.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime)
    updated_at: Mapped[datetime] = mapped_column(DateTime)


@pytest.fixture
def env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.add_all([User(id=i, username=n) for i, n in [(1, "cat"), (2, "ann"), (3, "bob")]])
        s.commit()
    events = []
    rel = Relationships(UserUser, User, notify=lambda s, user, actor, ev: events.append((user.id, actor, ev)))
    return engine, rel, events


def kind(state):
    return state.relationship_type


def test_request_accept_remove(env):
    engine, rel, events = env
    with Session(engine) as s:
        assert kind(rel.state(s, 1, 1)) == "self"
        st = rel.send_request(s, 1, 2)
        assert (kind(st), st.action_user_id) == ("friend_pending", 1)
        assert kind(rel.state(s, 2, 1)) == "friend_pending"
        with pytest.raises(SocialError):
            rel.accept(s, 1, 2)  # your own request
        assert kind(rel.accept(s, 2, 1)) == "friend"
        assert events == [(2, 1, REQUEST_RECEIVED), (1, 2, REQUEST_ACCEPTED)]
        assert kind(rel.send_request(s, 1, 2)) == "friend"  # no downgrade
        assert rel.friend_ids(s, 1) == [2]
        assert kind(rel.remove_friend(s, 2, 1)) == "none"
        assert s.query(UserUser).count() == 0


def test_reject_cancel_and_crossed_requests(env):
    engine, rel, _ = env
    with Session(engine) as s:
        rel.send_request(s, 1, 2)
        with pytest.raises(SocialError):
            rel.cancel(s, 2, 1)
        assert kind(rel.reject(s, 2, 1)) == "none"
        rel.send_request(s, 1, 2)
        assert kind(rel.cancel(s, 1, 2)) == "none"
        rel.send_request(s, 1, 2)
        assert kind(rel.send_request(s, 2, 1)) == "friend"  # both asked
        for action in (rel.send_request, rel.block):
            with pytest.raises(SocialError) as err:
                action(s, 1, 1)
            assert err.value.status == 400
        with pytest.raises(SocialError) as err:
            rel.send_request(s, 1, 99)
        assert err.value.status == 404


def test_block_ownership(env):
    engine, rel, _ = env
    with Session(engine) as s:
        rel.send_request(s, 1, 2)
        rel.accept(s, 2, 1)
        st = rel.block(s, 1, 2)
        assert (kind(st), st.action_user_id) == ("blocked", 1)
        assert rel.friend_ids(s, 1) == [] and rel.blocked_ids(s, 2) == [1]
        with pytest.raises(SocialError) as err:
            rel.block(s, 2, 1)
        assert err.value.status == 409
        with pytest.raises(SocialError):
            rel.unblock(s, 2, 1)
        with pytest.raises(SocialError):
            rel.send_request(s, 2, 1)
        assert kind(rel.block(s, 1, 2)) == "blocked"
        assert kind(rel.unblock(s, 1, 2)) == "none"


def test_friends_page_and_delete_for_user(env):
    engine, rel, _ = env
    with Session(engine) as s:
        for other in (2, 3):
            rel.send_request(s, 1, other)
            rel.accept(s, other, 1)
        users, total = rel.friends(s, 1, offset=0, limit=1)
        assert total == 2 and [u.username for u in users] == ["ann"]
        assert [u.username for u in rel.friends(s, 1, offset=1, limit=5)[0]] == ["bob"]
        rel.delete_for_user(s, 1)
        s.commit()
        assert rel.friend_ids(s, 2) == []


def test_router(env):
    engine, rel, _ = env
    me = {"id": 1}

    class U:
        def __init__(self, uid):
            self.id = uid

    def get_session():
        with Session(engine) as s:
            yield s

    app = FastAPI()
    app.include_router(
        router(rel, current_user=lambda: U(me["id"]), get_session=get_session,
               user_out=lambda s, users: [{"id": u.id, "username": u.username} for u in users]),
        prefix="/api/v1",
    )
    c = TestClient(app)
    base = "/api/v1/user-relationships"
    assert c.get(f"{base}/1").json()["relationship_type"] == "self"
    assert c.get(f"{base}/99").status_code == 404
    assert c.post(f"{base}/friend-request", json={"target_user_id": 2}).json()["relationship_type"] == "friend_pending"
    me["id"] = 2
    assert c.post(f"{base}/friend-request/1/cancel").status_code == 404
    assert c.post(f"{base}/friend-request/1/accept").json()["relationship_type"] == "friend"
    assert c.get(f"{base}/friends/me").json() == [1]
    page = c.get(f"{base}/friends/me/list", params={"offset": 0, "limit": 5}).json()
    assert page == {"entries": [{"user": {"id": 1, "username": "cat"}, "count": 0, "rank": 1}],
                    "total": 1, "page": 1, "page_size": 5, "total_pages": 1}
    assert c.post(f"{base}/block", json={"target_user_id": 1}).json()["action_user_id"] == 2
    me["id"] = 1
    assert c.post(f"{base}/block", json={"target_user_id": 2}).status_code == 409
    assert c.post(f"{base}/unblock", json={"target_user_id": 2}).status_code == 404
    me["id"] = 2
    assert c.post(f"{base}/unblock", json={"target_user_id": 1}).json()["relationship_type"] == "none"
    assert c.post(f"{base}/friend/1/remove").status_code == 404
