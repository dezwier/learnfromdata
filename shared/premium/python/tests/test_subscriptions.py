from datetime import datetime, timedelta, timezone

import pytest
from lfd_premium import StoreConfig, Subscriptions, VerificationError
from lfd_premium import subscriptions as module
from sqlalchemy import DateTime, Integer, String, UniqueConstraint, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    pass


class Sub(Base):
    __tablename__ = "subscription"
    __table_args__ = (UniqueConstraint("user_id", "store"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer)
    store: Mapped[str] = mapped_column(String)
    store_subscription_id: Mapped[str] = mapped_column(String)
    product_id: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    expires_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    started_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


CONFIG = StoreConfig(product_ids=frozenset({"premium_monthly"}))
subs = Subscriptions(Sub)
LATER = datetime.now(timezone.utc) + timedelta(days=30)


@pytest.fixture
def session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def test_active_only_with_future_expiry_and_no_revoke(session):
    assert not subs.is_active(session, 1)
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=LATER)
    subs.upsert(session, 2, "app_store", "tx2", expires_at_utc=datetime.now(timezone.utc) - timedelta(days=1))
    subs.upsert(session, 3, "google_play", "pt", status="canceled", expires_at_utc=LATER)
    session.commit()
    assert subs.is_active(session, 1)
    assert subs.active_user_ids(session, [1, 2, 3, 4]) == {1}
    assert set(session.execute(subs.active_subquery()).scalars()) == {1}


def test_upsert_keeps_one_row_per_store(session):
    a = subs.upsert(session, 1, "app_store", "tx-1", expires_at_utc=LATER)
    b = subs.upsert(session, 1, "app_store", "tx-2", expires_at_utc=LATER)
    assert a.id == b.id and b.store_subscription_id == "tx-2"


def test_revoke_holds_against_restore_but_not_new_purchase_or_grant(session):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=LATER)
    subs.revoke(session, 1)
    session.commit()
    assert not subs.is_active(session, 1)
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=LATER)
    assert not subs.is_active(session, 1)
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=LATER, clear_revoke=True)
    assert subs.is_active(session, 1)
    subs.revoke(session, 1)
    subs.grant(session, 1)
    session.commit()
    assert subs.is_active(session, 1)


def test_register_verifies_then_saves(session, monkeypatch):
    def fake_verify(store, token, product_id, config):
        if token == "bad":
            raise VerificationError("refused")
        return module.Verified("orig-" + token, product_id or "premium", LATER, "active")

    monkeypatch.setattr(module, "verify", fake_verify)
    subs.register(session, 1, store="app_store", purchase_token="t", product_id=None, is_restore=None, config=CONFIG)
    session.commit()
    row = session.execute(select(Sub)).scalars().one()
    assert (row.store_subscription_id, row.product_id) == ("orig-t", "premium")
    with pytest.raises(VerificationError):
        subs.register(session, 1, store="app_store", purchase_token="bad", product_id=None, is_restore=False, config=CONFIG)


def test_unknown_store_is_refused():
    with pytest.raises(VerificationError):
        module.verify("steam", "t", None, CONFIG)


def test_router(session, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setattr(module, "verify", lambda store, token, pid, config: module.Verified(token, "premium", LATER, "active"))

    class User:
        id = 5

    user = User()

    class FakeSession:
        """The real session, plus refresh() for the plain test user."""

        def __getattr__(self, name):
            return getattr(session, name)

        def refresh(self, obj):
            pass

    app = FastAPI()
    app.include_router(
        subs.router(config=CONFIG, current_user=lambda: user, get_session=lambda: FakeSession(),
                    respond=lambda s, u: {"premium": subs.is_active(s, u.id)}),
        prefix="/api/v1",
    )
    c = TestClient(app)
    r = c.post("/api/v1/auth/subscription", json={"store": "google_play", "purchase_token": "pt", "is_restore": False})
    assert r.status_code == 200 and r.json() == {"premium": True}
    assert c.post("/api/v1/auth/subscription", json={"store": "google_play"}).status_code == 422
