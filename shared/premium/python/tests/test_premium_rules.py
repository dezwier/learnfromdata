"""Who has premium (SPEC.md, Model and Backend): the expiry boundary, statuses, revokes against
restores and new purchases, grants, repeated receipts, and the route's answers."""

from datetime import datetime, timedelta, timezone

import pytest
from lfd_premium import ETERNAL_EXPIRY, StoreConfig, Subscriptions, VerificationError
from lfd_premium import subscriptions as module
from sqlalchemy import DateTime, Integer, String, UniqueConstraint, create_engine, func, select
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


def now():
    return datetime.now(timezone.utc)


def later(days=30):
    return now() + timedelta(days=days)


@pytest.fixture
def session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def count(session):
    return session.execute(select(func.count()).select_from(Sub)).scalar()


# --- expiry and status ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "offset, active",
    [
        (timedelta(minutes=1), True),
        (timedelta(seconds=5), True),
        (timedelta(seconds=-1), False),
        (timedelta(days=-1), False),
    ],
)
def test_expiry_boundary(session, offset, active):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=now() + offset)
    session.commit()
    assert subs.is_active(session, 1) is active
    assert subs.active_user_ids(session, [1]) == ({1} if active else set())


@pytest.mark.parametrize(
    "status, active",
    [("active", True), ("in_grace_period", True), ("canceled", False), ("expired", False), ("paused", False)],
)
def test_only_active_statuses_give_premium(session, status, active):
    subs.upsert(session, 1, "google_play", "pt", status=status, expires_at_utc=later())
    session.commit()
    assert subs.is_active(session, 1) is active


def test_active_statuses():
    assert set(module.ACTIVE_STATUSES) == {"active", "in_grace_period"}


def test_one_active_store_is_enough(session):
    subs.upsert(session, 1, "app_store", "tx", status="expired", expires_at_utc=now() - timedelta(days=3))
    subs.upsert(session, 1, "google_play", "pt", expires_at_utc=later())
    session.commit()
    assert subs.is_active(session, 1)
    assert subs.active_user_ids(session, [1]) == {1}  # once, though two rows
    assert list(session.execute(subs.active_subquery()).scalars()) == [1]


def test_upsert_without_expiry_is_31_days(session):
    row = subs.upsert(session, 1, "app_store", "tx")
    expires = row.expires_at_utc
    assert timedelta(days=31) - timedelta(seconds=5) <= expires - now() <= timedelta(days=31)


def test_premium_of_other_users_is_not_shared(session):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())
    session.commit()
    assert not subs.is_active(session, 2)
    assert subs.active_user_ids(session, [2, 3]) == set()


def test_active_user_ids_edge_inputs(session):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())
    session.commit()
    assert subs.active_user_ids(session, []) == set()
    assert subs.active_user_ids(session, iter([1, 1, 1])) == {1}  # any iterable, duplicates fine


def test_active_subquery_filters_a_users_query(session):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())
    subs.upsert(session, 2, "app_store", "tx2", expires_at_utc=later())
    subs.revoke(session, 2)
    session.commit()
    ids = session.execute(select(Sub.user_id).where(Sub.user_id.in_(subs.active_subquery()))).scalars().all()
    assert set(ids) == {1}


# --- repeated receipts ----------------------------------------------------------------------------


def test_repeated_registration_updates_one_row_and_keeps_the_start(session):
    first = subs.upsert(session, 1, "app_store", "tx", "premium_monthly", later(10))
    started = first.started_at_utc
    second = subs.upsert(session, 1, "app_store", "tx", "premium_monthly", later(40))
    session.commit()
    assert count(session) == 1 and second.id == first.id
    assert second.started_at_utc.replace(tzinfo=None) == started.replace(tzinfo=None)  # SQLite drops the zone
    assert second.expires_at_utc.replace(tzinfo=timezone.utc) > later(39)


def test_renewal_with_a_new_store_id_replaces_the_old(session):
    subs.upsert(session, 1, "google_play", "pt-old", expires_at_utc=later(1))
    row = subs.upsert(session, 1, "google_play", "pt-new", expires_at_utc=later(31))
    assert count(session) == 1 and row.store_subscription_id == "pt-new"


def test_an_older_receipt_can_shorten_the_expiry(session):
    # The store's answer is the truth: what was verified last is what is saved.
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later(30))
    row = subs.upsert(session, 1, "app_store", "tx", status="expired", expires_at_utc=now() - timedelta(days=1))
    session.commit()
    assert row.status == "expired" and not subs.is_active(session, 1)


def test_refund_after_purchase_ends_premium(session):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())
    subs.upsert(session, 1, "app_store", "tx", status="canceled", expires_at_utc=later())
    session.commit()
    assert not subs.is_active(session, 1)


def test_rows_per_store_are_separate(session):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())
    subs.upsert(session, 1, "google_play", "pt", expires_at_utc=later())
    session.commit()
    assert count(session) == 2


# --- one subscription, one account -------------------------------------------------------------


def test_restoring_on_another_account_moves_premium_there(session):
    """Last restore wins: a store subscription gives premium to one account at a time."""
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())
    subs.upsert(session, 2, "app_store", "tx", expires_at_utc=later())
    session.commit()
    assert subs.active_user_ids(session, [1, 2]) == {2}

    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())  # and back again
    session.commit()
    assert subs.active_user_ids(session, [1, 2]) == {1}


def test_moving_a_subscription_leaves_other_subscriptions_alone(session):
    subs.upsert(session, 1, "google_play", "pt-1", expires_at_utc=later())
    subs.upsert(session, 3, "google_play", "pt-3", expires_at_utc=later())
    subs.upsert(session, 1, "app_store", "pt-1", expires_at_utc=later())  # same id, other store
    subs.upsert(session, 2, "google_play", "pt-1", expires_at_utc=later())
    session.commit()
    assert subs.active_user_ids(session, [1, 2, 3]) == {1, 2, 3}
    rows = session.execute(select(Sub).where(Sub.user_id == 1)).scalars().all()
    assert {r.store: r.status for r in rows} == {"google_play": "canceled", "app_store": "active"}


def test_grants_are_never_moved(session):
    subs.grant(session, 1)
    subs.grant(session, 2)
    session.commit()
    assert subs.active_user_ids(session, [1, 2]) == {1, 2}


# --- revoke and grant -----------------------------------------------------------------------------


def test_revoke_covers_every_store(session):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())
    subs.upsert(session, 1, "google_play", "pt", expires_at_utc=later())
    subs.grant(session, 1)
    subs.revoke(session, 1)
    session.commit()
    assert not subs.is_active(session, 1)
    rows = session.execute(select(Sub).where(Sub.user_id == 1)).scalars().all()
    assert len(rows) == 3 and all(r.revoked_at_utc is not None for r in rows)


def test_revoke_is_idempotent_and_keeps_the_first_moment(session):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())
    subs.revoke(session, 1)
    session.commit()
    first = session.execute(select(Sub)).scalars().one().revoked_at_utc
    subs.revoke(session, 1)
    session.commit()
    assert session.execute(select(Sub)).scalars().one().revoked_at_utc == first


def test_revoke_without_rows_does_nothing(session):
    subs.revoke(session, 9)
    session.commit()
    assert count(session) == 0


def test_revoke_touches_only_that_user(session):
    subs.upsert(session, 1, "app_store", "tx", expires_at_utc=later())
    subs.upsert(session, 2, "app_store", "tx2", expires_at_utc=later())
    subs.revoke(session, 1)
    session.commit()
    assert subs.active_user_ids(session, [1, 2]) == {2}


def test_revoke_survives_a_renewal_from_the_store(session):
    subs.upsert(session, 1, "google_play", "pt", expires_at_utc=later(1))
    subs.revoke(session, 1)
    subs.upsert(session, 1, "google_play", "pt", expires_at_utc=later(60))  # restore / renewal
    session.commit()
    assert not subs.is_active(session, 1)


def test_grant_without_end_is_eternal_and_legacy(session):
    row = subs.grant(session, 7)
    session.commit()
    assert (row.store, row.store_subscription_id, row.product_id, row.status) == (
        "legacy", "legacy-7", "premium", "active")
    assert row.expires_at_utc.replace(tzinfo=timezone.utc) == ETERNAL_EXPIRY
    assert subs.is_active(session, 7)


def test_grant_with_an_end_in_the_past_gives_no_premium(session):
    subs.grant(session, 7, expires_at=now() - timedelta(seconds=1))
    session.commit()
    assert not subs.is_active(session, 7)


def test_grant_again_extends_the_same_row(session):
    subs.grant(session, 7, expires_at=later(1))
    subs.grant(session, 7, expires_at=later(100))
    session.commit()
    assert count(session) == 1
    assert subs.is_active(session, 7)


def test_grant_after_revoke_restores_premium(session):
    subs.grant(session, 7)
    subs.revoke(session, 7)
    session.commit()
    assert not subs.is_active(session, 7)
    subs.grant(session, 7)
    session.commit()
    assert subs.is_active(session, 7)


# --- register: only a new purchase undoes a revoke ------------------------------------------------


@pytest.fixture
def store_says(monkeypatch):
    answer = {"status": "active", "expires": later()}
    real_verify = module.verify

    def fake_verify(store, token, product_id, config):
        if store not in module.STORES:
            return real_verify(store, token, product_id, config)
        if token == "refused":
            raise VerificationError("The store refused the purchase")
        return module.Verified("orig-" + token, product_id or "premium", answer["expires"], answer["status"])

    monkeypatch.setattr(module, "verify", fake_verify)
    return answer


def register(session, *, is_restore, token="t", user_id=1, store="app_store"):
    return subs.register(session, user_id, store=store, purchase_token=token, product_id=None,
                         is_restore=is_restore, config=CONFIG)


@pytest.mark.parametrize("is_restore, active", [(True, False), (None, False), (False, True)])
def test_who_may_undo_a_revoke(session, store_says, is_restore, active):
    register(session, is_restore=False)
    subs.revoke(session, 1)
    session.commit()
    register(session, is_restore=is_restore)
    session.commit()
    assert subs.is_active(session, 1) is active


def test_new_purchase_that_the_store_says_is_expired_gives_no_premium(session, store_says):
    store_says.update(status="expired", expires=now() - timedelta(days=1))
    register(session, is_restore=False)
    session.commit()
    assert not subs.is_active(session, 1)


def test_refused_registration_changes_nothing(session, store_says):
    register(session, is_restore=False)
    session.commit()
    before = session.execute(select(Sub)).scalars().one().expires_at_utc
    with pytest.raises(VerificationError):
        register(session, is_restore=False, token="refused")
    session.commit()
    row = session.execute(select(Sub)).scalars().one()
    assert row.store_subscription_id == "orig-t" and row.expires_at_utc == before


def test_restore_twice_is_one_row(session, store_says):
    register(session, is_restore=True)
    register(session, is_restore=True)
    session.commit()
    assert count(session) == 1 and subs.is_active(session, 1)


# --- verify() ---------------------------------------------------------------------------------


class _Info:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_verify_app_store_prefers_the_original_transaction_id(monkeypatch):
    from lfd_premium import apple

    monkeypatch.setattr(apple, "verify_app_store_subscription", lambda token, pid, config: _Info(
        original_transaction_id="orig-1", product_id="premium_monthly", expires_at_utc=later(), status="active"))
    v = module.verify("app_store", "receipt", None, CONFIG)
    assert v.store_subscription_id == "orig-1" and v.product_id == "premium_monthly"


@pytest.mark.parametrize("original", [None, "", "   "])
def test_verify_app_store_falls_back_to_the_token(monkeypatch, original):
    from lfd_premium import apple

    monkeypatch.setattr(apple, "verify_app_store_subscription", lambda token, pid, config: _Info(
        original_transaction_id=original, product_id=None, expires_at_utc=later(), status="active"))
    v = module.verify("app_store", "receipt", "  ", CONFIG)
    assert v.store_subscription_id == "receipt" and v.product_id == "premium"


def test_verify_wraps_store_errors(monkeypatch):
    from lfd_premium import apple, google_play

    def refuse_apple(*a, **k):
        raise apple.AppStoreVerificationError("Apple says no")

    def refuse_google(*a, **k):
        raise google_play.GooglePlayVerificationError("Google says no")

    monkeypatch.setattr(apple, "verify_app_store_subscription", refuse_apple)
    monkeypatch.setattr(google_play, "verify_google_play_subscription", refuse_google)
    with pytest.raises(VerificationError, match="Apple says no"):
        module.verify("app_store", "t", None, CONFIG)
    with pytest.raises(VerificationError, match="Google says no"):
        module.verify("google_play", "t", None, CONFIG)


@pytest.mark.parametrize("store", ["legacy", "", "App_Store", "GOOGLE_PLAY"])
def test_verify_refuses_other_stores(store):
    with pytest.raises(VerificationError, match="Unsupported store"):
        module.verify(store, "t", None, CONFIG)


def test_store_config_from_env(monkeypatch):
    monkeypatch.setenv("APPLE_BUNDLE_ID", " ai.example ")
    monkeypatch.delenv("APPLE_SHARED_SECRET", raising=False)
    monkeypatch.setenv("GOOGLE_PLAY_PACKAGE_NAME", "ai.example.app")
    monkeypatch.setenv("GOOGLE_PLAY_CREDENTIALS_JSON", "")
    config = StoreConfig.from_env(["a", "b", "a"])
    assert config.product_ids == frozenset({"a", "b"})
    assert config.apple_bundle_id == "ai.example" and config.apple_shared_secret == ""
    assert config.google_play_package_name == "ai.example.app"


# --- the route ----------------------------------------------------------------------------------


@pytest.fixture
def client(session, store_says):
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.testclient import TestClient

    class User:
        def __init__(self, id):
            self.id = id

    def current_user(authorization: str | None = Header(None)):
        if authorization not in ("user-1", "user-2"):
            raise HTTPException(status_code=401, detail="Not authenticated")
        return User(int(authorization[-1]))

    class Wrapped:
        def __getattr__(self, name):
            return getattr(session, name)

        def refresh(self, obj):
            pass

    app = FastAPI()
    app.include_router(subs.router(config=CONFIG, current_user=current_user, get_session=lambda: Wrapped(),
                                   respond=lambda s, u: {"user": u.id, "premium": subs.is_active(s, u.id)}))
    return TestClient(app)


def post(client, user="user-1", **body):
    body.setdefault("store", "app_store")
    body.setdefault("purchase_token", "t")
    return client.post("/auth/subscription", json=body, headers={"Authorization": user} if user else {})


def test_route_needs_a_signed_in_user(client, session):
    assert post(client, user=None).status_code == 401
    assert count(session) == 0


def test_route_registers_for_the_caller_only(client, session):
    assert post(client, user="user-2").json() == {"user": 2, "premium": True}
    assert not subs.is_active(session, 1)


def test_route_refusal_is_400_with_the_reason(client, session):
    r = post(client, purchase_token="refused")
    assert r.status_code == 400 and r.json() == {"detail": "The store refused the purchase"}
    assert count(session) == 0


def test_route_unknown_store_is_400(client):
    r = post(client, store="steam")
    assert r.status_code == 400 and "Unsupported store" in r.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [{"purchase_token": "t"}, {"store": "app_store"}, {"store": "app_store", "purchase_token": ""}],
)
def test_route_validation(client, body):
    assert client.post("/auth/subscription", json=body, headers={"Authorization": "user-1"}).status_code == 422


def test_route_restore_flag_omitted_cannot_undo_a_revoke(client, session):
    post(client, is_restore=False)
    subs.revoke(session, 1)
    session.commit()
    assert post(client).json()["premium"] is False
    assert post(client, is_restore=True).json()["premium"] is False
    assert post(client, is_restore=False).json()["premium"] is True


def test_route_repeated_posts_are_one_row(client, session):
    for _ in range(3):
        assert post(client, is_restore=True).status_code == 200
    assert count(session) == 1
