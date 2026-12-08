"""Who has premium: one subscription row per user per store, in the app's own table.

The model needs: user_id, store (google_play | app_store | legacy), store_subscription_id,
product_id, status (active | in_grace_period | canceled | expired), expires_at_utc,
started_at_utc, updated_at, revoked_at_utc. Premium is derived at read time: a row
with an active status, a future expiry and no revoke.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

from sqlalchemy import select

from lfd_premium.config import StoreConfig

ACTIVE_STATUSES = ("active", "in_grace_period")
STORES = ("google_play", "app_store")
# Far-future expiry for backend grants without an end.
ETERNAL_EXPIRY = datetime(2099, 12, 31, 23, 59, 59, tzinfo=timezone.utc)


class VerificationError(Exception):
    """The store refused the purchase, or the store is not configured. Answer 400."""


@dataclass
class Verified:
    store_subscription_id: str
    product_id: str
    expires_at_utc: datetime
    status: str


def verify(store: str, purchase_token: str, product_id: str | None, config: StoreConfig) -> Verified:
    """Ask Google Play or the App Store about a purchase token."""
    product_id = (product_id or "").strip() or None
    if store == "google_play":
        from lfd_premium.google_play import GooglePlayVerificationError, verify_google_play_subscription

        try:
            info = verify_google_play_subscription(purchase_token, config=config)
        except GooglePlayVerificationError as error:
            raise VerificationError(str(error)) from error
        return Verified(purchase_token, info.product_id or product_id or "premium", info.expires_at_utc, info.status)
    if store == "app_store":
        from lfd_premium.apple import AppStoreVerificationError, verify_app_store_subscription

        try:
            info = verify_app_store_subscription(purchase_token, product_id, config=config)
        except AppStoreVerificationError as error:
            raise VerificationError(str(error)) from error
        transaction_id = (info.original_transaction_id or "").strip() or purchase_token
        return Verified(transaction_id, info.product_id or product_id or "premium", info.expires_at_utc, info.status)
    raise VerificationError(f"Unsupported store: {store}")


class Subscriptions:
    def __init__(self, model: type):
        self.model = model

    def _active(self, stmt):
        m = self.model
        now = datetime.now(timezone.utc)
        return (
            stmt.where(m.status.in_(ACTIVE_STATUSES))
            .where(m.expires_at_utc > now)
            .where(m.revoked_at_utc.is_(None))
        )

    def is_active(self, session, user_id: Any) -> bool:
        m = self.model
        stmt = self._active(select(m.user_id).where(m.user_id == user_id)).limit(1)
        return session.execute(stmt).first() is not None

    def active_user_ids(self, session, user_ids: Iterable[Any]) -> set:
        """Which of these users have premium, in one query."""
        ids = list(user_ids)
        if not ids:
            return set()
        m = self.model
        stmt = self._active(select(m.user_id).where(m.user_id.in_(ids))).distinct()
        return set(session.execute(stmt).scalars())

    def active_subquery(self):
        """`select(user_id)` of every premium user, for `.where(User.id.in_(...))`."""
        m = self.model
        return self._active(select(m.user_id)).distinct()

    def _row(self, session, user_id, store):
        m = self.model
        return session.execute(select(m).where(m.user_id == user_id, m.store == store)).scalars().first()

    def upsert(
        self,
        session,
        user_id: Any,
        store: str,
        store_subscription_id: str,
        product_id: str = "premium",
        expires_at_utc: Optional[datetime] = None,
        status: str = "active",
        *,
        clear_revoke: bool = False,
    ):
        """Create or update the user's row for a store. Flushes; the caller commits.

        No expiry means 31 days from now. A revoke stays unless `clear_revoke` (a new
        purchase, not a restore). Another user's row with the same store subscription is
        canceled: the account that registered it last has it.
        """
        now = datetime.now(timezone.utc)
        row = self._row(session, user_id, store)
        if row is None:
            row = self.model(user_id=user_id, store=store, started_at_utc=now, revoked_at_utc=None)
        row.store_subscription_id = store_subscription_id
        row.product_id = product_id
        row.status = status
        row.expires_at_utc = expires_at_utc if expires_at_utc is not None else now + timedelta(days=31)
        if clear_revoke:
            row.revoked_at_utc = None
        row.updated_at = now
        session.add(row)
        if store in STORES:
            self._take_from_others(session, user_id, store, store_subscription_id, now)
        session.flush()
        return row

    def _take_from_others(self, session, user_id, store, store_subscription_id, now) -> None:
        """Last restore wins: a store subscription gives premium to one account at a time."""
        m = self.model
        others = select(m).where(
            m.store == store, m.store_subscription_id == store_subscription_id, m.user_id != user_id
        )
        for other in session.execute(others).scalars():
            if other.status != "canceled":
                other.status = "canceled"
                other.updated_at = now
                session.add(other)

    def register(self, session, user_id: Any, *, store: str, purchase_token: str,
                 product_id: str | None, is_restore: bool | None, config: StoreConfig):
        """Verify a purchase with its store and save it. Raises VerificationError.

        Only an explicit new purchase (`is_restore is False`) undoes an admin revoke;
        restores and older clients that omit the flag cannot re-grant premium.
        """
        v = verify(store, purchase_token, product_id, config)
        return self.upsert(
            session, user_id, store, v.store_subscription_id, v.product_id, v.expires_at_utc, v.status,
            clear_revoke=is_restore is False,
        )

    def grant(self, session, user_id: Any, expires_at: Optional[datetime] = None):
        """Premium from the backend, no store (status active, no end by default). Clears a revoke."""
        return self.upsert(
            session, user_id, "legacy", f"legacy-{user_id}", "premium",
            expires_at if expires_at is not None else ETERNAL_EXPIRY, clear_revoke=True,
        )

    def revoke(self, session, user_id: Any) -> None:
        """Take premium away whatever the stores say. The caller commits."""
        now = datetime.now(timezone.utc)
        m = self.model
        for row in session.execute(select(m).where(m.user_id == user_id)).scalars():
            if row.revoked_at_utc is None:
                row.revoked_at_utc = now
                row.updated_at = now
                session.add(row)

    def router(self, *, config: StoreConfig, current_user: Callable, get_session: Callable,
               respond: Callable, response_model: Any = None, body_model: type | None = None,
               path: str = "/auth/subscription"):
        """FastAPI router: POST {path} {store, purchase_token, product_id?, is_restore?}.

        400 when the store refuses. `respond(session, user)` answers after the commit.
        `body_model` (optional) must have those four fields.
        """
        from fastapi import APIRouter, Depends, HTTPException, status

        router = APIRouter(tags=["premium"])

        def register_subscription(body, user=Depends(current_user), session=Depends(get_session)):
            """Verify a store purchase and save the subscription."""
            try:
                self.register(
                    session, user.id, store=body.store, purchase_token=body.purchase_token,
                    product_id=body.product_id, is_restore=body.is_restore, config=config,
                )
            except VerificationError as error:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
            session.commit()
            session.refresh(user)
            return respond(session, user)

        register_subscription.__annotations__["body"] = body_model or _subscription_in()
        router.add_api_route(path, register_subscription, methods=["POST"], response_model=response_model)
        return router


_SubscriptionIn = None


def _subscription_in():
    global _SubscriptionIn
    if _SubscriptionIn is None:
        from pydantic import BaseModel, Field

        class SubscriptionIn(BaseModel):
            store: str = Field(..., description="google_play | app_store")
            purchase_token: str = Field(..., min_length=1)
            product_id: Optional[str] = None
            # True for restores; only False (a new purchase) may undo an admin revoke.
            is_restore: Optional[bool] = None

        _SubscriptionIn = SubscriptionIn
    return _SubscriptionIn
