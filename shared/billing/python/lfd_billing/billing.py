"""Who pays, from Stripe: Checkout to subscribe, the Customer Portal to manage it, and the webhook
that keeps a small SQLite table up to date. Standard library only; the FastAPI router is in
router.py.

A user is an email address (the learnfromdata.ai login). Subscriptions are stored per email:
`active` when Stripe says active, trialing or past_due (Stripe is still retrying the card) and
the paid period has not ended.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STRIPE_API = "https://api.stripe.com/v1"
ACTIVE = ("active", "trialing", "past_due")
SIGNATURE_TOLERANCE = 300  # seconds, as Stripe's own libraries


class BillingError(RuntimeError):
    """Stripe refused a call, or billing is not set up."""


@dataclass
class BillingConfig:
    app: str  # names the app in Stripe metadata, so one Stripe account can serve several apps
    secret_key: str = ""
    webhook_secret: str = ""
    prices: list[str] = field(default_factory=list)  # Stripe price ids anyone may subscribe to
    enabled: bool = False  # BILLING_ENABLED=1: only then does anyone need to pay
    db_path: Path = Path("data/billing.db")

    @classmethod
    def from_env(cls, app: str, default_db: str | Path = "data/billing.db") -> "BillingConfig":
        env = lambda name: os.getenv(name, "").strip()  # noqa: E731
        return cls(
            app=app,
            secret_key=env("STRIPE_SECRET_KEY"),
            webhook_secret=env("STRIPE_WEBHOOK_SECRET"),
            prices=[p.strip() for p in env("STRIPE_PRICES").split(",") if p.strip()],
            enabled=env("BILLING_ENABLED") in ("1", "true", "yes"),
            db_path=Path(env("BILLING_DB") or str(default_db)),
        )

    @property
    def live(self) -> bool:
        """Payments are switched on: BILLING_ENABLED and a Stripe key."""
        return self.enabled and bool(self.secret_key)


def _flatten(data: dict, prefix: str = "") -> list[tuple[str, str]]:
    """{"line_items": [{"price": "p"}]} -> [("line_items[0][price]", "p")]: Stripe's form encoding."""
    out: list[tuple[str, str]] = []
    for key, value in data.items():
        name = f"{prefix}[{key}]" if prefix else str(key)
        if isinstance(value, dict):
            out += _flatten(value, name)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                out += _flatten(item, f"{name}[{i}]") if isinstance(item, dict) else [(f"{name}[{i}]", str(item))]
        elif isinstance(value, bool):
            out.append((name, "true" if value else "false"))
        elif value is not None:
            out.append((name, str(value)))
    return out


def verify_signature(body: bytes, header: str, secret: str, now: float | None = None) -> dict:
    """Checks a Stripe-Signature header (t=...,v1=...) and returns the event."""
    if not secret:
        raise BillingError("STRIPE_WEBHOOK_SECRET is not set")
    parts: dict[str, list[str]] = {}
    for item in (header or "").split(","):
        k, _, v = item.strip().partition("=")
        parts.setdefault(k, []).append(v)
    try:
        ts = int(parts.get("t", [""])[0])
    except ValueError as exc:
        raise BillingError("No timestamp in the signature") from exc
    want = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    if not any(hmac.compare_digest(want, sig) for sig in parts.get("v1", [])):
        raise BillingError("Signature does not match")
    if abs((time.time() if now is None else now) - ts) > SIGNATURE_TOLERANCE:
        raise BillingError("Signature too old")
    try:
        return json.loads(body)
    except ValueError as exc:
        raise BillingError("Body is not JSON") from exc


def _period_end(sub: dict) -> int:
    """Newer Stripe API versions keep the period on the subscription items."""
    if sub.get("current_period_end"):
        return int(sub["current_period_end"])
    items = (sub.get("items") or {}).get("data") or []
    return max((int(i.get("current_period_end") or 0) for i in items), default=0)


def _price(sub: dict) -> str:
    items = (sub.get("items") or {}).get("data") or []
    return str(((items[0].get("price") or {}).get("id")) if items else "")


class Billing:
    def __init__(self, config: BillingConfig):
        self.config = config
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, app: str, default_db: str | Path = "data/billing.db") -> "Billing":
        return cls(BillingConfig.from_env(app, default_db))

    # -- storage -------------------------------------------------------------------------------
    def _db(self) -> sqlite3.Connection:
        path = self.config.db_path
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE IF NOT EXISTS customers (email TEXT PRIMARY KEY, customer_id TEXT NOT NULL)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS subscriptions (id TEXT PRIMARY KEY, email TEXT NOT NULL,"
            " customer_id TEXT NOT NULL, status TEXT NOT NULL, price_id TEXT NOT NULL DEFAULT '',"
            " period_end INTEGER NOT NULL DEFAULT 0, cancel_at_period_end INTEGER NOT NULL DEFAULT 0,"
            " updated INTEGER NOT NULL)"
        )
        return db

    def customer_id(self, email: str) -> str:
        with self._lock, self._db() as db:
            row = db.execute("SELECT customer_id FROM customers WHERE email = ?", (email.lower(),)).fetchone()
        return row[0] if row else ""

    def _email_for_customer(self, customer_id: str) -> str:
        with self._lock, self._db() as db:
            row = db.execute("SELECT email FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
        return row[0] if row else ""

    def _save_customer(self, email: str, customer_id: str) -> None:
        with self._lock, self._db() as db:
            db.execute(
                "INSERT INTO customers (email, customer_id) VALUES (?, ?)"
                " ON CONFLICT(email) DO UPDATE SET customer_id = excluded.customer_id",
                (email.lower(), customer_id),
            )

    def _save_subscription(self, sub: dict, email: str) -> None:
        with self._lock, self._db() as db:
            db.execute(
                "INSERT INTO subscriptions (id, email, customer_id, status, price_id, period_end,"
                " cancel_at_period_end, updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(id) DO UPDATE SET email = excluded.email, customer_id = excluded.customer_id,"
                " status = excluded.status, price_id = excluded.price_id, period_end = excluded.period_end,"
                " cancel_at_period_end = excluded.cancel_at_period_end, updated = excluded.updated",
                (sub["id"], email.lower(), str(sub.get("customer") or ""), str(sub.get("status") or ""), _price(sub),
                 _period_end(sub), int(bool(sub.get("cancel_at_period_end"))), int(time.time())),
            )

    # -- who has access ------------------------------------------------------------------------
    def subscription(self, email: str, now: float | None = None) -> dict | None:
        """The user's best current subscription, or None."""
        if not email:
            return None
        now = time.time() if now is None else now
        with self._lock, self._db() as db:
            rows = db.execute(
                "SELECT id, status, price_id, period_end, cancel_at_period_end FROM subscriptions"
                " WHERE email = ? ORDER BY period_end DESC", (email.lower(),),
            ).fetchall()
        for sid, status, price, end, cancel in rows:
            if status in ACTIVE and (not end or end > now):
                return {"id": sid, "status": status, "price": price, "periodEnd": end, "cancelAtPeriodEnd": bool(cancel)}
        return None

    def has_access(self, email: str) -> bool:
        """True for everyone while billing is off; else only for a current subscription."""
        if not self.config.live:
            return True
        return self.subscription(email) is not None

    def status(self, email: str) -> dict:
        sub = self.subscription(email) if email else None
        return {
            "enabled": self.config.live,
            "access": self.has_access(email),
            "subscription": sub,
            "prices": self.config.prices if self.config.live else [],
            "canManage": bool(self.config.live and email and self.customer_id(email)),
        }

    # -- Stripe calls --------------------------------------------------------------------------
    def _stripe(self, path: str, data: dict) -> dict:
        if not self.config.secret_key:
            raise BillingError("STRIPE_SECRET_KEY is not set")
        req = urllib.request.Request(
            f"{STRIPE_API}{path}",
            data=urllib.parse.urlencode(_flatten(data)).encode(),
            headers={"Authorization": f"Bearer {self.config.secret_key}",
                     "Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as res:  # noqa: S310 - fixed https host
                return json.loads(res.read())
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read()).get("error", {}).get("message", "")
            except ValueError:
                message = ""
            raise BillingError(message or f"Stripe answered HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise BillingError(f"Stripe could not be reached: {exc.reason}") from exc

    def checkout_url(self, email: str, price: str, success_url: str, cancel_url: str) -> str:
        """A Stripe Checkout page for one of the configured prices."""
        if not self.config.live:
            raise BillingError("Billing is off")
        if not email:
            raise BillingError("Log in first")
        if price not in self.config.prices:
            raise BillingError("Unknown price")
        meta = {"email": email.lower(), "app": self.config.app}
        data: dict[str, Any] = {
            "mode": "subscription",
            "line_items": [{"price": price, "quantity": 1}],
            "client_reference_id": email.lower(),
            "success_url": success_url,
            "cancel_url": cancel_url,
            "allow_promotion_codes": True,
            "metadata": meta,
            "subscription_data": {"metadata": meta},
        }
        customer = self.customer_id(email)
        if customer:
            data["customer"] = customer
        else:
            data["customer_email"] = email.lower()
        return str(self._stripe("/checkout/sessions", data)["url"])

    def portal_url(self, email: str, return_url: str) -> str:
        """Stripe's Customer Portal: change plan, card, invoices, cancel."""
        if not self.config.live:
            raise BillingError("Billing is off")
        customer = self.customer_id(email) if email else ""
        if not customer:
            raise BillingError("No subscription to manage yet")
        return str(self._stripe("/billing_portal/sessions", {"customer": customer, "return_url": return_url})["url"])

    # -- webhook -------------------------------------------------------------------------------
    def handle_webhook(self, body: bytes, signature: str, now: float | None = None) -> str:
        """Verifies and applies one Stripe event; returns its type."""
        event = verify_signature(body, signature, self.config.webhook_secret, now)
        kind = str(event.get("type", ""))
        obj = (event.get("data") or {}).get("object") or {}
        if kind == "checkout.session.completed":
            email = str(obj.get("client_reference_id") or (obj.get("metadata") or {}).get("email") or "")
            customer = str(obj.get("customer") or "")
            if email and customer:
                self._save_customer(email, customer)
        elif kind.startswith("customer.subscription."):
            meta = obj.get("metadata") or {}
            if meta.get("app") and meta.get("app") != self.config.app:
                return kind  # another app on the same Stripe account
            customer = str(obj.get("customer") or "")
            email = str(meta.get("email") or "") or self._email_for_customer(customer)
            if email and obj.get("id"):
                if customer:
                    self._save_customer(email, customer)
                self._save_subscription(obj, email)
        return kind

    def router(self, email_of, return_url: str):
        from .router import make_router

        return make_router(self, email_of, return_url)
