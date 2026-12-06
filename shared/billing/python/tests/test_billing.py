import hashlib
import hmac
import json
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from lfd_billing import Billing, BillingConfig, BillingError, verify_signature
from lfd_billing.billing import _flatten

SECRET = "whsec_test"


def billing(tmp_path, **kw) -> Billing:
    cfg = dict(app="code", secret_key="sk_test_x", webhook_secret=SECRET, prices=["price_month"], enabled=True,
               db_path=tmp_path / "billing.db")
    cfg.update(kw)
    return Billing(BillingConfig(**cfg))


def signed(event: dict, ts: int | None = None) -> tuple[bytes, str]:
    body = json.dumps(event).encode()
    ts = int(time.time()) if ts is None else ts
    sig = hmac.new(SECRET.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return body, f"t={ts},v1={sig}"


def sub_event(kind: str, status: str = "active", end: int | None = None, meta: dict | None = None) -> dict:
    end = int(time.time()) + 30 * 86400 if end is None else end
    return {"type": kind, "data": {"object": {
        "id": "sub_1", "customer": "cus_1", "status": status, "cancel_at_period_end": False,
        "metadata": {"email": "Ann@x.com", "app": "code"} if meta is None else meta,
        "items": {"data": [{"price": {"id": "price_month"}, "current_period_end": end}]},
    }}}


def test_off_means_everyone_has_access(tmp_path):
    b = billing(tmp_path, enabled=False)
    assert b.has_access("") and b.has_access("ann@x.com")
    assert b.status("ann@x.com")["enabled"] is False
    with pytest.raises(BillingError):
        b.checkout_url("ann@x.com", "price_month", "s", "c")
    # Enabled without a key is still off.
    assert billing(tmp_path, secret_key="").has_access("ann@x.com")


def test_flatten_matches_stripe_form_encoding():
    assert _flatten({"line_items": [{"price": "p", "quantity": 1}], "metadata": {"a": "b"}, "x": True, "n": None}) == [
        ("line_items[0][price]", "p"), ("line_items[0][quantity]", "1"), ("metadata[a]", "b"), ("x", "true")]


def test_signature(tmp_path):
    body, header = signed({"type": "ping"})
    assert verify_signature(body, header, SECRET)["type"] == "ping"
    with pytest.raises(BillingError):
        verify_signature(body, header.replace("v1=", "v1=0"), SECRET)
    with pytest.raises(BillingError):
        verify_signature(body + b" ", header, SECRET)
    old_body, old = signed({"type": "ping"}, ts=int(time.time()) - 3600)
    with pytest.raises(BillingError):
        verify_signature(old_body, old, SECRET)


def test_webhook_keeps_subscriptions(tmp_path):
    b = billing(tmp_path)
    assert not b.has_access("ann@x.com")
    b.handle_webhook(*signed({"type": "checkout.session.completed",
                              "data": {"object": {"client_reference_id": "ann@x.com", "customer": "cus_1"}}}))
    assert b.customer_id("ann@x.com") == "cus_1"
    b.handle_webhook(*signed(sub_event("customer.subscription.created")))
    assert b.has_access("ann@x.com")
    assert b.subscription("ann@x.com")["price"] == "price_month"
    b.handle_webhook(*signed(sub_event("customer.subscription.updated", status="canceled")))
    assert not b.has_access("ann@x.com")


def test_webhook_finds_email_by_customer_and_skips_other_apps(tmp_path):
    b = billing(tmp_path)
    b.handle_webhook(*signed({"type": "checkout.session.completed",
                              "data": {"object": {"client_reference_id": "ann@x.com", "customer": "cus_1"}}}))
    b.handle_webhook(*signed(sub_event("customer.subscription.created", meta={})))
    assert b.has_access("ann@x.com")
    other = billing(tmp_path / "other")
    other.handle_webhook(*signed(sub_event("customer.subscription.created", meta={"email": "bo@x.com", "app": "accounting"})))
    assert not other.has_access("bo@x.com")


def test_ended_period_has_no_access(tmp_path):
    b = billing(tmp_path)
    b.handle_webhook(*signed(sub_event("customer.subscription.updated", end=int(time.time()) - 10)))
    assert not b.has_access("ann@x.com")


def test_checkout_sends_price_and_email(tmp_path, monkeypatch):
    b = billing(tmp_path)
    sent = {}

    def fake(path, data):
        sent["path"], sent["data"] = path, data
        return {"url": "https://checkout.stripe.com/x"}

    monkeypatch.setattr(b, "_stripe", fake)
    assert b.checkout_url("Ann@x.com", "price_month", "https://a/?b=done", "https://a/") == "https://checkout.stripe.com/x"
    assert sent["path"] == "/checkout/sessions"
    assert sent["data"]["customer_email"] == "ann@x.com"
    assert sent["data"]["subscription_data"]["metadata"] == {"email": "ann@x.com", "app": "code"}
    with pytest.raises(BillingError):
        b.checkout_url("ann@x.com", "price_other", "s", "c")


def test_router(tmp_path, monkeypatch):
    app = FastAPI()
    off = billing(tmp_path, enabled=False, webhook_secret="")
    app.include_router(off.router(email_of=lambda r: r.headers.get("x-user-email", ""), return_url="https://a/"))
    c = TestClient(app)
    assert c.get("/api/billing", headers={"x-user-email": "ann@x.com"}).json()["access"] is True
    assert c.post("/api/billing/checkout", json={}).status_code == 404
    assert c.post("/api/billing/webhook", content=b"{}").status_code == 404

    app2 = FastAPI()
    on = billing(tmp_path / "on")
    monkeypatch.setattr(on, "_stripe", lambda path, data: {"url": "https://checkout.stripe.com/y"})
    app2.include_router(on.router(email_of=lambda r: r.headers.get("x-user-email", ""), return_url="https://a/"))
    c2 = TestClient(app2)
    assert c2.post("/api/billing/checkout", json={}).status_code == 401
    assert c2.post("/api/billing/checkout", json={}, headers={"x-user-email": "ann@x.com"}).json()["url"].endswith("/y")
    body, header = signed(sub_event("customer.subscription.created"))
    assert c2.post("/api/billing/webhook", content=body, headers={"stripe-signature": header}).status_code == 200
    assert c2.post("/api/billing/webhook", content=body, headers={"stripe-signature": "t=1,v1=x"}).status_code == 400
    assert c2.get("/api/billing", headers={"x-user-email": "ann@x.com"}).json()["access"] is True
