"""FastAPI endpoints for a web app: status, checkout, portal and the Stripe webhook.

    app.include_router(billing.router(email_of=lambda request: viewer().email, return_url=APP_URL))

The app's own middleware must let POST /api/billing/webhook through without its Origin check:
the call comes from Stripe and is checked by its signature instead.
"""
from __future__ import annotations

from typing import Callable

from fastapi import APIRouter, Body, HTTPException, Request

from .billing import Billing, BillingError

WEBHOOK_PATH = "/api/billing/webhook"


def make_router(billing: Billing, email_of: Callable[[Request], str], return_url: str) -> APIRouter:
    r = APIRouter()

    @r.get("/api/billing")
    def status(request: Request) -> dict:
        return billing.status(email_of(request))

    @r.post("/api/billing/checkout")
    def checkout(request: Request, payload: dict = Body(default={})) -> dict:
        if not billing.config.live:
            raise HTTPException(404, "Billing is off: everything is free")
        email = email_of(request)
        if not email:
            raise HTTPException(401, "Log in first")
        price = str(payload.get("price") or (billing.config.prices[0] if billing.config.prices else ""))
        sep = "&" if "?" in return_url else "?"
        try:
            url = billing.checkout_url(email, price, f"{return_url}{sep}billing=done", f"{return_url}{sep}billing=canceled")
        except BillingError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"url": url}

    @r.post("/api/billing/portal")
    def portal(request: Request) -> dict:
        if not billing.config.live:
            raise HTTPException(404, "Billing is off: everything is free")
        try:
            return {"url": billing.portal_url(email_of(request), return_url)}
        except BillingError as exc:
            raise HTTPException(400, str(exc)) from exc

    @r.post(WEBHOOK_PATH)
    async def webhook(request: Request) -> dict:
        if not billing.config.webhook_secret:
            raise HTTPException(404, "No Stripe webhook here")
        try:
            kind = billing.handle_webhook(await request.body(), request.headers.get("stripe-signature", ""))
        except BillingError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"received": kind}

    return r
