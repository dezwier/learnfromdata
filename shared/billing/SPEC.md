# Billing spec (web apps)

How a learnfromdata.ai web app takes payment by card and knows who has paid. Stripe does the paying: [Checkout](https://docs.stripe.com/payments/checkout) to subscribe, the [Customer Portal](https://docs.stripe.com/customer-management) to change card or plan, see invoices or cancel. The shared code is [`lfd-billing`](python/) for the FastAPI services. The phone apps sell through the stores instead: see [`../premium/`](../premium/).

Users in: [Accounting](../../private/accounting/) and [Code Analysis](../../private/code/). Both are free today: billing is built in but off.

## Off until switched on

Billing is **off** unless the service has `BILLING_ENABLED=1` and `STRIPE_SECRET_KEY`. While it is off, `has_access(email)` is true for everyone, `GET /api/billing` says `enabled: false`, and checkout, portal and webhook answer 404. An app decides itself what needs access; nothing is gated today.

## Model

A user is the email address of the learnfromdata.ai login. Two tables in a small SQLite file (`BILLING_DB`, on the service's volume): `customers` (email → Stripe customer) and `subscriptions` (Stripe subscription id, email, customer, status, price, end of the paid period, cancel at period end). A user has access when a subscription is `active`, `trialing` or `past_due` (Stripe is still retrying the card) and its paid period has not ended. One Stripe account serves every app: Checkout puts `{email, app}` in the subscription's metadata, and each app only keeps its own.

## Backend

```python
from lfd_billing import Billing

billing = Billing.from_env(app="code", default_db="/data/billing.db")
app.include_router(billing.router(email_of=lambda request: viewer().email, return_url=APP_URL))
billing.has_access(email)  # True while billing is off
```

| Endpoint | |
| --- | --- |
| `GET /api/billing` | `{enabled, access, subscription, prices, canManage}` for the signed-in user |
| `POST /api/billing/checkout` `{price?}` | `{url}` of a Stripe Checkout page (default: the first price). 401 signed out, 404 while off |
| `POST /api/billing/portal` | `{url}` of the Customer Portal, once the user has a Stripe customer |
| `POST /api/billing/webhook` | Stripe's webhook, checked against `STRIPE_WEBHOOK_SECRET` (the app's Origin check must let it through) |

Variables per service: `BILLING_ENABLED`, `STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET`, `STRIPE_PRICES` (comma-separated price ids), `BILLING_DB`.

## Switching it on (per app)

1. In [Stripe](https://dashboard.stripe.com/products), create a product with a monthly (and yearly) price; note the price ids.
2. Turn on the [Customer Portal](https://dashboard.stripe.com/settings/billing/portal).
3. Add a [webhook endpoint](https://dashboard.stripe.com/webhooks) for `checkout.session.completed` and `customer.subscription.*` at `https://private.learnfromdata.ai/<app>/app/api/billing/webhook`; note its signing secret.
4. Set the variables above on the app's Railway service, with `BILLING_ENABLED=1`.
5. In the app, check `billing.has_access(email)` where the free tier ends, and show a subscribe button that posts to `/api/billing/checkout`.

Install: `lfd-billing[fastapi] @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/billing/python`.
