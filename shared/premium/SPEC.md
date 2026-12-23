# Premium spec

How an app sells a subscription and knows who has premium. The shared code is [`lfd_premium`](flutter/) for Flutter and [`lfd-premium`](python/) for the FastAPI backends. Each app keeps its product ids, its store keys, its paywall and what premium unlocks.

## Model

One row per user per store in the app's table `subscription`: `user_id`, `store` (`google_play`, `app_store`, `legacy`), `store_subscription_id` (Play purchase token, Apple original transaction id, or `legacy-{user_id}`), `product_id`, `status` (`active`, `in_grace_period`, `canceled`, `expired`), `expires_at_utc`, `started_at_utc`, `updated_at`, `revoked_at_utc`. Unique on (`user_id`, `store`).

A user has premium when a row has an active status (`active` or `in_grace_period`), a future expiry and no revoke. It is derived at read time; nothing else stores it.

## App

| When | Call |
| --- | --- |
| `main()` | `SubscriptionPurchaseService.productIds = {...}`: the store product ids, all unlocking the same premium |
| Signed in | `SubscriptionPurchaseService.startListening(onVerifiedPurchase: ...)`: posts every purchase or restore to the backend |
| Paywall | `getProductDetails()` for store prices (Apple: the App Store Connect storefront currency), `formatStorePrice(product)` |
| Free trial | `freeTrialDays(productId)` after `getProductDetails()`: the days the store gives this customer, null when there is no trial or they had it. Set up in the stores (App Store: an introductory offer, free; Play: an offer with a free phase on the base plan); buying takes it by itself |
| Buy | `purchase(productId)`: completes after the backend registered it; `PurchaseCanceledException` when the user closes the sheet |
| Restore | `restorePurchases()`: true when a subscription was registered |

## Backend

| | |
| --- | --- |
| `POST /api/v1/auth/subscription` `{store, purchase_token, product_id?, is_restore?}` | `subscriptions.router(config=..., current_user=..., get_session=..., respond=...)`. Verifies with Google Play (`purchases.subscriptionsv2`) or the App Store (StoreKit 2 JWS checked against Apple's root certificate, or a legacy receipt through `verifyReceipt`), then saves the row, with the product id the store reports. 400 when the store refuses, or when the receipt holds none of the app's premium products. Google's `CANCELED` (auto-renew off) stays `active` until its expiry; `PAUSED` is `canceled` (no premium until it resumes). |
| Who has premium | `subscriptions.is_active(session, user_id)`, `active_user_ids(session, ids)` for lists, `active_subquery()` inside queries |
| Admin | `grant(session, user_id, expires_at=None)` (store `legacy`, no end by default), `revoke(session, user_id)` |

Only an explicit new purchase (`is_restore: false`) undoes an admin revoke; a restore, or an older client that omits the flag, cannot re-grant premium.

One store subscription gives premium to one account: the account that registered it last (a purchase or a restore) has it, and another account's row with the same store subscription becomes `canceled`. Backend grants are never moved.

`StoreConfig.from_env(product_ids)` reads `APPLE_BUNDLE_ID`, `APPLE_SHARED_SECRET`, `GOOGLE_PLAY_PACKAGE_NAME` and `GOOGLE_PLAY_CREDENTIALS_JSON` (a service account invited in Play Console with the financial and subscription permissions).

## Status

| App | Flutter | Backend |
| --- | --- | --- |
| Talivo | `lfd_premium` | `lfd-premium` |
