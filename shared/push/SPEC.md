# Push spec

How the apps (Talivo, Mesozoica, and any new one) send push notifications. The shared code is [`lfd_push`](flutter/) for Flutter and [`lfd-push`](python/) for the FastAPI backends. Each app keeps what to send, when, and what a tap opens.

## Delivery

Firebase Cloud Messaging, through the app's own Firebase project (the one it signs in with, see [`../account/SPEC.md`](../account/SPEC.md)). iOS needs the app's APNs key uploaded in that Firebase project. Web gets no push; it shows in-app notifications only.

## App

| When | Call |
| --- | --- |
| `main()`, after `Firebase.initializeApp` | `await LfdPush.setUp()`: background handler, Android 13+ permission, no system banner while the app is open on iOS |
| Signed in (after sign-in, and at launch with a session) | `LfdPush.register((token, platform) => api.post('/api/v1/auth/device-token', ...))`: asks permission on iOS, posts the token now and whenever FCM rotates it |
| Signed out | `LfdPush.unregister()` |
| Message while the app is open | `LfdPush.onForeground`: the message data; the app refreshes its notification list or shows its own UI |
| Notification tapped | `LfdPush.onOpen()`: the data of the tap that launched the app, then every later tap; the app opens the right screen |

## Backend

Table `user_device_token`: `id`, `user_id`, `token` (unique), `platform` (`android`, `ios`, `web`), `created_at`, `last_used_at`. The app owns the model and migration; `DeviceTokens(model)` works on it.

| | |
| --- | --- |
| `POST /api/v1/auth/device-token` `{token, platform}` | `app.include_router(tokens.router(current_user=..., get_session=...), prefix="/api/v1/auth")`. A token already stored for another user moves to this one (the device changed hands). 204. |
| Send | `tokens.notify(session, user_id, title=, body=, data={"type": ...}, badge=)`: every device of the user; tokens FCM reports gone are deleted. Data values are sent as strings. |
| Badge only | `tokens.sync_badge(session, user_id, unread)`: silent, after the user read notifications in the app. |
| Account deletion | `tokens.delete_for_user(session, user_id)` in the deletion transaction. |

Every message's data has a `type` (for example `cards_due`, `site_discovered`); the app routes on it. Preferences (which types a user wants) are the app's own columns, checked before `notify`.

Firebase Admin comes from `lfd-account` (`FIREBASE_SERVICE_ACCOUNT_JSON`). Without it nothing is sent and nothing fails.

## Status

| App | Flutter | Backend |
| --- | --- | --- |
| Talivo | `lfd_push` | `lfd-push` |
| Mesozoica | `lfd_push` | `lfd-push` |
