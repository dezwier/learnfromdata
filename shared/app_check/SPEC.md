# App Check spec

How an app's API knows a request comes from the genuine app on a real device, and not from a script using a copied token or key. Firebase App Check does the proving: Apple (DeviceCheck, or App Attest) or Google (Play Integrity) vouches for the app and the device, and the app gets a short-lived token that it sends with every request. The shared code is [`lfd_app_check`](flutter/) for Flutter and [`lfd-app-check`](python/) for the FastAPI backends.

Signing in says *who* someone is; App Check says *what* they are calling from. A signed-in user with a script still gets through sign-in, but not App Check. It is strong, not absolute: a rooted or jailbroken phone can get around it with effort. Rate limits and AI spend caps ([`api/`](../api/SPEC.md), [`llm/`](../llm/SPEC.md)) stay the last line of defence.

## Two steps

1. **Report** (the default). Every request is checked and counted as valid, missing or invalid; nothing is rejected. Once an hour the API logs a line like:
   `App Check, last 60 min: 412 valid, 37 missing, 0 invalid (92% valid); 0 rejected`
   Search the service's Railway logs for `App Check`. Missing tokens come from app versions without App Check, the web, and devices that can't attest.
2. **Enforce**. When nearly all requests are valid (older versions gone, or the version gate raised, [`app_update/`](../app_update/SPEC.md)), set `APP_CHECK_ENFORCE=1` on the API service. Requests to the app's enforced paths without a valid token then get:

   `403 {"detail": "This request did not come from the official app. …", "code": "app_check_failed"}`

   A 403, not a 401: the client refreshes the session on a 401, which can't help. All other paths are still only counted. Unset the variable to go back to report.

Enforce the paths that cost money or invite abuse: AI generation, image and speech generation, uploads. Leave public reads, store and payment webhooks, the website's forms, and the version check open.

## App

```dart
await Firebase.initializeApp(...);
await LfdAppCheck.activate();             // never throws, never waits on the network

final api = ApiClient(
  baseUrl: ...,
  headers: () => {...appCheckHeaders(), ...yourOtherHeaders()},
  renewAppCheck: LfdAppCheck.renew,       // a refused token: a new one, and the request goes again
);
```

- **Header**: `X-Firebase-AppCheck: <token>`, from `appCheckHeaders()`; empty until the first token arrives (usually within a second of start).
- **An expired token**: a token lives about an hour and the SDK replaces it in time, but not while the app is in the background, so the first requests after coming back can carry an expired one. The app asks for a token again each time it returns to the foreground, and for a request an enforced path still refused (`403 app_check_failed`), `LfdAppCheck.renew` forces a new one and `lfd_api` sends the request again, once. Requests refused together share one renewal; within 30 seconds of one, the next gets its answer.
- **iPhone**: DeviceCheck by default. `activate(appAttest: true)` uses App Attest, which is stronger but needs the App Attest capability on the bundle id, the `com.apple.developer.devicecheck.appattest-environment` entitlement (`production`) and new provisioning profiles (`match`), or the release build fails.
- **Android**: Play Integrity.
- **Debug builds, simulators and emulators**: the debug provider. The first run prints a debug token in the log; add it in the Firebase console (App Check, Apps, the app's menu, Manage debug tokens) for the API to accept it. Against a local API nothing is enforced anyway.
- **Web**: not activated (it would need reCAPTCHA Enterprise). Web requests carry no token, so an app with a web version can't enforce the paths its web version calls.
- **Package versions**: `firebase_core` 4, `firebase_app_check` 0.4, like every app.

## API

```python
from lfd_app_check import AppCheck

app.add_middleware(
    AppCheck,
    enforce=["/api/v1/generate", "/api/v1/images"],  # rejected without a valid token, once APP_CHECK_ENFORCE=1
    exempt=["/api/v1/webhooks", "/api/v1/feedback"],  # never checked nor counted
)
```

- An entry can name methods before the prefix, to leave the reads under a path alone: `"POST /api/v1/knowledge/nodes"`, `"POST,PUT /api/v1/me/photo"`, or to exempt only a public read: `"GET /api/v1/dinosaurs"`. A `*` stands for one path segment: `"POST /api/v1/activities/*/media"`.
- Tokens are verified with Firebase Admin (signature, project, expiry), using the app's Firebase project: `FIREBASE_SERVICE_ACCOUNT_JSON`, as for sign-in ([`account/`](../account/SPEC.md)). A valid token is verified once and then remembered until it expires.
- Health, readiness, the docs and CORS preflights are never checked.
- `verify=` replaces the check in tests; `enforce_now=` overrides the environment variable.

## Setup per app (Firebase console, once)

In the app's Firebase project, **App Check, Apps**:

1. **Android**: register the app with **Play Integrity**. It needs the SHA-256 fingerprint of the app signing key (Play Console, Test and release, App integrity) in the Firebase project settings, and the Play Integrity API enabled for the project.
2. **iPhone**: register the app with **DeviceCheck**: upload a key with DeviceCheck enabled (developer.apple.com, Keys; the push key can have it too), its key id and the team id.
3. Leave the **APIs** tab (Firebase's own services) as it is: our APIs are enforced by `APP_CHECK_ENFORCE`, not there.

Until this is done, tokens are missing or invalid; in report mode that only shows in the counts.

## Apps

| App | Enforced once switched on | Where |
| --- | --- | --- |
| Talivo | AI generation (lemmas, audio, images, grammar, conversations), PDF export, profile photo | `api/app/core/app_check.py` |
| Mesozoica | the assistant, profile photo, site generation (`/sites/field/ensure`, also playable signed out: check the valid share first) | `backend/app/core/app_factory.py` |
| Encyclopia | AI generation (topic maps, packs and quizzes, images), image uploads, profile photo | `backend/app/main.py` |
| Cycle Travels | photo and GPX uploads, route preview (GraphHopper) | `backend/app/main.py` |

Exempt everywhere: the web admin, internal endpoints with their own key, and media loaded by URL (players and image widgets can't send headers).
