# API spec

How an app's phone client and its API talk: the same errors, the same limits, the same
retries in every app. The server side is [`lfd-api`](python/) (Python); the client side is
[`lfd_api`](flutter/) (Flutter).

## Errors

Every error is JSON with at least `detail` (text a person can read). A 429 also carries `code`
and `retry_after` (seconds), and a `Retry-After` header:

| Status | `code` | Means | The client |
| --- | --- | --- | --- |
| 401 | | the token is missing or expired | refreshes the token once and repeats the request; still 401: the session has ended |
| 429 | `rate_limited` | too many requests, this minute (below) | shows "try again in a moment"; never retries by itself |
| 429 | `ai_user_limit` | this user's AI allowance for today is used up ([`llm/`](../llm/SPEC.md)) | says so; until tomorrow |
| 429 | `ai_spend_limit` | the app's AI budget for today is used up | says so; until tomorrow |
| 502, 503, 504, no answer | | the server is restarting or the network dropped | retries reads (GET) twice, with a short backoff; never writes |

## Request limits (server)

In memory, per process (one Railway replica per app), counted per rule and per client: the
signed-in user when the app can say who it is cheaply, else the caller's IP (Railway's
`X-Real-IP`). Each rule counts on its own, so browsing never uses up the feedback allowance.
Health, readiness, the docs and CORS preflights are never counted.

```python
from lfd_api import RateLimit, Rule, bearer_user

app.add_middleware(
    RateLimit,
    default=Rule("", 300, 60),                    # 300 a minute for everything else
    rules=[
        Rule("/api/v1/feedback", 12),             # longest prefix wins
        Rule("/api/v1/lemma/audio/generate", 30),
        Rule("/api/v1/config", None),             # not limited
    ],
    key=bearer_user(verify_token),                # optional: the user in the app's own JWT; else by IP
    exempt=lambda request: request.query_params.get("cached") == "true",  # optional
)
```

Limits stop floods and scripts; they are not product rules. What a user may do per day (AI
allowance, exports a week) is counted in the database, by [`llm/`](../llm/SPEC.md) or by the app.

`too_many_requests(detail, retry_after, code=…)` gives the same 429 for an app's own limits.

## In the app (Flutter)

One `ApiClient` per app, made at start-up; every request goes through it.

```dart
import 'package:lfd_api/lfd_api.dart';

final api = ApiClient(
  baseUrl: '${AppConfig.baseUrl}/api/v1',
  token: store.token,                             // the app's own JWT, null when signed out (lfd_account SessionStore)
  refresh: session.refresh,                       // optional: a new JWT from Firebase; true when it worked (AppSession)
  onUnauthorized: session.unauthorized,           // optional: a 401 the refresh did not fix: session.onExpired
  headers: () => {'X-Client-Key': clientKey},     // optional: on every request
);

final me = await api.get('/me') as Map<String, dynamic>;
await api.post('/feedback', body: {'text': text}, idempotencyKey: id);
await api.multipart('/me/photo', method: 'PUT', files: [ApiFile('file', bytes, filename: 'me.jpg', contentType: 'image/jpeg')]);

try {
  await api.post('/assistant/ask', body: {'question': q});
} on ApiException catch (e) {
  if (e.isAiLimit) showLimit(e.retryAfter);       // this user's allowance, or the app's, for today
  else if (e.isRateLimited) showTryAgain();
  else if (e.isNetwork) showOffline();
}
```

| | |
| --- | --- |
| `get`, `post`, `put`, `patch`, `delete` | the decoded JSON (null when empty); `ApiException` for anything else than 2xx |
| `getBytes`, `multipart` | bytes (an image); an upload, its JSON reply |
| `send`, `sendMultipart` | the `http.Response` whatever its status, for an app that maps errors itself (Talivo); token, refresh, retries and timeouts still apply |
| `ApiException` | `status` (0: no answer), `code`, `message`, `retryAfter`, `body`; `isNetwork`, `isUnauthorized`, `isNotFound`, `isValidation`, `isServer`, `isRateLimited`, `isAiLimit` |

The token's storage, the Firebase exchange and the session-expired hook are the account's:
`SessionStore` and `AppSession` in [`lfd_account`](../account/SPEC.md#session).

Both error shapes are read: `{detail, code, retry_after}` and Encyclopia's
`{code, message, details: {retry_after}}`. A refresh is shared by every request that waits on it,
and a request that went out with an old token simply goes again with the new one. Timeouts: 30 s,
2 min for uploads. The shared packages that call the API (moderation, social, notifications)
take functions, which fit the client's methods: `get: (path, query) => api.get(path, query: query)`.

## Install

```
lfd-api @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/api/python
```

```yaml
lfd_api:
  git:
    url: https://github.com/dezwier/learnfromdata.git
    path: shared/api/flutter
```
