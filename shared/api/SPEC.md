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

## The API's bootstrap (server)

What every app's FastAPI backend wires the same way, in `lfd-api` (install as is; it needs FastAPI,
SQLAlchemy and SQLModel, which every app has; the `server` extra names them):

| Module | What |
| --- | --- |
| `lfd_api.database` | `Database(url, pool_recycle=, pool_timeout=, safe_close=)`: the engine (pre-ping, 10 + 20 overflow; SQLite plain), `get_session` (a FastAPI dependency; `safe_close` invalidates a session whose connection died instead of raising), `init_db`, `check_connection` (for `/ready`), `postgres://` taken as `postgresql://` |
| `lfd_api.errors` | `AppError` and `ValidationError` 400, `NotFoundError` 404, `ConflictError` 409, `AuthenticationError` 401, `AuthorizationError` 403, `InfrastructureError` 500; `add_error_handlers(app, development=, internal_detail=, echo_validation_body=, database_errors=, report=lfd_errors.capture)` answers them as `{detail, type}`, 422 for invalid requests, 503 for a full pool or dropped connection (`database_errors`), 500 for the rest |
| `lfd_api.server` | `add_health_routes(app, "Talivo API", check_connection=, health=)`: `GET /`, `/health` (`health()` adds fields), `/ready` (503 with the reason); `is_development(env)` |
| `lfd_api.requests` | `RequestLog` middleware: `X-Request-ID` read or minted, echoed, bound for logs (`current_request_id()`) and crash reports (`tag=lfd_errors.tag`); `RequestMetrics(hot_paths)` counts JSON and `/assets` requests and keeps hot-path latency; slow and hot requests are logged. `configure_logging()`: text, or JSON lines with `LOG_FORMAT=json` |
| `lfd_api.client_key` | `ClientKey` middleware: `X-API-Key` must equal the app's secret (off without one and in development); `exempt`, `exempt_prefixes`, `query_key_paths` (`?api_key=` for players that send no headers); 403 `InvalidOrMissingApiKey` |
| `lfd_api.ops` | `ops_figures(engine, metrics=, connection_budget=)`: database connections, Postgres' `max_connections`, requests and hot-path p95 for the admin's Ops page; `pool_snapshot`, `pool_pressure`, `hint_figure` for the app's own hints |
| `lfd_api.migrations` | Alembic's `env.py` in four lines: `load_env(path_to_.env)`, then `run_migrations(context, engine)` |
| `lfd_api.testing` | `test_database_url("talivo")` (Postgres from `TEST_DATABASE_URL`, else a fresh SQLite file; test env defaults) and, for `conftest.py`, `clear_database(engine)` (tables made once, then emptied before each test) or `reset_database(engine)` (dropped and made again, for suites that change the schema) |

```python
# app/core/database.py
database = Database(settings.database_url, pool_recycle=3600)
engine, get_session, check_connection = database.engine, database.get_session, database.check_connection

# app/core/app_factory.py
add_error_handlers(app, development=is_development(settings.environment), report=lfd_errors.capture)
add_health_routes(app, "Mesozoica API", check_connection=check_connection)

# alembic/env.py
load_env(Path(__file__).resolve().parent.parent / ".env")
from alembic import context
from app.core.database import engine
import app.models.models  # every table
run_migrations(context, engine)
```

The app's JWT and the signed-in user are the account's: `AppTokens` and `UserAuth` in
[`lfd-account`](../account/SPEC.md#backend). Talivo and Mesozoica use all of this; Talivo also
`RequestLog`, `ClientKey` and `ops_figures`.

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
  renewAppCheck: LfdAppCheck.renew,               // optional: a 403 app_check_failed gets a new App Check token and goes again (lfd_app_check)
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
and a request that went out with an old token simply goes again with the new one. A refresh
that is refused (false) ends the session; one that could not be tried (it throws: no network, the
API down) does not: the 401 goes back to the caller and the next request tries again. Timeouts: 30 s,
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
