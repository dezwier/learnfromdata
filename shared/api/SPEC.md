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
| 5xx, no answer | | the server is restarting or the network dropped | retries reads (GET) twice, with a short backoff; never writes |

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

## Install

```
lfd-api @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/api/python
```
