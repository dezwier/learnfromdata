# LLM usage

Every app calls OpenAI the same way, with the same key, and records what each call cost, so
each app can cap its spend and the platform can chart all of them together.

## Calls

Only through `lfd-llm` ([`python/`](python/)), one `LLM` per process: `LLM.from_env("<app>", store=UsageStore(engine))`.

| Method | For |
| --- | --- |
| `json(prompt, feature=…, images=…)` | structured output, also with images (vision); invalid JSON is retried once |
| `text(messages, feature=…)` / `stream(…)` | chat replies, whole or as deltas |
| `image(prompt, feature=…)` | image generation |
| `transcribe(audio, feature=…)` | speech to text |
| `embed(texts, feature=…)` | embeddings |

`feature` names what the call is for (`lemma_generation`, `chat`, `dinosaur_image`…): it is the
split in the charts. Pass `user_id` when a user caused the call.

Errors: `LLMUnavailable` (no key, key refused, out of credit, rate limited after the SDK's
retries, or a `LimitReached`) means stop, don't retry in a loop; `LLMError` is any other failure.

## Spend caps

Two daily caps in USD, reset at UTC midnight, both read from `lfd_llm_usage`:

| Cap | Set with | When reached |
| --- | --- | --- |
| The app's | `LLM_DAILY_LIMIT_USD` / `daily_limit_usd` | `SpendLimitReached`: every call stops |
| Each user's | `LLM_USER_DAILY_LIMIT_USD` / `user_daily_limit_usd`; `user_limit=lambda user_id: …` for tiers (premium) | `UserLimitReached`: that user's calls stop |

Both are `LimitReached`, which carries `retry_after` (seconds to the reset). Every call checks
them itself before going to OpenAI; only calls given a `user_id` count against a user's cap,
so pass it whenever a user caused the call. `llm.check(user_id=…)` checks without calling: use
it before work that does not go through `LLM` (another provider, a RAG library) or before
queueing a job, to refuse at once. `llm.allowance(user_id)` gives limit, spent, remaining and
`resets_at`, for a "left today" in the app.

The per-user cap is a cost safeguard, one number in dollars. Limits the user sees as product
rules ("5 cards a day on the free plan") are the app's own.

In the API, `lfd_llm.router.add_limit_handler(app)` answers any `LimitReached` with the apps'
429: `{"detail", "code": "ai_user_limit" | "ai_spend_limit", "retry_after"}` and a
`Retry-After` header, the same shape as request limits ([`api/`](../api/SPEC.md)).

## Configuration (env, the same names in every app)

| Variable | Default |
| --- | --- |
| `OPENAI_API_KEY` | required; one key for all apps |
| `OPENAI_MODEL` | `gpt-6.1-terra` |
| `OPENAI_IMAGE_MODEL`, `OPENAI_IMAGE_SIZE`, `OPENAI_IMAGE_QUALITY` | `gpt-image-2.5-flare`, `1024x1024`, `low` |
| `OPENAI_TRANSCRIBE_MODEL` | `gpt-4o-mini-transcribe` |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` |
| `LLM_DAILY_LIMIT_USD` | none; when set, calls stop for the rest of the UTC day once reached |
| `LLM_USER_DAILY_LIMIT_USD` | none; when set, a user's calls stop for the rest of the UTC day once they reach it |
| `LFD_USAGE_KEY` | none; the platform's key for the usage endpoint (404 without it) |

## Usage

- Table `lfd_llm_usage` in the app's own database, one row per call: time, feature, model,
  user, input / cached / output tokens, images, audio seconds, USD. Account deletion calls
  `UsageStore.forget_user(id)` (rows stay, the user id goes). The app creates it in a
  migration with `usage_table(MetaData()).create(bind, checkfirst=True)`.
- Cost is an estimate from `lfd_llm/pricing.py` (OpenAI's list prices). A model missing there
  is billed high on purpose; add it when you switch models. A dated snapshot (`gpt-5-mini-2025-08-07`)
  costs what its model costs; any other suffix (`gpt-5-pro`) is a different model, so missing.
- `GET /api/v1/internal/llm-usage?days=30` with header `X-Usage-Key: $LFD_USAGE_KEY` returns
  totals per UTC day, feature and model (`lfd_llm.router.usage_router`). The learnfromdata
  platform (`private/platform`) reads it from every app and charts it next to Railway.
