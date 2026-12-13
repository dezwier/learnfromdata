# App Monitoring (platform): hosting and AI model usage and cost, and status

What every app uses and what it costs, shown in the **App Monitoring** app, public at
`learnfromdata.ai/monitoring/<app>/` (and `/monitoring/all/`; page
`website/src/components/MonitoringView.astro`), as two views by kind of cost, named generically, not by brand:
**Hosting** (`?view=hosting`, the default: Railway, and Google Cloud's non-AI services), **Storage** (`?view=storage`: Cloudflare R2) and
**AI Models** (`?view=ai`: OpenAI, and Google's AI services: Gemini, Vertex AI, speech, vision,
translation; see `AI_SERVICE` in `app/gcp.py`). Each view lists only the providers the app uses.

- Every amount is in **euros**. Railway and OpenAI report dollars; `app/fx.py` reads the ECB's daily
  reference rate (at most every 12 hours, the last rate kept if the ECB cannot be read) and every
  API response carries it as `fx`; the page converts. Google's billing account is in euros already.

- **Status** (`?view=status`, `GET /api/status`, `app/status.py`): what each app runs where and
  whether it is up. Per Railway service and environment (PR environments left out): the commit its
  active deployment runs, a deploy in progress or a failed one, whether its branch has changed the
  service's folder since (a skipped deploy changes nothing), and a request to its domain's health
  check path (else `/`; below 500 within 8 s is up). Per repo (GitHub): `main`, what `main` has that
  `production` lacks (`make promote`, and whether the backend folder changed), the latest run of
  each workflow on main; for a mobile app the version in `pubspec.yaml` on main, the newest public
  and beta tags, the last Release run (Google Play; the App Store half runs on the Mac and is not
  shown), commits since the release that touch the app's folder, and `GET {api}/api/v1/config/app-version`.
  In three parts the page asks for at once and draws as each comes, its places pulsing until then:
  `GET /api/status/services` (Railway and health, every minute), `/repos` (GitHub, every 3 minutes)
  and `/stores` (every 5). Each is answered from its cache at once and refreshed in the background
  once it is old (`Fresh` in `app/main.py`), so nobody waits for the providers except the first
  request after a start, which the service fetches itself as it starts. GitHub comparisons between
  two commits are kept for good. No domains in the answer.
- **Stores** in the Status view (`app/stores.py`): the App Store's live version, the one waiting for
  Apple (or rejected) and the newest TestFlight build; each Google Play track's newest release (read
  in a Play edit that is deleted again, never committed). Same keys and names as the releases:
  `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_KEY_P8`, `PLAY_SERVICE_ACCOUNT_JSON` (raw or base64), set from
  the Mac with `shared/deploy/deploy monitoring-secrets`. Bundle id and package name: each app's
  release workflow. Cached 5 minutes.

- Railway service `private-platform` (root `/private/platform`), no public domain. The website's
  nginx proxies `learnfromdata.ai/monitoring/app/` to it, with `X-Private-Gate`.
- One view for everyone: Railway's bill and every service by name, without provider ids
  (`public_view()` in `app/data.py`, no Google project ids). Every endpoint answers from a cache of
  5 minutes and nobody can force a fetch, so visitors cannot drive calls to the providers; errors
  reach the page without detail and are printed to the service's log.
- Reads Railway's public GraphQL API with `RAILWAY_API_TOKEN` (a workspace token, set by hand in
  the Railway dashboard, never in git). Queries only; the client refuses mutations. Cached 5 min.
- Which project and services make up each app: `app/apps.py`. Prices: `app/pricing.py` (estimates;
  "Billed so far" is Railway's own figure for the workspace).
- OpenAI usage and cost per app (`GET /api/llm`): `app/llm.py` reads each app's
  `GET /api/v1/internal/llm-usage?days=N` (shared `lfd-llm`, see `shared/llm/SPEC.md`) with
  `X-Usage-Key: $LFD_USAGE_KEY`. The apps share one OpenAI key, so OpenAI's own usage pages
  cannot split it per app; each app records every call itself. App API bases: `app/apps.py`.
  It also reads what OpenAI billed the whole account per UTC day (`GET /v1/organization/costs`, with
  `OPENAI_ADMIN_KEY`) and shows "Billed by OpenAI" and "Not recorded": what was billed but no app
  recorded, such as a script that called OpenAI without `lfd-llm`. Without the key, both are left out.
- Google Cloud cost per app (`GET /api/google?kind=ai|hosting`, public without project ids): `app/gcp.py` queries the
  Cloud Billing export of the **Archipelago** billing account in BigQuery
  (`talivo-367f8.billing_export`, EU; standard usage cost), as the service account
  `lfd-platform-billing@talivo-367f8.iam.gserviceaccount.com` (BigQuery Job User on the project, Data
  Viewer on the dataset only). Cost is cost + credits, in the account's currency. Each app's Cloud
  projects: `gcp_projects` in `app/apps.py`; other projects on the account are listed apart.
  The export itself is switched on in the Cloud console (Billing → Billing export → BigQuery export
  → Standard usage cost); Google has no API for that.
- Cloudflare R2 per app (`GET /api/cloudflare`, the Storage view, with charts over the range): `app/cloudflare.py` reads Cloudflare's
  GraphQL Analytics API (`r2StorageAdaptiveGroups`, `r2OperationsAdaptiveGroups`) for each app's
  media bucket and its `-staging` twin (`r2_bucket` in `app/apps.py`, see `shared/media/SPEC.md`):
  storage, objects, Class A and Class B requests, and the month's cost at R2's list prices, the
  account's free tier taken off the account's total only. Buckets that are no app's show as one row.
- **Image proxy** (`GET /api/image-proxy?url=...`, `app/image_proxy.py`): fetches a photo URL pasted on
  the Dog Breeds page, because browsers cannot read most cross-origin images. Public through
  nginx (`location = /api/image-proxy`), so it is built to be safe: `http`/`https` on the default ports
  only; every address the host resolves to must be public (private, loopback, link-local, multicast,
  reserved, carrier-grade NAT and IPv4-mapped forms are refused, 403) and the connection goes to the
  checked address; at most 3 redirects, each checked again; 10 s timeout; 8 MB cap (413); the body
  must decode as JPEG, PNG, WebP or GIF (415) and comes back as a JPEG of at most 1024 px, EXIF
  turned upright, transparency on white; 20 requests a minute per client (first `X-Forwarded-For`
  address, 429). Errors are `{"error": "..."}` without detail; nothing is stored; the log has only the
  host and the status. Responses are `Cache-Control: no-store`.
- Charts: Chart.js 4.5.1 (MIT), vendored in `app/static/` so the private origin loads no third-party script.

Variables: `RAILWAY_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` (an account API token
with only Account Analytics: Read), `LFD_USAGE_KEY` (same value as on each app's API), `OPENAI_ADMIN_KEY` (an OpenAI admin key, read only,
to read the account's costs; not the apps' `OPENAI_API_KEY`), `GOOGLE_BILLING_TABLE`
(`talivo-367f8.billing_export.gcp_billing_export_v1_0129CC_3B3A18_0EEA76`), `GOOGLE_BILLING_CREDENTIALS` (the service
account's JSON key, raw or base64), `PRIVATE_GATE_SECRET` (references `private-accounting`'s), `GITHUB_TOKEN` (Status: a fine-grained
token, public repositories, no permissions; without it GitHub allows 60 requests an hour, too few), `PORT=8080`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest httpx
RAILWAY_API_TOKEN=... .venv/bin/uvicorn app.main:app --port 8000   # no gate locally
.venv/bin/pytest -q
```
