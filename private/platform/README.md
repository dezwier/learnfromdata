# Platform: usage and cost on Railway

What every app uses on Railway (CPU, memory, volumes, egress) and what it costs, shown in the
Admin at `private.learnfromdata.ai/admin/all/` (all apps) and per app, as the **Railway**,
**OpenAI** and **Google** views (`?view=railway|openai|google`; Google is a placeholder until its
billing export is read; without `view`, Railway and OpenAI on one page).

- Railway service `private-platform` (root `/private/platform`), no public domain. The website's
  nginx proxies `/admin/usage/app/` to it after the Google login, with `X-Private-Gate`.
- Also public at `learnfromdata.ai/usage/` (nginx `/usage/app/`, public server). Only the private
  server's proxy sends `X-Usage-Scope: admin`; every other request gets `public_view()` in
  `app/data.py`: no bill, workspace or plan, no service ids, the private services of
  learnfromdata.ai as one row, and `?fresh=1` ignored, so visitors only ever read the cache.
- Reads Railway's public GraphQL API with `RAILWAY_API_TOKEN` (a workspace token, set by hand in
  the Railway dashboard, never in git). Queries only; the client refuses mutations. Cached 5 min.
- Which project and services make up each app: `app/apps.py`. Prices: `app/pricing.py` (estimates;
  "Billed so far" is Railway's own figure for the workspace).
- OpenAI usage and cost per app (public and admin, `GET /api/llm`; visitors never force a fetch): `app/llm.py` reads each app's
  `GET /api/v1/internal/llm-usage?days=N` (shared `lfd-llm`, see `shared/llm/SPEC.md`) with
  `X-Usage-Key: $LFD_USAGE_KEY`. The apps share one OpenAI key, so OpenAI's own usage pages
  cannot split it per app; each app records every call itself. App API bases: `app/apps.py`.
- Google Cloud cost per app (`GET /api/google`, public without project ids): `app/gcp.py` queries the
  Cloud Billing export of the **Archipelago** billing account in BigQuery
  (`talivo-367f8.billing_export`, EU; standard usage cost), as the service account
  `lfd-platform-billing@talivo-367f8.iam.gserviceaccount.com` (BigQuery Job User on the project, Data
  Viewer on the dataset only). Cost is cost + credits, in the account's currency. Each app's Cloud
  projects: `gcp_projects` in `app/apps.py`; other projects on the account are listed apart.
  The export itself is switched on in the Cloud console (Billing → Billing export → BigQuery export
  → Standard usage cost); Google has no API for that.
- Lines of code per app (`GET /api/code?range=7d|30d|90d|1y|all`, public, the **GitHub** view): `app/code.py`
  keeps a bare partial clone of each app's repo (`github` in `app/apps.py`; blobs over 256 kB left on GitHub)
  in `CODE_DIR` and reads `git log --numstat` along the default branch's first parents: summed from the first
  commit, that is the size of the code at any time, no database. Every file falls in one category per split:
  part (folder), language (extension), feature (words in the path). New commits come in on a GitHub push
  webhook (`POST /api/github/webhook`, signed with `GITHUB_WEBHOOK_SECRET`; nginx passes it at
  `learnfromdata.ai/usage/app/api/github/webhook`, the only POST) and every 5 minutes as a fallback.
- Charts: Chart.js 4.5.1 (MIT), vendored in `app/static/` so the private origin loads no third-party script.

Variables: `GITHUB_TOKEN` (read access to the private Talivo repo), `GITHUB_WEBHOOK_SECRET`, `RAILWAY_API_TOKEN`, `LFD_USAGE_KEY` (same value as on each app's API), `GOOGLE_BILLING_TABLE`
(`talivo-367f8.billing_export.gcp_billing_export_v1_0129CC_3B3A18_0EEA76`), `GOOGLE_BILLING_CREDENTIALS` (the service
account's JSON key, raw or base64), `PRIVATE_GATE_SECRET` (references `private-accounting`'s), `PORT=8080`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest httpx
RAILWAY_API_TOKEN=... .venv/bin/uvicorn app.main:app --port 8000   # no gate locally
.venv/bin/pytest -q
```
