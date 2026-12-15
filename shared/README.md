# Shared across apps

The studio's library: what every app (Talivo, Mesozoica, Encyclopia, Cycle Travels, and the next one) has in common, as modules. Each module is a folder with the same shape:

```
shared/<module>/
  SPEC.md     what it does, how an app wires it in, and which apps use it
  python/     lfd-<module>  (the API side: FastAPI routers, SQL tables, helpers)
  flutter/    lfd_<module>  (the phone side: widgets, controllers, the client)
```

A module has only the halves it needs. An app takes every package from one learnfromdata commit: Python as `lfd-x @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/x/python`, Flutter from git with `path: shared/x/flutter` and `ref: <commit>`. `make shared` in the app moves them all to the latest commit, `make shared status` shows which are in use ([deploy](deploy/README.md#shared-packages-at-one-commit)). When an app moves onto shared code, delete the app's own version of it.

## Modules

### Foundation: every app starts with these

| Module | What | Packages | Apps |
| --- | --- | --- | --- |
| [`api/`](api/SPEC.md) | How phone and API talk: one error shape, request limits per user or IP (429 with `retry_after`), and the client (token, one shared refresh on a 401, retried reads, typed errors); the API's bootstrap (database, error handlers, health routes, request ids, migrations, test database) | `lfd-api`, `lfd_api` | all four |
| [`account/`](account/SPEC.md) | Sign-in (Firebase: email, Google, Apple) and its screen, the app's own JWT and session (issued, checked, stored, renewed, expired), the signed-in user, the settings sheet with the Profile and Account tabs, account deletion | `lfd-account`, `lfd_account` | all four |
| [`errors/`](errors/SPEC.md) | Crash reporting (Sentry, errors only, free plan) | `lfd-errors`, `lfd_errors` | all four |
| [`app_check/`](app_check/SPEC.md) | Only the genuine app may call the API: Firebase App Check token on every request, counted first, then required on the expensive paths (`APP_CHECK_ENFORCE=1`) | `lfd-app-check`, `lfd_app_check` | all four |
| [`ci/`](ci/SPEC.md) | Lint baseline, reusable workflows: tests on Postgres, Flutter analyze and tests | workflows | all four |
| [`deploy/`](deploy/README.md) | `make phone\|ios\|android\|release [ios\|android] [beta]`: builds and store releases through CI | script, fastlane | all four |

### Running the app: settings, jobs, the admin

| Module | What | Packages | Apps |
| --- | --- | --- | --- |
| [`config/`](config/SPEC.md) | Settings an admin changes without a deploy (limits, minimum app version, AI allowance), with defaults in code and env, and their history | `lfd-config` | all four |
| [`admin/`](admin/SPEC.md) | One admin at `private.learnfromdata.ai/admin/<app>/`: Users, Ops (jobs), Config, Analytics, plus the app's own pages | `lfd-admin`, [`private/admin`](../private/admin/) | all four |
| [`jobs/`](jobs/SPEC.md) | Job queue in Postgres (no Redis), worker loop, scheduled jobs (`crons.yaml`, editable in the admin) | `lfd-jobs` | all four |
| [`analytics/`](analytics/SPEC.md) | Who opens the apps, who comes back, what they do: events in the app's own Postgres, sent from the phone, shown in the admin | `lfd-analytics`, `lfd_analytics` | all four |
| [`app_update/`](app_update/SPEC.md) | The installed version (`AppVersion`) and force update: `GET /config/app-version` and the blocking screen | `lfd_app_update` | all four |

### AI and media

| Module | What | Packages | Apps |
| --- | --- | --- | --- |
| [`llm/`](llm/SPEC.md) | OpenAI calls with retries, usage and cost per call and per user, a daily cap for the app and an allowance per user (429 `ai_user_limit` / `ai_spend_limit`) | `lfd-llm` | Talivo, Mesozoica, Encyclopia |
| [`images/`](images/SPEC.md) | AI images on top of `llm/` and `media/`: generate, retry, shape to the app's sizes | `lfd-images` | Mesozoica, Encyclopia |
| [`media/`](media/SPEC.md) | Files in R2 (one bucket per app), served with a cache policy (`Cache.PERMANENT`, `DAY`, `PRIVATE`) | `lfd-media` | all four |

### Product features

| Module | What | Packages | Apps |
| --- | --- | --- | --- |
| [`settings/`](settings/SPEC.md) | The App tab: theme, language; each app adds its own rows | `lfd_settings` | all four |
| [`ui/`](ui/SPEC.md) | Small widgets: draggable bottom sheet, loading pulse, turnable card | `lfd_ui` | all four |
| [`sounds/`](sounds/SPEC.md) | The right and wrong sounds when an answer is checked | `lfd_sounds` | Talivo, Encyclopia |
| [`feedback/`](feedback/SPEC.md) | "Send feedback" in every app, one endpoint at learnfromdata.ai | `lfd-feedback`, `lfd_feedback` | all four, the website |
| [`legal/`](legal/SPEC.md) | Privacy, terms, community, account and data deletion; texts in `website/src/legal/<app>/` | `lfd_legal` | all four |
| [`notifications/`](notifications/SPEC.md) | Push (tokens, sending, taps), the in-app inbox and its bell | `lfd-notifications`, `lfd_notifications` | Talivo, Mesozoica |
| [`social/`](social/SPEC.md) | Friend requests, friends, blocking | `lfd-social`, `lfd_social` | Talivo, Mesozoica |
| [`moderation/`](moderation/SPEC.md) | Reports on content and users, the review queue | `lfd-moderation`, `lfd_moderation` | Talivo |
| [`premium/`](premium/SPEC.md) | Store subscriptions, who has premium | `lfd-premium`, `lfd_premium` | Talivo |
| [`billing/`](billing/SPEC.md) | Stripe for the web apps: Checkout, Portal, webhook | `lfd-billing` | Accounting, Code Analysis (switched off) |

## Starting a new app

In the layout below ([App layout](#app-layout)). The order that gives a working, shippable app with the least code of its own:

1. **API** (FastAPI, SQLModel, Alembic, Postgres on Railway): `lfd-errors` first; `lfd-api`'s `Database`, `add_error_handlers`, `add_health_routes`, the migrations and testing helpers; then `lfd-account` (its `/auth/firebase` router, `AppTokens` and `UserAuth`, `account_router`), and `RateLimit` from `lfd-api` with the app's JWT as key (`bearer_user`).
2. **Jobs and settings**: `lfd-jobs` (queue table, worker service, `crons.yaml`) and `lfd-config` with `min_app_version()` and the app's own limits; migrations create `lfd_jobs`, `lfd_cron_settings`, `lfd_config`, `lfd_config_history`.
3. **Admin**: `lfd-admin` mounted at `/admin/lfd` with `config=`, `jobs=`, `scheduled=`; the nginx route and `apps.tsx` entry ([admin SPEC](admin/SPEC.md#adding-an-app)).
4. **AI and files**, when needed: `lfd-llm` (from env, with `LLM_DAILY_LIMIT_USD` and `LLM_USER_DAILY_LIMIT_USD`, `add_limit_handler(app)`), `lfd-media` (R2 bucket), `lfd-images`.
5. **Phone** (Flutter): one `ApiClient` from `lfd_api` with `lfd_account`'s `AppSession` (token, renewal, session expired), its `SignInView` and `AccountSettingsSheet`; then `lfd_errors`, `lfd_app_update`, `lfd_settings`, `lfd_feedback`, `lfd_legal`.
6. **List it** in `apps.json` at the learnfromdata root, then `python3 scripts/sync_apps.py`: App Monitoring, Code Analysis, the admin, the site's app strip, staging media and the Shared latest check all read it.
7. **Ship**: CI from `ci/` (`app-backend.yml`, `app-flutter.yml`), releases from `deploy/` (`make release`); legal texts on the website.

## App layout

Every new app takes this shape, so the shared CI, `deploy`, `check_hotspots.py` and `apps.json` find everything by the same names. It is Mesozoica's and Encyclopia's layout, grouped by feature:

```
<app>/
  backend/                    FastAPI, SQLModel, Alembic; Railway services api, worker and cron (root backend)
    app/
      main.py                 the API: lfd-api bootstrap, routers, lfd packages wired in
      core/                   settings, database, security, the app's lfd wiring
      features/<feature>/     api.py (routes), models/, schemas/, application/ (what it does), public.py (what other features may use)
      workers/                the lfd-jobs worker loop
      crons/                  crons.yaml and the scheduled jobs
      model_registry.py       every table, for Alembic
    alembic/  tests/  requirements.txt  requirements-dev.txt  Dockerfile
  flutter/
    lib/
      main.dart  app.dart
      core/                   the lfd_api client and session, config, theme
      features/<feature>/     screens, widgets, and a controller (a ChangeNotifier, read with provider)
    test/
  store/                      store listing and release notes
  docs/
  hotspot_allowlist.json      big files that may only shrink (ci/SPEC.md, "File sizes")
  .railway/                   railway.ts: the Railway services as code (staging from development, production from main),
                              applied with railway config plan / apply; package.json pins the railway SDK
  Makefile  AGENTS.md  README.md
  .github/workflows/          backend.yml, flutter.yml, release.yml, shared-latest.yml
```

The apps already running keep their names: renaming a folder means new Railway root directories, CI paths, Makefile and deploy settings, for no change in what the app does. Inside the folders, new code follows the layout: a new backend feature goes in `features/<feature>/`, a new Flutter screen gets a provider controller.

| App | Backend | Flutter | Backend grouped by | Railway config | Flutter state |
| --- | --- | --- | --- | --- | --- |
| Talivo | `api/` | `app/` | kind (`models/`, `services/`, `schemas/`) | `api/railway*.toml` | provider |
| Mesozoica | `backend/` | `flutter/` | feature (plus older `models/`) | `backend/railway*.toml` | provider (plus older `controllers/`, `screens/`) |
| Encyclopia | `backend/` | `flutter/` | feature | `deploy/railway-*.toml` | provider |
| Cycle Travels | `backend/` | `frontend/` | kind | `backend/railway*.toml` | `setState` and plain `ChangeNotifier`s, no provider yet |

## Not shared

- Backups: Railway's own volume backups, a weekly schedule on every app's Postgres (Backups tab of the database service; kept about 4 weeks). Set it when a new app's database is created.
- Mesozoica's game config: a large document with its own release flow, not admin settings.
- Prompts, content and each app's own admin pages: they are the app.

## Next

1. The shared Flutter packages that call the API (moderation, social, notifications) take functions today; they could take an `lfd_api` client instead.
2. Cycle Travels' uploads (four multipart requests) still go out on their own, outside `lfd_api`.
