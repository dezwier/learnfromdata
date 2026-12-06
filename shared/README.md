# Shared across apps

Features the apps (Talivo, Mesozoica, Encyclopia, Cycle Travels) have in common, and whether they are shared yet. When an app moves onto shared code, delete the app's own version of it.

| # | Feature | Apps that have it | Shared as | Status |
| --- | --- | --- | --- | --- |
| 1 | Sign-in, account management, deletion | all | [`account/`](account/): spec, `lfd_account` (Flutter), `lfd-account` (Python, with the `POST /auth/firebase` router) | Done in all four apps |
| 2 | LLM usage: provider calls, retries, tokens and cost per user, limits | Talivo, Mesozoica, Encyclopia | [`llm/`](llm/): spec and `lfd-llm` (Python), charts in `private/platform` | Done: all three on `lfd-llm` (OpenAI only, one key); usage per call in each app's database, charted in the Admin next to Railway |
| 3 | App settings: theme, language (the App tab) | all | [`settings/`](settings/): spec and `lfd_settings` (Flutter) | Done in all four apps; each keeps its own extra rows |
| 4 | Force update (`min_app_version`) | all | [`app_update/`](app_update/): spec and `lfd_app_update` (Flutter) | Done in all four apps |
| 5 | Notifications: push (device tokens, sending, taps) and the in-app inbox (bell, unread badge, mark read) | Talivo, Mesozoica | [`notifications/`](notifications/): spec, `lfd_notifications` (Flutter), `lfd-notifications` (Python) | Done in both apps; each keeps its messages, item layout and preferences |
| 6 | User content moderation: reports on content and users, admin review queue | Talivo | [`moderation/`](moderation/): spec, `lfd_moderation` (Flutter report sheet), `lfd-moderation` (Python) | Done in Talivo; a new app gets reporting from here |
| 7 | Crash reporting (Sentry) | all | [`errors/`](errors/): spec, `lfd_errors` (Flutter), `lfd-errors` (Python); free plan, errors only | Done in all four apps (an `-api` and a `-flutter` Sentry project each) |
| 8 | Admin behind the learnfromdata.ai login | Talivo, Mesozoica | — | Write down as a pattern |
| 9 | Media storage (R2) | Talivo, Mesozoica, Cycle Travels, Encyclopia | [`media/`](media/): spec and `lfd-media` (Python); one R2 bucket per app | Done in all four apps (old volumes and the Railway bucket kept until confirmed; public domains wait on the learnfromdata.ai zone) |
| 10 | Release: phone builds, and `make release` to the App Store and Google Play through CI | all | [`deploy/`](deploy/): one script, `make phone\|ios\|android\|release` in every repo | Builds done in all four apps; CI release in Talivo |
| 11 | Premium: store subscriptions, who has premium | Talivo | [`premium/`](premium/): spec, `lfd_premium` (Flutter), `lfd-premium` (Python) | Done in Talivo; a new app gets premium from here |
| 12 | Background jobs: scheduled jobs, job queue in Postgres (no Redis), worker loop, Railway worker and cron services | all | [`jobs/`](jobs/): spec and `lfd-jobs` (Python) | Scheduled jobs in Talivo, Mesozoica and Encyclopia; worker loop in Mesozoica, Encyclopia and Cycle Travels. Shared queue (`lfd_jobs`, 0.3.1) in all four: Talivo (off ARQ/Redis), Encyclopia (generation jobs), Cycle Travels (syncs, uploads, webhooks), Mesozoica (field ensure and survey); no app keeps job state in its own tables |
| 13 | Friends and social: friend requests, friends, blocking | Talivo, Mesozoica | [`social/`](social/): spec, `lfd_social` (Flutter), `lfd-social` (Python) | Done |
| 14 | AI image generation on top of `lfd-llm` and `lfd-media` | Mesozoica, Encyclopia | [`images/`](images/): spec and `lfd-images` (Python): generate with retries, shape to the app's sizes | Done in both apps; prompts stay in each app |
| 15 | Admin-edited config with versions | Mesozoica (game config), Talivo (platform config) | — | To do |
| 16 | Feedback: the contact forms and "Send feedback" in every app, one endpoint at learnfromdata.ai | all, and the website | [`feedback/`](feedback/): spec, `lfd_feedback` (Flutter sheet), `lfd-feedback` (Python, served by `private-platform`) | Done |
| 17 | Legal pages: privacy, terms, community, account and data deletion | all | [`legal/`](legal/): spec, `lfd_legal` (Flutter); texts in `website/src/legal/<app>/` | Done in all four apps |
| 18 | CI: lint, tests on Postgres, Flutter analyze and tests on every push | all | [`ci/`](ci/): spec, lint baseline, reusable workflows `app-backend.yml` and `app-flutter.yml` | Done in all four apps |
| 19 | Billing for the web apps: Stripe Checkout, Customer Portal, webhook, who has paid | Accounting, Code Analysis | [`billing/`](billing/): spec and `lfd-billing` (Python) | Built in both, switched off (everything free) |

Not shared until a second app needs it: analytics.

Suggested order: 8, then 15.
