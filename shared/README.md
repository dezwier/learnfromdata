# Shared across apps

Features the apps (Talivo, Mesozoica, Encyclopia, Cycle Travels) have in common, and whether they are shared yet. When an app moves onto shared code, delete the app's own version of it.

| # | Feature | Apps that have it | Shared as | Status |
| --- | --- | --- | --- | --- |
| 1 | Sign-in, account management, deletion | all | [`account/`](account/): spec, `lfd_account` (Flutter), `lfd-account` (Python, with the `POST /auth/firebase` router) | Done in all four apps |
| 2 | LLM usage: provider calls, retries, tokens and cost per user, limits | Talivo, Mesozoica, Encyclopia | [`llm/`](llm/): spec and `lfd-llm` (Python), charts in `private/platform` | Done: all three on `lfd-llm` (OpenAI only, one key); usage per call in each app's database, charted in the Admin next to Railway |
| 3 | App settings: theme, language (the App tab) | all | [`settings/`](settings/): spec and `lfd_settings` (Flutter) | Done in all four apps; each keeps its own extra rows |
| 4 | Force update (`min_app_version`) | all | [`app_update/`](app_update/): spec and `lfd_app_update` (Flutter) | Done in all four apps |
| 5 | Push notifications: device tokens, sending, taps | Talivo, Mesozoica | [`push/`](push/): spec, `lfd_push` (Flutter), `lfd-push` (Python) | Done in both apps; each keeps its messages and preferences |
| 6 | Feedback and content reports | Talivo, Mesozoica, Encyclopia | — | To do |
| 7 | Crash reporting (Sentry) | all | [`errors/`](errors/): spec, `lfd_errors` (Flutter), `lfd-errors` (Python); free plan, errors only | Done in all four apps (an `-api` and a `-flutter` Sentry project each) |
| 8 | Admin behind the learnfromdata.ai login | Talivo, Mesozoica | — | Write down as a pattern |
| 9 | Media storage (R2) | Talivo, Mesozoica, Cycle Travels, Encyclopia | [`media/`](media/): spec and `lfd-media` (Python); one R2 bucket per app | Done in all four apps (old volumes and the Railway bucket kept until confirmed; public domains wait on the learnfromdata.ai zone) |
| 10 | Release builds: phone, TestFlight, Google Play | all | [`release/`](release/): one script, `make phone\|ios\|android` in every repo | Done in all four apps |
| 11 | Premium: store subscriptions, who has premium | Talivo | [`premium/`](premium/): spec, `lfd_premium` (Flutter), `lfd-premium` (Python) | Done in Talivo; a new app gets premium from here |

Not shared until a second app needs it: analytics.

Suggested order: 6, then 9.
