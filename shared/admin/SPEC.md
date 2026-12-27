# Admin spec

One admin for every studio app, at `private.learnfromdata.ai/admin/<app>/`, behind the site's
Google login, for `PRIVATE_ADMINS` only (`private/README.md`). It is its own app (a card on the
homepage, shown only to admins), apart from App Monitoring (usage and cost, `/monitoring/`). The UI is
[`private/admin`](../../private/admin/), the API side is [`lfd-admin`](python/) (Python), which
each app's API mounts.

## Tabs

Every app has the same tabs, by what you come to do, each a list of views in its sidebar: the
shared views first, then the app's own (`OWN` in `private/admin/src/apps.tsx`; the tabs in
`src/sections.ts`). Status, Resources and Costs draw the platform service's data (`private/platform`, the
same as App Monitoring), which nginx serves to admins at `/admin/_platform/`
(`src/shared/platform/`).

The **hub** is the public part: Monitoring (Status, Resources) and Costs, for every app and for
"All apps", at `learnfromdata.ai/hub/<app>/` (`/hub/all/`), from the platform's public answers. It
is its own build (`src/hub/`, `vite.hub.config.ts`) holding nothing else of the admin. App
Monitoring (`/monitoring/`) still shows the same and goes once the hub has replaced it. The address names the view (`/admin/<app>/app/<view>`), and a tab opens on
the view last open in it. Old addresses (`ops`, `report`, `learn`) open where those pages went.

| Tab | Shared views | Talivo's own |
| --- | --- | --- |
| Analytics: how the app is used, read only | Users (below, "Analytics") | Learning, Reading |
| Monitoring: is everything running smoothly | Status (deploys, health, repo, releases, stores), Resources (Railway CPU, memory, volume, egress), Jobs (below, "Ops": queue, failed jobs, own figures) | |
| Config: decisions | Settings ("Config"), Crons ("Ops": the scheduled jobs), Users ("Users") | Cards, Guides, Reports, Shop |
| Costs: what the app costs | Hosting (Railway, Google Cloud), Storage (Cloudflare R2), AI models (OpenAI, Google AI) | |

## Users

- Users over 30, 90 or 365 days: the total (default) or sign-ups per day.
- The users: search on email and name, sort (newest, email, id), 50 per page. Columns: id, name,
  email, created, admin, premium (when the app has premium), then the app's own columns.
- Make someone admin or take it away; delete an account (the app's own deletion, the same as
  "Delete account" in the app). Never your own admin rights or your own account.

## Ops

- The job queue (`lfd_jobs`) per kind: pending, running, completed, failed, cancelled; the latest
  20 failed jobs with their error.
- Each scheduled job (`crons.yaml`), one compact row: on/off, its schedule in words (UTC), its runs
  of the last week and its last run. When the app keeps admin settings for its jobs
  (`cron_defaults` + `cron_settings`), the switch saves at once and a row opens into an editor:
  the schedule (with presets) and the job's params as typed fields; a list param the app gives
  choices for (`param_options`, Talivo: topics and languages of its prefills) is a dropdown of
  checkboxes, none checked meaning null ("all"). "Custom" marks a job that differs from
  `crons.yaml`, and Reset returns it there. Otherwise the list is read-only.
- A run is a small bar; hovering it shows when it ran, how long it took and its summary, one line
  each. The summary's tab-separated lines are a table, the first of them its header (Talivo's
  prefills: made and failed per topic and language or pair, with the model).
- The app's own figures, if it has any (Talivo: database pool, latency, what to scale).

An app without a queue or scheduled jobs shows that instead of an error.

## Config

The app's settings ([`config/`](../config/SPEC.md)), by group: each with its current value, a
**Custom** mark when an admin changed it, Reset, and who changed it last; one Save for every
change on the page; the latest changes underneath. Fields follow the setting's type (number,
text, on/off, JSON); an app can give a setting its own editor. An app without settings says so.

## Analytics

How the app is used ([`analytics/`](../analytics/SPEC.md)), on the Users view:

- **Users**, over one period (today by the hour; the last 7, 30, 90 or 365 days by the day, UTC): a
  figure and a line each for all users (accounts so far), active people and the signed-in ones
  (with analytics; before sign-in an install counts as a person), new users, and the app's own
  (`user_activity`; Talivo: cards learned, lessons, exercises). A figure switches its line on or
  off; people per day are on the left axis, counts on the right. Stickiness (today ÷ 30 days) sits
  beside them.
- **The users in it**, 25 per page: whoever had an event, joined, or did something the app counts
  in that period, with when they were last active, their days and events, and the app's own
  figures; every column sorts.
- Weekly cohorts and the share that comes back each week after; each event of the last 7 or 30
  days against the period before. An app that doesn't record events says so.

An API without `users/overview` (an older `lfd-admin`) gets the page as it was: users over time
and active people per day.

## In the app's API

```python
from lfd_admin import AdminApp, admin_router

api_router.include_router(admin_router(AdminApp(
    session=get_session,
    user_model=User,                         # id (int or UUID), email, and the two fields below
    created_field="created_at",              # when the user joined (a datetime or a date)
    admin_field="is_admin",                  # None: the app has no admin flag (no Admin toggle)
    name_fields=("full_name", "username"),   # shown as the name (first set), searched
    delete_user=delete_user_account,         # (session, user_id), commits
    gateway_key=settings.admin_gateway_key,
    gateway_user_email=settings.admin_gateway_user_email,
    premium_ids=get_subscriber_user_ids,     # optional: (session, ids) -> ids with premium
    user_columns=lambda s, users: {u.id: {"Language": u.lang} for u in users},  # optional
    user_activity=activity,                  # optional: (session, start, end, bucket) -> {label: [(user_id, bucket(column), n)]}
    jobs=JobQueue(engine),                   # optional
    scheduled=lambda: load_jobs(CRONS_YAML), # optional
    runs=SqlRunLog(engine),                  # optional: anything with recent(limit=...)
    cron_defaults=lambda: load_jobs(CRONS_YAML),  # optional, with cron_settings: editable jobs
    cron_settings=SqlCronSettings(engine),   # lfd_jobs.settings, or the app's own overlay/put/delete
    ops_figures=lambda: [{"label": "DB pool", "value": "3/20", "hint": None}],  # optional
    config=config,                           # optional: its lfd_config.Config, for the Config page
    analytics=analytics,                     # optional: its lfd_analytics.Analytics, for the Analytics page
)), prefix="/admin/lfd")
```

Only the admin gateway gets in: requests must carry `X-Admin-Gateway-Key` equal to the API's
`ADMIN_GATEWAY_KEY`. nginx adds the key after the site's login; the browser never has it. Without
a key set, the admin endpoints refuse everything. The API acts as `ADMIN_GATEWAY_USER_EMAIL` when
the app has an account for it (refused if that account is not an admin), so nobody removes their
own admin rights or deletes their own account; without such an account the key alone is enough.

With editable jobs, the scheduler loads them the same way, so a change applies at the next tick:
`load_jobs(CRONS_YAML, overlay=SqlCronSettings(engine).overlay)`.

| Endpoint | |
| --- | --- |
| `GET users?search&sort&dir&skip&limit` | `{items: [{id, name, email, created_at, is_admin, is_premium, columns}], total, columns}` |
| `GET users/over-time?days=30\|90\|365` | `{buckets: [{date, count}], before}`, every day; `before`: users who joined earlier |
| `GET users/overview?period=today\|7\|30\|90\|365` | `{period, unit: hour\|day, labels, series: [{key, label, hint, axis: people\|count, total, data}], stickiness, has_analytics}`; `data` has a value per label; `total` is the period's (different people, not the sum, for `active` and `signed_in`; accounts so far for `users`) |
| `GET users/active?period&sort&dir&skip&limit` | `{items: [{id, name, email, created_at, is_premium, new, last_active, events, active_days, activity: {label: n}}], total, labels, has_analytics}`; `sort`: `last_active`, `created_at`, `events` or a label; `last_active` is a moment, or only a day when the app's own figures are all that is known |
| `PATCH users/{id}` `{is_admin}` | the user |
| `DELETE users/{id}` | 204 |
| `GET ops` | `{queue, failed, scheduled, figures, editable}`; `queue` and `scheduled` are null when the app has none; each scheduled job has `params`, `default` (as in `crons.yaml`), `custom` and `options` (`{param: [{value, label}]}`) |
| `PUT ops/scheduled/{id}` `{enabled, schedule, params}` | saves the job's settings (the defaults again: removes them); 422 for a schedule that is not five valid cron fields |
| `DELETE ops/scheduled/{id}` | 204, back to `crons.yaml` |
| `GET config` | `{items: [{key, label, type, group, description, value, default, custom, updated_at, updated_by, min, max}]}`; 404 when the app has no `config` |
| `PATCH config` `{updates: {key: value \| null}}` | the items again; `null` resets one; 422 names a refused value, and nothing is saved |
| `GET config/history?key&limit` | `{items: [{key, label, value, changed_at, changed_by}]}`, newest first |
| `GET analytics/active?days=30\|90\|365&signed_in` | `{buckets: [{date, users}], dau, wau, mau, stickiness}`; 404 when the app has no `analytics` |
| `GET analytics/retention?weeks=2..26` | `{cohorts: [{week, size, shares, complete}]}` |
| `GET analytics/events?days=7\|30` | `{days, items: [{name, count, users, prev_count, prev_users}]}` |

## Adding an app

1. Its API: `lfd-admin` in `requirements.txt`, the router as above, `ADMIN_GATEWAY_KEY` and
   `ADMIN_GATEWAY_USER_EMAIL` on its Railway API service.
2. `website/nginx.conf` and `website/start.sh`: its `/admin/<app>/api/` route with its API's
   upstream and gateway key (`<APP>_ADMIN_UPSTREAM`, `<APP>_ADMIN_GATEWAY_KEY` on
   `learnfromdata-web`), plus a client key if its API wants one (Talivo).
3. `apps.json` at the repo root: the app with its `admin` line, then `python3 scripts/sync_apps.py`. The
   admin and the site's strip read it from there; the Apps list check fails while step 2 is missing.
   Views and setting editors of its own (`configEditors`) go in `OWN` in `private/admin/src/apps.tsx`.

| App | Status |
| --- | --- |
| Talivo | Users, Ops (jobs editable, `lfd_cron_settings`; its own Prefill panel with live logs, `lfd_job_logs`), Config (quotas, Leitner bins, languages, exercise flows, XP and milestones, with their own editors), and its own Learning, Reading (Analytics) and Cards, Guides, Reports, Shop (Config) |
| Mesozoica, Encyclopia | Users, Ops (jobs editable, `lfd_cron_settings`), Config (minimum app version, AI allowance per user) |
| Cycle Travels | Users (UUID ids, joined from `joined_since`, no admin flag), Ops (job queue; no scheduled jobs), Config (minimum app version) |
