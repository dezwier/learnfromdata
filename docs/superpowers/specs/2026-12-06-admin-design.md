# Admin: one admin for every app

## Why

Talivo has a full admin (its own React app and Railway service); Mesozoica has admin endpoints but no screens; Encyclopia and Cycle Travels have nothing. Much of what an admin shows sits on shared modules that every app already has (accounts, jobs). Build those pages once, in one admin, so any app (and the coming app template) gets an admin by switching it on, with no admin service of its own.

## Goals

- One admin UI in learnfromdata, at `private.learnfromdata.ai/admin/<app>/`, behind the existing Google login and switcher.
- Two shared pages in every app: **Users** and **Ops**.
- App-specific pages next to them, in the same admin (Talivo first: Cards, Learn, Guides, Report, Config).
- An app joins with: the `lfd-admin` router in its API, a gateway key, an nginx route, `live: true`.
- Talivo's `admin-web` folder and service go away.

## Non-goals (this version)

- Reports, feedback, notifications, LLM usage as shared pages (later; LLM usage already lives in Usage).
- Mesozoica, Encyclopia, Cycle Travels joining (next step; each only needs the router and keys).
- Talivo's language filters on Users (its languages show as columns instead).

## Anti-goals

- Credentials in the browser: nginx adds the API key and gateway key, as today.
- A Railway service per admin.

## Approaches

1. **Central admin in learnfromdata (picked by the user).** One UI; shared pages call each app's API through the gateway.
2. Shared package each app's own admin is built from. Rejected: one admin service, build and deploy per app.

## Users (every app)

- Users over time (daily sign-ups, 30/90/365 days).
- Table: search (email and the app's name fields), sort, pages of 50. Columns: id, name, email, created, admin, premium (when the app has premium), then the app's own columns.
- A user: make or remove admin; delete (the app's own account deletion, same as in the app). Not yourself.

## Ops (every app)

- "Is the app keeping up?": the job queue per kind: pending, running, failed (from `lfd_jobs`), and the latest failed jobs with their error.
- Scheduled jobs: id, schedule, enabled, last run (when, how long, exit code), runs of the last 7 days.
- The app's own figures, optional (Talivo: database pool, latency, scale hints).

## How it works

### `lfd-admin` (Python, `shared/admin/python`)

`admin_router(AdminApp(...))` returns a FastAPI router the app mounts at `/api/v1/admin/lfd` (its own prefix allowed). The app passes:

- `session`: its session dependency; `user_model`: its User class (needs `id`, `email`, `created_at`, `is_admin`);
- `name_fields` (shown as the name and searched), `user_columns(session, users) -> {id: {label: value}}` (optional), `premium_ids(session, ids)` (optional);
- `delete_user(session, user_id)`;
- `gateway_key`, `gateway_user_email`: only requests with the gateway key get in, acting as that admin;
- `jobs` (a `JobQueue`, optional), `scheduled()` (the app's scheduled jobs, optional), `runs(days)` (recent runs; default `SqlRunLog`), `ops_figures()` (optional).

Endpoints: `GET users`, `GET users/over-time`, `PATCH users/{id}` (`is_admin`), `DELETE users/{id}`, `GET ops`.

### Admin UI (`private/admin`, React + Vite + TypeScript)

- Built inside the website image (no service of its own), served by the website's nginx: assets at `/admin/_app/`, the page at `/admin/<app>/app/` (the existing iframe).
- Reads the app from the URL; calls `/admin/<app>/api/...`, which nginx forwards with that app's keys (as for Talivo today).
- `src/apps.ts`: per app, its admin API prefix and its own pages. `src/shared/` Users and Ops; `src/apps/talivo/` Talivo's pages, moved from `talivo/admin-web`.

### Talivo

Mounts `lfd-admin`; its own `/admin/users*`, `/admin/analytics/users-over-time`, `/admin/analytics/user-dimensions`, `/admin/ops*` endpoints and their tests go. `admin-web/` goes. The `admin-web` Railway service is deleted after the new admin works (asked first).

## Constraints

- The browser never sends credentials to an app API; writes only from the private origin (existing nginx rule).
- Same login and admin list (`PRIVATE_ADMINS`) as today.

## Builder's calls

- Admin UI served by the website's nginx, not a new service.
- Talivo's richer Ops figures kept through `ops_figures()`; its cron runs (Cards prefills) stay on the Cards page.
