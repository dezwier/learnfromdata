# Admin spec

One admin for every studio app, at `private.learnfromdata.ai/admin/<app>/`, behind the site's
Google login (`private/README.md`). Every app gets the same **Users** and **Ops** pages; an app
can add its own pages next to them. The UI is [`private/admin`](../../private/admin/), the API
side is [`lfd-admin`](python/) (Python), which each app's API mounts.

## Users

- Users over 30, 90 or 365 days: the total (default) or sign-ups per day.
- The users: search on email and name, sort (newest, email, id), 50 per page. Columns: id, name,
  email, created, admin, premium (when the app has premium), then the app's own columns.
- Make someone admin or take it away; delete an account (the app's own deletion, the same as
  "Delete account" in the app). Never your own admin rights or your own account.

## Ops

- The job queue (`lfd_jobs`) per kind: pending, running, completed, failed, cancelled; the latest
  20 failed jobs with their error.
- Each scheduled job (`crons.yaml`): schedule, enabled, its last run, and its runs of the last week.
- The app's own figures, if it has any (Talivo: database pool, latency, what to scale).

An app without a queue or scheduled jobs shows that instead of an error.

## In the app's API

```python
from lfd_admin import AdminApp, admin_router

api_router.include_router(admin_router(AdminApp(
    session=get_session,
    user_model=User,                         # id, email, created_at, is_admin
    name_fields=("full_name", "username"),   # shown as the name (first set), searched
    delete_user=delete_user_account,         # (session, user_id), commits
    gateway_key=settings.admin_gateway_key,
    gateway_user_email=settings.admin_gateway_user_email,
    premium_ids=get_subscriber_user_ids,     # optional: (session, ids) -> ids with premium
    user_columns=lambda s, users: {u.id: {"Language": u.lang} for u in users},  # optional
    jobs=JobQueue(engine),                   # optional
    scheduled=lambda: load_jobs(CRONS_YAML), # optional
    runs=SqlRunLog(engine),                  # optional: anything with recent(limit=...)
    ops_figures=lambda: [{"label": "DB pool", "value": "3/20", "hint": None}],  # optional
)), prefix="/admin/lfd")
```

Only the admin gateway gets in: requests must carry `X-Admin-Gateway-Key` equal to the API's
`ADMIN_GATEWAY_KEY`, and act as the admin `ADMIN_GATEWAY_USER_EMAIL` (that user must be admin).
nginx adds the key after the site's login; the browser never has it. Without a key set, the
admin endpoints refuse everything.

| Endpoint | |
| --- | --- |
| `GET users?search&sort&dir&skip&limit` | `{items: [{id, name, email, created_at, is_admin, is_premium, columns}], total, columns}` |
| `GET users/over-time?days=30\|90\|365` | `{buckets: [{date, count}], before}`, every day; `before`: users who joined earlier |
| `PATCH users/{id}` `{is_admin}` | the user |
| `DELETE users/{id}` | 204 |
| `GET ops` | `{queue, failed, scheduled, figures}`; `queue` and `scheduled` are null when the app has none |

## Adding an app

1. Its API: `lfd-admin` in `requirements.txt`, the router as above, `ADMIN_GATEWAY_KEY` and
   `ADMIN_GATEWAY_USER_EMAIL` on its Railway API service.
2. `website/nginx.conf` and `website/start.sh`: its `/admin/<app>/(api|assets)/` route with its
   API's upstream, client key and gateway key (as Talivo's).
3. `private/admin/src/apps.ts`: its API prefix and any pages of its own; `live: true` in
   `website/src/lib/private.ts`.

| App | Status |
| --- | --- |
| Talivo | Users, Ops, and its own Cards, Learn, Guides, Report, Config |
| Mesozoica, Encyclopia, Cycle Travels | Not yet |
