# Analytics spec

How the apps are used: who opens them, who comes back, and what people do. Kept in each app's own
Postgres, shown on the **Analytics** page of the shared admin ([`admin/`](../admin/SPEC.md)). No
outside service, so nothing to add to the privacy policy's list of processors. The shared code is
[`lfd-analytics`](python/) (the table, the endpoint, the figures) and [`lfd_analytics`](flutter/)
(sending events from the app).

## What is recorded

One row per event in `lfd_events`: `who`, `name`, `at` (UTC), `props`, `platform`, `app_version`.

- `who`: the signed-in user's id; before sign-in, `i:<install id>`, a random id the app keeps on
  the device. The two are not linked: someone who signs in on their first day counts once as an
  install and once as a user that day.
- `name`: lower case, digits and `_`, at most 48 (`app_open`, `lesson_done`, `premium_viewed`).
  `app_open` is sent by the package itself; each app adds **five to ten** of its own, best from
  the server where the step already lands (`track`), else from the phone: the steps
  that matter (finished the first lesson, created a card, shared, opened premium), not every tap.
- `props`: a few small values (strings, numbers, true/false), at most 1000 bytes. Never names,
  emails, free text or anything a person typed.
- Events are deleted with the account (`forget`); they are kept as long as the account is.

## The figures (admin)

| | |
| --- | --- |
| Active people | per UTC day over 30, 90 or 365 days; today, the last 7 and the last 30 days; stickiness (today ÷ 30 days). Optionally signed-in people only |
| Coming back | weekly cohorts: people by the week they were first seen (Monday to Sunday, UTC), and the share active again in each week after, for 8 weeks |
| Users | per period (today by the hour, 7 to 365 days by the day): active people and the signed-in ones, and the signed-in people of the period with their days, events and latest event (`activity`, `people`) |
| Events | each event of the last 7 or 30 days: people, times, and people in the period before |

## In the app's API

```python
from lfd_analytics import Analytics, analytics_tables, events_router

analytics = Analytics(engine)                       # tables: analytics_tables(SQLModel.metadata) for Alembic
api_router.include_router(events_router(analytics, user_id=optional_user_id))

analytics.track(user.id, "purchase_verified", {"product": "premium_year"})   # from the server; never raises on a database error
analytics.forget(user.id)                           # in the app's account deletion
AdminApp(..., analytics=analytics)                  # the Analytics page
```

`user_id` is a FastAPI dependency that gives the signed-in user's id from the app's token, or
None when there is no token (it must not answer 401: events before sign-in are welcome). The
migration creates `lfd_events` with its three indexes (`at`; `who, at`; `name, at`).

`POST /analytics/events` takes `{events: [{name, at?, props?}], install_id, platform,
app_version}`, at most 50 events, and answers `{saved}`; 422 names a bad event, and then none is
saved. A timestamp in the future or more than 7 days old is replaced by the time it arrived.
Give the path its own request limit (`Rule("/api/v1/analytics/events", 60)`, [api/](../api/SPEC.md)).

## In the app (Flutter)

```dart
import 'package:lfd_analytics/lfd_analytics.dart';

final analytics = LfdAnalytics(send: (body) => api.post('/analytics/events', body: body));
await analytics.start();                   // after the ApiClient exists; records app_open
analytics.track('lesson_done', {'level': 3});
```

- `app_open` at start, and again when the app returns after 30 minutes or more away.
- Events wait in memory and go out every 30 seconds, at 20 waiting, and when the app goes to the
  background; a failed send keeps them for the next try (200 at most). Nothing shows in the app.
- Off in debug builds (`enabled: kReleaseMode` by default), so testing doesn't count as use.
- The app version comes from the package info unless the app passes `appVersion`.

## Install

```
lfd-analytics @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/analytics/python
```

```yaml
lfd_analytics:
  git: {url: https://github.com/dezwier/learnfromdata.git, path: shared/analytics/flutter, ref: <commit>}
```

## Status

Every app sends `app_open` from the phone; its own events come from the API.

| App | Its events |
| --- | --- |
| Talivo | `signed_up`, `lesson_done`, `card_created`, `topic_shared`, `subscription_registered`; `premium_viewed` from the phone |
| Mesozoica | `signed_up`, `site_discovered`, `site_identified`, `tool_session_started`, `assistant_asked` |
| Encyclopia | `signed_up`, `topic_opened`, `topic_expanded`, `content_requested`, `review_answered`, `quiz_rated` |
| Cycle Travels | `signed_up`, `rides_uploaded`, `route_planned`, `route_uploaded`, `account_connected`, `story_created` |
