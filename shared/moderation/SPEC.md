# User content moderation spec

How users report content and other users, and how an admin works through the reports. The shared code is [`lfd_moderation`](flutter/) for Flutter (the report sheet) and [`lfd-moderation`](python/) for the FastAPI backends. Each app decides what can be reported (its targets) and what happens after a report, such as blocking.

## What users can report

A report is about one **target**: a `target_type` the app registers and a `target_id`. Every app gets `user` (another user) from `user_target(User)`. Others are the app's own, e.g. Talivo's `card` (a concept).

| Field | |
| --- | --- |
| `reason_code` | `spam`, `harassment_or_abuse`, `incorrect_or_misleading`, `copyright_or_ip`, `duplicate_or_low_quality`, `other` |
| `reason_text` | Optional details |
| Screenshot | Optional image. Stored as PNG at full size (scaled down only past 8192 px), EXIF orientation applied, in the app's media store under `report-screenshots/`. Never shown to anyone but the reporter and admins. |
| `owned_by_user_id` | Who is responsible for the target, from the target's `owner` function (a card's last editor, the reported user). |

Rules:

- One open report per user and target: while it is `new` or `in_review`, a second one is refused (409).
- A user cannot report themselves.
- The reporter can withdraw a report while it is still `new`; its screenshot is deleted with it.
- Statuses: `new`, `in_review`, `resolved`, `dismissed`. Admins also set a `priority`; the queue shows the highest priority first, then the oldest.
- Account deletion removes reports by, about, or owned by the user (`reports.delete_for_user` in the deletion transaction), and their screenshots once that transaction commits (a rollback keeps them). The store needs `delete(key)`; one without it keeps the files and logs a warning.

## Backend

Table `content_report`, owned by the app (model and migration): `id`, `target_type`, `target_id`, `reported_by_user_id`, `owned_by_user_id`, `reason_code`, `reason_text`, `status` (default `new`), `priority`, `created_at` (naive UTC), `image_url` (the screenshot key), plus columns for a target's `extra` fields. No foreign key on `target_id`, so deleting the content keeps the report; the queue then labels it "(deleted)".

```python
from lfd_moderation import Reports, Screenshots, Target, user_target
from lfd_moderation.fastapi import admin_router, user_router

reports = Reports(
    ContentReport,
    [Target("card", owner=card_owner, label=card_terms, extra=("lemma_source_id",)), user_target(User)],
    screenshots=Screenshots(media_store),
)
app.include_router(user_router(reports, current_user=..., get_session=...), prefix="/api/v1/content-reports")
app.include_router(admin_router(reports, admin_user=..., get_session=...), prefix="/api/v1/admin/content-reports")
```

| User routes | |
| --- | --- |
| `GET /me?target_type=&target_id=` | The user's latest report on the target, or `null`: `id`, `target_type`, `target_id`, `status`, `reason_code`, `reason_text`, `created_at`, `has_screenshot` |
| `GET /me/screenshot?report_id=` | Their own screenshot |
| `POST ""` (multipart) | `target_type`, `target_id`, `reason_code`, `reason_text`, file `screenshot`, extra fields. 201 `{id}`; 400, 404 (target missing) or 409 (already open) |
| `DELETE /me?report_id=` | Withdraw while `new`. 204 |

`user_router(aliases=, default_type=)` accepts older field names from released app builds.

| Admin routes | |
| --- | --- |
| `GET ""` | Filters `from`, `to` (YYYY-MM-DD, default the last 90 days), `status`, `reason_code`, `target_type` (each repeatable), `priority_min`, `priority_max`; `skip`, `limit`. Items: the fields above plus `target_label`, `extra`, `priority`, `reported_by_user_id`, `owned_by_user_id` |
| `GET /over-time` | `{buckets: [{date, count}]}` per UTC day, same filters |
| `GET /dimensions` | `reason_codes`, `target_types`, `statuses` for the filter menus |
| `GET /{id}/screenshot` | The screenshot |
| `PATCH /{id}` `{status?, priority?}` | |

## App

```dart
final result = await showReportSheet(
  context,
  api: ReportApi(get: ..., getBytes: ..., postMultipart: ..., delete: ...), // the app's HTTP client
  targetType: 'user',
  targetId: user.id,
  strings: ReportStrings(title: ..., ...), // translations; English by default
  option: 'Also block this user',          // optional checkbox, returned in result.option
);
```

The sheet shows the form, or the user's open report (with a cancel button while `new`) instead of a second form. Unsent input is kept for a day per target, so closing the sheet by accident loses nothing.

## Status

| App | Flutter | Backend | Targets |
| --- | --- | --- | --- |
| Talivo | `lfd_moderation` | `lfd-moderation` | `card`, `user` |
