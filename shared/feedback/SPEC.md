# Feedback spec

How people send the studio a message: the contact forms on learnfromdata.ai and the "Send feedback" row in every app's App tab. Everything goes to one endpoint, mailed with one key. The shared code is [`lfd_feedback`](flutter/) for Flutter (the send sheet) and [`lfd-feedback`](python/) for the endpoint.

## Endpoint

`POST https://learnfromdata.ai/api/feedback` (nginx sends it to the `private-platform` service, which mounts `lfd_feedback.router()`).

| Field | |
| --- | --- |
| `email` | Required; the mail's Reply-To, so answering goes straight to the sender |
| `message` | Required, at most 4000 characters |
| `source` | Which app or page: `talivo`, `learnfromdata.ai/mesozoica`, ... The mail subject is "<App> feedback" |
| `app_version`, `platform` | Optional; the apps fill them in (`1.4.0+12`, `ios`) |
| `honeypot` | Must stay empty (a form field people never see); filled means a bot: answered `ok`, not sent |

Answers `{ok: true}`; 422 bad input, 429 more than 5 messages in 10 minutes from one client, 503 when mail is not set up or the provider fails. Any origin may post (CORS), for web builds of the apps.

Mail goes through Resend (`FEEDBACK_RESEND_API_KEY`), or SMTP (`FEEDBACK_SMTP_HOST`, `_PORT`, `_USERNAME`, `_PASSWORD`, `_USE_TLS`) without it, from `FEEDBACK_FROM_EMAIL` to `FEEDBACK_TO_EMAIL`. These live on `private-platform` only.

## App

Each App tab has a row "Feedback" whose button opens the sheet:

```dart
showFeedbackSheet(context, source: 'mesozoica', email: signedInEmail);
```

The sheet asks for an email (prefilled when signed in) and a message, adds the app version and platform, and shows a thank-you on success. Texts are English by default; a translated app passes `FeedbackStrings`. The row itself is the app's own `SettingsFormStyles.settingsRow` (lfd_settings), next to Appearance.

## Status

| Where | Uses |
| --- | --- |
| learnfromdata.ai contact pages (Talivo, Mesozoica) | Still Talivo's `POST /api/v1/feedback` until the `FEEDBACK_*` variables are on `private-platform`; then `/api/feedback` |
| Talivo, Mesozoica, Encyclopia, Cycle Travels | `lfd_feedback` sheet in the App tab |
