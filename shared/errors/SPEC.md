# Crash reporting spec

How the apps (Talivo, Mesozoica, Encyclopia, Cycle Travels, and any new one) report crashes. The shared code is [`lfd_errors`](flutter/) for Flutter and [`lfd-errors`](python/) for the FastAPI backends. Each app keeps only its Sentry DSN.

## Free, on purpose

Sentry's free Developer plan: 5,000 errors a month for the whole `learnfromdataai` organization, no charges (past the quota Sentry drops events). Keep it that way: no pay-as-you-go budget in Sentry, and only errors are sent. Off, always: performance tracing, profiling, session replay, session tracking, screenshots, user data (`send_default_pii`).

## Where

Two Sentry projects per app in organization `learnfromdataai` (region EU): `<app>-api` (python-fastapi) and `<app>-flutter`: `talivo-`, `mesozoica-`, `encyclopia-`, `cycletravels-`. The API's DSN is the Railway variable `SENTRY_DSN`; the app's is a constant in its `main.dart`.

Off in debug builds, local runs and tests (`ENVIRONMENT` is `development`, `dev`, `local` or `test`), and whenever the DSN is empty.

## App

```dart
await LfdErrors.run(app, dsn: _sentryDsn);
```

instead of `runApp(app)`, last thing in `main()`. The release is the app's package and version (`com.example.app@1.4.0+12`) unless `release:` is given. The DSN is a constant in `main.dart` (a DSN is not a secret: it ships in every app binary). `LfdErrors.capture(error, stack)` for an error the app catches but still wants to see.

## Backend

```python
lfd_errors.init(settings.sentry_dsn, app="mesozoica-api")
```

once at startup, before the FastAPI app is made: unhandled exceptions in requests are reported by Sentry's FastAPI integration. An app with its own catch-all exception handler calls `lfd_errors.capture(exc)` in it. The release is the Railway commit (`RAILWAY_GIT_COMMIT_SHA`) and the environment the service's Railway environment (`RAILWAY_ENVIRONMENT_NAME`: staging or production), so every app calls it the same way and no service sets an environment for Sentry; off Railway it is `ENVIRONMENT`, and off in development and tests. `SENTRY_DSN` is a Railway variable on the API service.
