# CI spec

The same checks in every app, defined once here. Each app has two short workflow files that call the shared ones in [`.github/workflows/`](../../.github/workflows/) (GitHub only runs reusable workflows from there). A change to a shared workflow applies to all apps on their next run.

## What runs

| Workflow | Steps |
| --- | --- |
| [`app-backend.yml`](../../.github/workflows/app-backend.yml) | ruff with [`ruff.toml`](ruff.toml), install, the app's own checks, pytest on Postgres 16 |
| [`app-flutter.yml`](../../.github/workflows/app-flutter.yml) | `flutter pub get`, `flutter analyze --no-fatal-infos` (warnings fail), the app's own checks, the tests |

Both cancel a run when a newer push to the same branch starts one. pip and pub caches are kept between runs.

## In each app

`.github/workflows/backend.yml` and `.github/workflows/flutter.yml`, each running only when its own folder changes:

```yaml
name: Backend
on:
  push:
    branches: [main]
    paths: ["backend/**", ".github/workflows/backend.yml"]
  pull_request:
    paths: ["backend/**", ".github/workflows/backend.yml"]
  workflow_dispatch:
jobs:
  backend:
    uses: dezwier/learnfromdata/.github/workflows/app-backend.yml@main
    with:
      directory: backend
```

| Input | Backend | Flutter |
| --- | --- | --- |
| `directory` | the backend folder | the Flutter app folder |
| `python-version` | what the app runs on Railway (default 3.11) | |
| `install` | if `requirements.txt` + `requirements-dev.txt`, or `pip install -e .[dev]`, is not enough | |
| `setup` | | files the build expects before `pub get` |
| `checks` | the app's own guardrails, before the tests | same |
| `pytest-args` / `test-command` | default `tests/` / `flutter test` | |

| App | Backend | Flutter | Own checks |
| --- | --- | --- | --- |
| Talivo | `api`, coverage at least 46% | `app`, plus the integration smoke test | route contracts, file-size budget (hotspots), Flutter layering; the admin web has its own workflow |
| Mesozoica | `backend`, with the RAG package | `flutter` (also when the game config changes) | architecture boundaries |
| Encyclopia | `backend`, Python 3.12 | `flutter` | |
| Cycle Travels | `backend` | `frontend` | |

## Database in tests

CI gives the backend tests Postgres 16, the database the apps run on:

- `TEST_DATABASE_URL`: an empty database `test`. Each app's `tests/conftest.py` uses it when set, and its local default otherwise (SQLite, or local Postgres for Encyclopia).
- `TEST_MIGRATIONS_DATABASE_URL`: a second empty database, `test_migrations`, for tests that run the Alembic migrations from scratch.

## Lint

[`ruff.toml`](ruff.toml): pyflakes, pycodestyle and import order, no line length. Unused imports are not checked: the apps re-export through `public.py` facades and alias modules, which ruff can't tell from dead imports. Locally, from a backend folder:

```sh
ruff check --config ../../learnfromdata/shared/ci/ruff.toml .   # --fix sorts imports
```

## Deploys

Railway's production environment deploys the `production` branch, not `main`; `make promote` moves it to a commit of `main` whose CI passed ([`shared/deploy`](../deploy/README.md#backend)).
