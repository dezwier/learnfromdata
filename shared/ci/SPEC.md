# CI spec

The same checks in every app, defined once here. Each app has two short workflow files that call the shared ones in [`.github/workflows/`](../../.github/workflows/) (GitHub only runs reusable workflows from there). A change to a shared workflow applies to all apps on their next run.

## What runs

| Workflow | Steps |
| --- | --- |
| [`app-backend.yml`](../../.github/workflows/app-backend.yml) | file sizes (Python), ruff with [`ruff.toml`](ruff.toml), install, the app's own checks, pytest on Postgres 16 |
| [`app-flutter.yml`](../../.github/workflows/app-flutter.yml) | file sizes (Dart), `flutter pub get`, `flutter analyze --no-fatal-infos` (warnings fail), the app's own checks, the tests |

Both cancel a run when a newer one starts for the same branch (a nightly run's Shared latest jobs have their own group). With `shared-ref` set, they first move every learnfromdata pin to that commit (Shared latest, below). The backend's installed packages are kept between runs and Install is skipped until the Python version, the install command or a requirements/pyproject file changes; the pub cache is kept too. The test Postgres runs without fsync. Tests start from emptied tables (`lfd_api.testing.clear_database`), not ones dropped and made again: rebuilding ~50 tables before each test was most of a suite's time.

## In each app

`.github/workflows/backend.yml` and `.github/workflows/flutter.yml`, run by `nightly.yml` (below), on pull requests that change their folder, and by hand. Not on every push: GitHub bills each job in a private repo by the minute, and the sessions run the tests before they push.

```yaml
name: Backend
on:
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
| Talivo | `api`, coverage at least 46% | `app`, plus the integration smoke test | route contracts, Flutter layering; the admin web has its own workflow |
| Mesozoica | `backend`, with the RAG package | `flutter` (also when the game config changes) | architecture boundaries |
| Encyclopia | `backend`, Python 3.12 | `flutter` | |
| Cycle Travels | `backend` | `frontend` | |

## Nightly: the app's CI, and Shared latest

`nightly.yml`, in each app, runs at 04:23 UTC on `development` (the default branch). Its first job, [`app-nightly-plan.yml`](../../.github/workflows/app-nightly-plan.yml), decides what runs, so a night with nothing new costs one minute:

- **Backend / Flutter**: the app's own `backend.yml` and `flutter.yml`, unless the exact contents of what their tests depend on (`backend-paths`, `flutter-paths`: the folders and files their old push filters named) already passed. On success, `app-backend.yml` / `app-flutter.yml` remember that key (`tested-key`, a GitHub Actions cache entry).
- **Shared latest**: an app takes every learnfromdata package from one commit, and `make shared` moves it to the newest, so a change to `shared/` would only meet an app's tests on that move. Shared latest runs them earlier: `backend.yml` and `flutter.yml` with `shared-ref`, learnfromdata's main (or the commit given), which moves every pin to that commit first (`deploy shared <commit>` with `NO_PUB_GET=1`, nothing committed). Skipped when the app is already on that commit, or that commit already passed for this app.

`make promote` (`deploy promote`) starts `nightly.yml` on `development` without Shared latest and waits for it: production only gets a commit whose code passed. Right after a nightly run it has nothing left to test and takes a minute. An older commit than `development`'s head needs a passed nightly run of its own.

[`apps-shared.yml`](../../.github/workflows/apps-shared.yml), here, by hand: starts every app's `nightly.yml` with Shared latest on a learnfromdata commit now, instead of waiting for the night. It needs the secret `APPS_DISPATCH_TOKEN`: a fine-grained token with **Actions: read and write** on the four app repos ([create one](https://github.com/settings/personal-access-tokens/new), then [add it here](https://github.com/dezwier/learnfromdata/settings/secrets/actions/new)).

A red Shared latest means: fix the shared change, or fix the app before `make shared`. Its summary links the commits in between. Each app's two workflow files carry `workflow_call` with the `shared-ref` and `tested-key` inputs so that `nightly.yml` can call them:

```yaml
  workflow_call:
    inputs:
      shared-ref:
        type: string
        default: ""
      tested-key:
        type: string
        default: ""
jobs:
  backend:
    uses: dezwier/learnfromdata/.github/workflows/app-backend.yml@main
    with:
      shared-ref: ${{ inputs.shared-ref }}
      tested-key: ${{ inputs.tested-key }}
      directory: backend
```

| App | Nightly runs |
| --- | --- |
| Talivo | [actions](https://github.com/dezwier/talivo/actions/workflows/nightly.yml) |
| Mesozoica | [actions](https://github.com/dezwier/mesozoica/actions/workflows/nightly.yml) |
| Encyclopia | [actions](https://github.com/dezwier/encyclopia/actions/workflows/nightly.yml) |
| Cycle Travels | [actions](https://github.com/dezwier/cycletravels/actions/workflows/nightly.yml) |

## File sizes

Big files are where changes get slow and risky, so no file may grow past its cap: **Dart 800 lines** a file under the Flutter app's `lib/` (generated code exempt), **Python 600** under the backend's `app/`, and **1200** for a Dart `part` library (the host and its parts together). [`check_hotspots.py`](check_hotspots.py) finds the app's folders by their usual names and runs in both CI jobs (`--only python`, `--only dart`).

Files already past their cap are listed in `hotspot_allowlist.json` at the app's root, at their current size. They may shrink, never grow. Shrinking only warns, also when a file is back under its cap or gone: `make hotspot-baseline` locks the new sizes in and drops those entries, whenever someone runs it. Each app's Makefile has `make hotspot-check` and `make hotspot-baseline` (learnfromdata next to the app, as for `deploy`).

| App | Allowlisted when it started (files, part libraries) |
| --- | --- |
| Talivo | 7, 7 (its own check since 2026, now this one) |
| Mesozoica | 12, 3 |
| Encyclopia | 5, 1 |
| Cycle Travels | 9, 0 |

## Before a push

Most red runs were not the tests but the two checks that take a second: file sizes and import order. [`prepush`](prepush) runs both on what is committed, as CI does (ruff at CI's `RUFF_VERSION`, kept in `~/.cache/lfd-ci`), in under a second:

| | |
| --- | --- |
| `make prepush` | check `HEAD` (a copy of the commit, so uncommitted edits neither hide nor cause a failure) |
| `make lint-fix` | sort imports and fix what ruff can in the backend's working tree; commit the result |
| `make hooks` | install a git `pre-push` hook that checks what is being pushed and stops the push on a failure (`git push --no-verify` pushes anyway). Once per clone; worktrees share it |

The tests stay in CI, and `make promote` only moves a commit whose CI passed. Whoever pushes backend changes (an agent included) runs the backend tests first, as each app's AGENTS.md says.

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
