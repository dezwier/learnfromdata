# Config spec

Settings an admin changes without a deploy: limits, thresholds, the minimum app version, the
day's AI allowance. Each app declares its settings in code, with defaults; an admin's changes
are kept in the app's database, with their history, and edited on the **Config** page of the
shared admin ([`admin/`](../admin/SPEC.md)). The shared code is [`lfd-config`](python/).

Not for secrets or anything that differs per environment (that stays in env vars), nor for
large documents with their own release flow (Mesozoica's game config).

## Settings

```python
from lfd_config import Config, Setting, min_app_version

config = Config(engine, [
    min_app_version(),                                   # shared: force update (app_update/)
    Setting("daily_limit_free", "Daily generations (free)", "int", default=lambda: settings.daily_limit_free,
            group="Quotas", min=0, max=10_000, description="Cards, regenerations and breakdowns each cost 1."),
    Setting("xp_rewards", "XP rewards", "json", default=default_xp_rewards, group="Progress",
            validate=lambda value: XpRewards.model_validate(value).model_dump()),
])

config.get("daily_limit_free")   # the admin's value, else the default
```

| Field | |
| --- | --- |
| `type` | `int`, `float`, `str`, `bool` or `json`; checked on every change, with `min` / `max` for numbers |
| `default` | a value, or a function (env, other code): read each time, so it follows the env |
| `group` | the heading it is shown under; groups keep the order the settings are declared in |
| `validate(value) -> value` | the app's own check (raise `ValueError`); returns what is stored |
| `display(value) -> value` | what the admin shows (e.g. an unset list of languages shown as all of them) |
| `hidden` | edited elsewhere (Talivo's scheduled jobs, under Ops) |

A bad value is a `ConfigError` (a `ValueError`) naming the setting; nothing is written then.

## Storage

- `lfd_config`: one row per setting an admin changed (`value` as JSON, `updated_at`,
  `updated_by`: the admin's email). Resetting deletes the row.
- `lfd_config_history`: every change and reset (`value` NULL), newest last.
- The app creates both in a migration: `config_tables(MetaData())`, or `config_tables(SQLModel.metadata)`
  for Alembic autogenerate and `create_all` in tests.
- Each process keeps the overrides in memory for `refresh_seconds` (60): a change reaches the
  API, the worker and cron within a minute, without Redis; the process that saved it at once.
  Without the tables (a service that started before the migration) every setting is its default.

## In the admin

`AdminApp(config=config)` gives the app the Config page: `GET /config`, `PATCH /config`
(`{"updates": {key: value | null}}`, a 422 names a refused value) and `GET /config/history`.
Changes are recorded under the admin gateway's email. An app can give a setting its own
editor in [`private/admin`](../../private/admin/) (Talivo's languages, XP and milestones);
every other setting gets a field by its type.

## Install

```
lfd-config @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/config/python
```
