# Background jobs spec

How the apps (Talivo, Mesozoica, Encyclopia, Cycle Travels, and any new one) run work that must
not slow down the app: LLM batches, image generation, imports, syncs, notifications. The shared
code is [`lfd-jobs`](python/) (Python).

## Rule: the API only enqueues

A request never waits for heavy work. The API writes a job (a row in a queue table, or a Redis
job) and returns its id; a separate Railway service does the work. Users poll the job or get a
push when it is done. So a batch of 500 LLM calls never makes the app slow for anyone.

## Railway services per app

| Service | Start command | Runs | Restart |
| --- | --- | --- | --- |
| `api` | `uvicorn …` (+ migrations) | requests; only enqueues | always |
| `worker` | `python -m app.workers` | on-demand jobs from the queue, all day | `ON_FAILURE` |
| `cron` | `python -m app.crons.runner` | scheduled jobs from `crons.yaml` | `NEVER`, Railway cron `*/15 * * * *` |

All three use the same image and the same variables (`DATABASE_URL`, keys, R2). Migrations run on
the API only. A worker or cron service has no domain. An app with no on-demand jobs has no worker;
an app with no scheduled jobs has no cron service. Add a second worker service (its own queue)
only when one kind of job must never wait behind another (Talivo: admin batches vs. users).

## Scheduled jobs (`cron`)

`app/crons/crons.yaml` lists every job:

```yaml
jobs:
  - id: trophies
    enabled: true
    schedule: "15 0 * * *"   # UTC
    params: {}
```

Overrides, in order: `CRON_CONFIG_PATH` (another YAML, merged by job id), an admin overlay (e.g.
a platform-config row), and `CRON_<JOB_ID>_ENABLED=1|0` per job.

`python -m app.crons.runner` runs every **due** job once: its latest scheduled time is after its
last start and less than a day ago. The Railway tick decides only how soon a job runs, not
whether: a late container start, a daily tick or a missed tick never skips or doubles a run.
Keep the Railway cron at `*/15 * * * *` (as often as the finest schedule). Runs are recorded in
`lfd_job_runs` (30 days), and a Postgres advisory lock lets only one runner work at a time.

`--job ID` runs one job now (also when disabled); `--list` shows what is due.

```python
from lfd_jobs import Scheduler, load_jobs
from lfd_jobs.cli import main
from lfd_jobs.runlog import SqlRunLog, advisory_lock

scheduler = Scheduler(
    lambda: load_jobs(CRONS_YAML, overlay=admin_overlay),   # overlay optional
    {"trophies": lambda params: trophies.run(**params)},    # id -> handler(params) -> exit code
    SqlRunLog(engine),
    lock=lambda: advisory_lock(engine, "myapp-cron"),
)
raise SystemExit(main(scheduler))
```

The app creates the history table in a migration:
`runs_table(MetaData()).create(op.get_bind(), checkfirst=True)`. An app with its own run history
(Talivo's admin page) passes its own `RunLog` instead (`last_started`, `start`, `finish`).

## On-demand jobs (`worker`)

Queues stay in each app's own tables (they carry app columns: priority, rate limits, watchers),
claimed with `SELECT … FOR UPDATE SKIP LOCKED` and a lease, so several workers never take the
same job. The loop around them is shared:

```python
from lfd_jobs import Sweep, run_worker

run_worker(
    steps=[run_one_ingest, run_one_sync],     # each: claim and run one job, True if it did
    sweeps=[Sweep(60, recover_stale_jobs)],   # periodic housekeeping
    heartbeat=beat,                           # optional
    idle_seconds=5,
)
```

Steps go in priority order; when none had work the worker sleeps `idle_seconds`. Errors are
logged and never stop the worker. On SIGTERM (a deploy) the current job finishes, then the
worker stops, so a deploy never cuts a job in half. Scale with Railway replicas, not threads.

## Not shared (yet)

- The queue tables themselves: each app's job has its own columns. Share a generic queue only
  when a new app needs one without special columns.
- Talivo's ARQ/Redis queue: it keeps Redis for its job status polling.
