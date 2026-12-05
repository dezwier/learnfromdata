# Background jobs spec

How the apps (Talivo, Mesozoica, Encyclopia, Cycle Travels, and any new one) run work that must
not slow down the app: LLM batches, image generation, imports, syncs, notifications. The shared
code is [`lfd-jobs`](python/) (Python).

## Rule: the API only enqueues

A request never waits for heavy work. The API writes a job (a row in the `lfd_jobs` table, in the
app's own Postgres) and returns its id; a separate Railway service does the work. Users poll the
job or get a push when it is done. So a batch of 500 LLM calls never makes the app slow for anyone.
No Redis: the database the app already has is the queue, so a job survives restarts and can be
added in the same transaction as the data it belongs to.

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

One table per app, `lfd_jobs` (`lfd_jobs.queue`), created in a migration:
`jobs_table(MetaData()).create(op.get_bind(), checkfirst=True)`.

```python
from lfd_jobs.queue import JobFailed, JobQueue, run_queue_worker

jobs = JobQueue(engine)                      # lease 15 min, retry delay 30 s (doubling)

# API: enqueue and return the id; the app polls GET …/jobs/{id} (jobs.get(id).as_dict())
job_id = jobs.enqueue("image", {"concept_id": 7}, priority=10, max_attempts=2)
jobs.enqueue("quiz_top_up", {"catalog_id": 3}, dedupe_key="quiz:3")   # one active job per key
jobs.enqueue("prefill", {"run_id": r}, queue="admin")                   # a second queue

# worker service: python -m app.workers
run_queue_worker(jobs, {"image": run_image, "quiz_top_up": run_quiz}, queues=["default"], threads=4)
```

- A job goes `pending` → `processing` → `completed` | `failed`, with `result` (JSON) and `error`.
  Status, timestamps and attempts are on the row: polling reads one row by id.
- Workers claim the highest-priority, oldest due job with `SELECT … FOR UPDATE SKIP LOCKED`, so
  any number of threads and replicas never take the same job. A claim holds a lease
  (`locked_until`); long jobs call `jobs.extend(id)`. A worker that dies leaves the lease to expire:
  the job is retried, or failed once `max_attempts` is used up.
- A handler gets the `Job` (kind, payload, attempts) and returns the result. An exception fails
  the attempt (retried while attempts remain); `raise JobFailed(msg, result)` fails it for good.
- `enqueue(..., conn=conn)` adds the job in the caller's transaction: no job without its data.
- Housekeeping runs in the worker: expired leases every minute, finished jobs older than 7 days
  every hour. `jobs.counts(queue)` feeds admin and ops pages.
- Threads suit jobs that mostly wait (LLM, HTTP, TTS); scale with Railway replicas beyond that.
  Use a second queue (and worker service) only when one kind of job must never wait behind
  another (Talivo: admin batches vs. users).

Queues with app columns (priority rules, rate limits, watchers) that predate this table run on
the same loop with their own claim step:

```python
from lfd_jobs import Sweep, run_worker

run_worker(
    steps=[run_one_ingest, run_one_sync],     # each: claim and run one job, True if it did
    sweeps=[Sweep(60, recover_stale_jobs)],   # periodic housekeeping
    idle_seconds=5,
)
```

Steps go in priority order; when none had work the worker sleeps `idle_seconds`. Errors are
logged and never stop the worker. On SIGTERM (a deploy) the current job finishes, then the
worker stops, so a deploy never cuts a job in half. New on-demand work goes on `lfd_jobs`; move
an app's own queue table onto it when that code is next touched.

## Not shared (yet)

- Each app's older queue tables (Mesozoica's field ensure queue, Encyclopia's ingest jobs,
  Cycle Travels' activity sync): they keep their own claim step on the shared loop until moved.
