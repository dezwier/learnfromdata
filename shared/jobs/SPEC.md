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

Overrides, in order: `CRON_CONFIG_PATH` (another YAML, merged by job id), the admin's settings
(the Ops page of the shared admin, `shared/admin/SPEC.md`), and `CRON_<JOB_ID>_ENABLED=1|0` per job.
The admin's settings live in `lfd_cron_settings` (`lfd_jobs.settings.SqlCronSettings`), one row per
job that differs from the YAML; pass `overlay=SqlCronSettings(engine).overlay` to `load_jobs`, and
create the table in a migration: `cron_settings_table(MetaData()).create(op.get_bind(), checkfirst=True)`.
Until it exists the jobs run from the YAML.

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
`runs_table(MetaData()).create(op.get_bind(), checkfirst=True)`. A job may call a function the
scheduler passes as `summary=` to put a short note on its run (counts, language pairs).

## On-demand jobs (`worker`)

One table per app, `lfd_jobs` (`lfd_jobs.queue`), created in a migration:
`jobs_table(MetaData()).create(op.get_bind(), checkfirst=True)`.

**Rule: a job's execution state lives only on its `lfd_jobs` row.** Status, progress, result,
error, attempts, schedule, pause and cancel are never copied into the app's tables. The app's
tables keep only app data (rides imported, sites generated, graph nodes) and find "their" job by
its `subject` (`site:12`, `profile:7:strava`, `node:<id>`) or keep its id. So there is one truth
for "is this still running?", and a status can never disagree with itself.

```python
from lfd_jobs.queue import Cancelled, Job, JobFailed, JobQueue, Retry, run_queue_worker

jobs = JobQueue(engine)                      # lease 15 min, retry delay 30 s (doubling), keep 7 days

# API: enqueue and return the id; the app polls jobs.get(id).as_dict() or jobs.latest(subject)
job_id = jobs.enqueue(
    "survey", {"site_id": 12},
    subject="site:12", owner=str(user_id),   # what it is about, who asked
    dedupe_key="survey:12",                  # one active job per key
    priority=10, max_attempts=2,
    conn=session,                            # optional: same transaction as the app's own write
)
jobs.find(owner=str(user_id), statuses=["pending", "running"])   # "my jobs"
jobs.cancel(job_id)                          # force=True: end a running job now (stuck worker)

# worker service: python -m app.workers
def run_survey(job: Job) -> dict:
    jobs.progress(job, {"stage": "digging", "fraction": 0.5})      # renews the lease
    if jobs.cancel_requested(job):
        raise Cancelled()
    if rate_limited:
        raise Retry("Strava limit", at=reset_time)                 # pause, no attempt used
    if bad_input:
        raise JobFailed("No such site", code="NOT_FOUND")          # fail now, no retry
    return {"fossils": 4}                                          # completed, with this result

run_queue_worker(jobs, {"survey": run_survey}, threads=4, limits={"survey": 2})
```

- Statuses: `pending` → `running` → `completed` | `failed` | `cancelled`. A row holds `progress`
  and `result` (JSON), `error` and `error_code`, `attempts`, `run_after`, `cancel_requested`.
- Claims take the highest-priority, oldest due job with `SELECT … FOR UPDATE SKIP LOCKED`: any
  number of threads and replicas never share a job. `limits` caps running jobs per kind across
  all workers.
- A claim holds a lease and a `lease_token`. Progress, completion and failure only apply while the
  token matches, so a worker that lost its job (lease expired, job retried elsewhere) cannot
  overwrite it. Expired leases are swept every minute: retried, or failed (`WORKER_LOST`) once
  attempts are used up, or cancelled when a cancel was asked.
- Any other exception from a handler fails the attempt; it is retried while attempts remain.
- `dedupe_key`: enqueueing a key that has an active job returns that job, raising its priority
  and moving its start earlier when the new request asks for that (a user waking a paused sync).
- Finished jobs are deleted after `keep_days`. `jobs.counts(by_kind=True)` feeds ops pages.
- A live log for an admin page: `JobLog(engine)` (`lfd_jobs.logs`, table `lfd_job_logs`, created
  in a migration like the others): the handler calls `log.append(job.id, line)`, the page polls
  `log.read(job_id, cursor)` for the lines after its cursor. Lines are kept 7 days (`log.purge`
  as a worker `Sweep`). A log is output, not state: status stays on the job (Talivo's admin
  prefills: one `admin_prefill` job per run, its settings in the payload).
- Threads suit jobs that mostly wait (LLM, HTTP, TTS); scale with Railway replicas beyond that.
  Use a second queue (and worker service) only when one kind of job must never wait behind
  another (Talivo: admin batches vs. users).

In the apps (all four use `lfd_jobs`):

| App | Kinds and subjects |
| --- | --- |
| Talivo | lemma, image, audio, practice jobs; `concept:`, `lemma:`, `catalog:`; a second `admin` queue |
| Encyclopia | `expand_neighborhood`, `expand_content`, `generate_image`, `generate_pack_image`; `node:<id>` |
| Cycle Travels | `sync` and `ingest` on `profile:<id>:<provider>`, `webhook` on `strava:<athlete>` |
| Mesozoica | `field_ensure` on `cell:<key>`, `field_survey` on `site:<id>` (capped at 2 running each) |

- What a job produced that the app must remember goes in the app's own table, not only on the
  job, because finished jobs are purged (Mesozoica: `site.survey_fossil_count`).
- An app whose API exposes whole-number job ids passes `job_id` from its own sequence
  (Mesozoica: `field_job_id_seq`); otherwise ids are UUID strings.
- The app keeps its own status words at its API when its clients expect them (Encyclopia:
  queued/succeeded, Mesozoica: done); map them from the job's status, don't store them.
- Resumable work keeps its cursor in the payload and saves it with `progress(payload=…)` at each
  checkpoint (Cycle Travels syncs); a paused job is `cancelled`, and resuming starts a new job
  from its cursor.

The loop under it is also usable alone, for work that is not a queue (a poller, a sweep):

```python
from lfd_jobs import Sweep, run_worker

run_worker(steps=[do_one_thing], sweeps=[Sweep(60, housekeeping)], idle_seconds=5)
```

Steps go in priority order; when none had work the worker sleeps `idle_seconds`. Errors are
logged and never stop the worker. On SIGTERM (a deploy) the worker takes no new job and stops
once the current one finishes. Railway kills the old container a few seconds after SIGTERM, so a
job longer than that is cut: its lease runs out and the sweep retries or fails it. A long job
therefore keeps a short lease that its progress renews (never a lease as long as the job), and
stops between steps when the worker's `stop` event is set (pass your own `stop` to
`run_queue_worker` and check it), ending as failed or retried rather than looking still running.
