# lfd-jobs (Python)

Scheduled jobs (`crons.yaml` + a runner that catches up missed runs), run history in the app's
database, the on-demand job queue (`lfd_jobs` table, no Redis) and the worker loop. See [../SPEC.md](../SPEC.md) for the setup.

## Install

Pin a commit of this repo (Railway images have no git, so use the archive URL):

```
lfd-jobs[sql] @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/jobs/python
```

`[sql]` adds the `lfd_job_runs` run log, the `lfd_jobs` queue and the Postgres lock (SQLAlchemy 2).

## Test

```bash
pip install -e '.[sql]' pytest && pytest
# the queue's concurrency test also runs on Postgres:
LFD_JOBS_TEST_PG=postgresql+psycopg://user@host/db pytest
```
