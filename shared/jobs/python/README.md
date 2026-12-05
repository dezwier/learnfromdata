# lfd-jobs (Python)

Scheduled jobs (`crons.yaml` + a runner that catches up missed runs), run history in the app's
database, and the worker loop for queue workers. See [../SPEC.md](../SPEC.md) for the setup.

## Install

Pin a commit of this repo (Railway images have no git, so use the archive URL):

```
lfd-jobs[sql] @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/jobs/python
```

`[sql]` adds the `lfd_job_runs` run log and the Postgres lock (SQLAlchemy 2).

## Test

```bash
pip install -e '.[sql]' pytest && pytest
```
