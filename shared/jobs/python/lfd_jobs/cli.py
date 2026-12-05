"""Command line for a scheduler:

    python -m app.crons.runner              run every due job (what the Railway cron service does)
    python -m app.crons.runner --job ID     run one job now, whatever its schedule
    python -m app.crons.runner --list       show the jobs, their schedule and whether they are due
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone

from .schedule import Scheduler


def main(scheduler: Scheduler, argv: list[str] | None = None, *, description: str = "Run scheduled jobs") -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--job", metavar="ID", help="run one job now (ignores schedule and enabled)")
    parser.add_argument("--list", action="store_true", help="list jobs and whether they are due now")
    args = parser.parse_args(argv)
    if args.list:
        due = {j.id for j in scheduler.due(datetime.now(timezone.utc))}
        for job in scheduler.jobs():
            state = "due" if job.id in due else ("on" if job.enabled else "off")
            print(f"{job.id:32} {job.schedule:16} {state}")
        return 0
    if args.job:
        return scheduler.run(args.job)
    return scheduler.run_due()
