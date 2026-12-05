"""The always-on worker loop: drain queues, run periodic sweeps, stop cleanly on deploys.

    run_worker(
        steps=[claim_and_run_one_ingest, claim_and_run_one_sync],  # each returns True if it did work
        sweeps=[Sweep(60, enqueue_stale_checks)],                    # every 60 s
        heartbeat=beat,                                               # optional, every loop
        idle_seconds=5,
    )

Each loop: heartbeat, due sweeps, then the steps in order. The first step that did work
ends the loop, so earlier steps have priority. When no step did work, the worker sleeps
`idle_seconds`. An exception in a step or sweep is logged and the worker sleeps, never
exits. SIGTERM / SIGINT (a Railway deploy or restart) let the current job finish, then stop.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from dataclasses import dataclass
from typing import Callable, Sequence

logger = logging.getLogger("lfd_jobs.worker")


@dataclass
class Sweep:
    every_seconds: float
    run: Callable[[], object]
    name: str = ""
    last: float = 0.0


def _install_stop(stop: threading.Event) -> None:
    def handler(signum, _frame):
        logger.info("signal %s: finishing the current job, then stopping", signum)
        stop.set()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)


def run_worker(
    steps: Sequence[Callable[[], bool]],
    *,
    sweeps: Sequence[Sweep] = (),
    heartbeat: Callable[[], object] | None = None,
    idle_seconds: float = 5.0,
    name: str = "worker",
    stop: threading.Event | None = None,
    max_loops: int | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    stop = stop or threading.Event()
    if max_loops is None:
        _install_stop(stop)
    logger.info("%s started", name)
    loops = 0
    while not stop.is_set() and (max_loops is None or loops < max_loops):
        loops += 1
        busy = False
        try:
            if heartbeat is not None:
                heartbeat()
            now = clock()
            for sweep in sweeps:
                if now - sweep.last >= sweep.every_seconds:
                    sweep.last = now
                    sweep.run()
            for step in steps:
                if step():
                    busy = True
                    break
        except Exception:
            logger.exception("%s loop error", name)
            busy = False
        if not busy:
            stop.wait(idle_seconds)
    logger.info("%s stopped", name)
