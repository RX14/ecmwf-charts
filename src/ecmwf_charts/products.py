"""ProductConfig + Office dataclasses, plus pure scheduling helpers.

ProductConfig describes one data stream: which model, which steps, when
it's released, and how to download it. Office bundles a met office's
products with the HTTP pool/retry/timeout settings used by the
downloader and scheduler.

Concrete ProductConfig instances and Office singletons live in their
per-office modules (``ecmwf.py``, ``dwd.py``, ``meteofrance.py``);
``offices.py`` aggregates them. This module only carries the dataclass
definitions and the scheduling functions that operate on a single
ProductConfig without needing the full registry.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import httpx
from httpx_retries import Retry


@dataclass
class ProductConfig:
    name: str    # display name for logging
    model: str   # model identifier (used in the store)
    steps: list[int] | dict[int, list[int]]  # plain list or keyed by run hour
    run_hours: list[int]
    earliest_release_minutes: int | dict[int, int]  # init time → sleep until this, then start polling
    initial_detect_interval_seconds: int  # starting interval, doubles until detect_interval_seconds
    detect_interval_seconds: int          # max polling interval during detect phase
    chase_file_timeout_seconds: int       # per-file polling budget in _chase before backburning
    source: Any   # has .files_for_run(init_time, steps) and .download(http, file, target)
    analysis_steps: list[int] = ()  # steps to store as analysis (empty = no analysis)

    def steps_for(self, hour: int) -> list[int]:
        if isinstance(self.steps, dict):
            return self.steps[hour]
        return self.steps

    def release_minutes_for(self, hour: int) -> int:
        if isinstance(self.earliest_release_minutes, dict):
            return self.earliest_release_minutes[hour]
        return self.earliest_release_minutes


@dataclass
class Office:
    """A met office's products plus the HTTP pool config used to talk to it.

    Office.__init__ is declarative — no httpx.Client construction happens
    at import time. The orchestrator materializes the live runtime later.
    """
    name: str
    products: list[ProductConfig]
    downloader_limits: httpx.Limits
    downloader_retry: Retry
    downloader_timeout: httpx.Timeout
    scheduler_limits: httpx.Limits
    scheduler_timeout: httpx.Timeout


# -- Pure scheduling functions --

def startup_init_time(now: datetime, config: ProductConfig) -> datetime:
    """Latest init time whose earliest release time is in the past."""
    hours = sorted(config.run_hours, reverse=True)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)

    for day in [today, today - timedelta(days=1)]:
        for h in hours:
            init = day.replace(hour=h)
            delay = timedelta(minutes=config.release_minutes_for(h))
            if init + delay <= now:
                return init

    # Nothing released yet — return the next future run
    return next_scheduled(today - timedelta(days=1), config.run_hours)


def next_scheduled(current_init: datetime, run_hours: list[int]) -> datetime:
    """Next run after current_init in the schedule."""
    hours = sorted(run_hours)
    for h in hours:
        if h > current_init.hour:
            return current_init.replace(hour=h, minute=0, second=0, microsecond=0)
    return current_init.replace(
        hour=hours[0], minute=0, second=0, microsecond=0,
    ) + timedelta(days=1)


def deadline_for(init_time: datetime, config: ProductConfig) -> datetime:
    """Next run's earliest release time — the hard deadline for this run."""
    nxt = next_scheduled(init_time, config.run_hours)
    return nxt + timedelta(minutes=config.release_minutes_for(nxt.hour))
