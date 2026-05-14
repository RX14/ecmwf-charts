"""ProductConfig + Office, plus pure scheduling helpers.

ProductConfig describes one data stream: which model, which steps, when
it's released, and how to download it.

``Office`` is each met office's runtime entrypoint — lazy downloader
client, scheduler HEAD client, per-office Ingester, schedulers in a
nested TaskGroup. Per-office subclasses override class-level
``downloader_*`` / ``scheduler_*`` knobs where they need to diverge;
future schedulers (DWD's ``alda.log``) can override ``run()`` wholesale
while keeping the ``http`` plumbing.

Concrete ProductConfig instances and Office singletons live in their
per-office modules (``ecmwf.py``, ``dwd.py``, ``meteofrance.py``);
``offices.py`` aggregates them.
"""

import asyncio
import os
from dataclasses import dataclass
from datetime import datetime, timedelta

import httpx
from httpx_retries import Retry, RetryTransport

from ecmwf_charts.source import Source
from ecmwf_charts.store import Store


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
    source: Source   # the Source protocol from source.py
    analysis_steps: list[int] = ()  # steps to store as analysis (empty = no analysis)

    def steps_for(self, hour: int) -> list[int]:
        if isinstance(self.steps, dict):
            return self.steps[hour]
        return self.steps

    def release_minutes_for(self, hour: int) -> int:
        if isinstance(self.earliest_release_minutes, dict):
            return self.earliest_release_minutes[hour]
        return self.earliest_release_minutes


# Shared defaults that have proven to work across all three offices so far.
# Per-office subclasses override only what genuinely differs (e.g. ECMWF's
# tighter downloader pool and shorter scheduler keepalive).
_DEFAULT_DOWNLOADER_RETRY = Retry(
    total=5, backoff_factor=15, max_backoff_wait=600,
    status_forcelist=frozenset([429, 500, 502, 503, 504]),
)
_DEFAULT_DOWNLOADER_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=10.0, pool=600.0)
_DEFAULT_SCHEDULER_TIMEOUT = httpx.Timeout(10.0)


class Office:
    """Canonical Office implementation — lazy downloader client + the
    default detect-poll Scheduler topology.

    Subclasses set ``name`` and override the ``downloader_*`` /
    ``scheduler_*`` class attributes where they need different pool
    shapes. Sources reference their office via ``source._office`` set
    at construction; the downloader Client is built on first read of
    ``self.http`` (typically by a worker thread calling
    ``Source.download``) and torn down by ``run()`` on exit.
    """

    name: str = ""

    downloader_limits: httpx.Limits = httpx.Limits(max_connections=4)
    downloader_retry: Retry = _DEFAULT_DOWNLOADER_RETRY
    downloader_timeout: httpx.Timeout = _DEFAULT_DOWNLOADER_TIMEOUT
    scheduler_limits: httpx.Limits = httpx.Limits(max_connections=1, keepalive_expiry=5.0)
    scheduler_timeout: httpx.Timeout = _DEFAULT_SCHEDULER_TIMEOUT

    def __init__(self):
        self._http: httpx.Client | None = None
        self.products: list[ProductConfig] = []

    @property
    def http(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(
                transport=RetryTransport(
                    transport=httpx.HTTPTransport(limits=self.downloader_limits),
                    retry=self.downloader_retry,
                ),
                timeout=self.downloader_timeout,
            )
        return self._http

    async def run(self, store: Store) -> None:
        # Lazy imports — Ingester/Scheduler pull in reader.py which imports
        # back into offices.py; deferring keeps module-import acyclic.
        from ecmwf_charts.ingester import Ingester
        from ecmwf_charts.scheduler import Scheduler

        async_http = httpx.AsyncClient(
            limits=self.scheduler_limits, timeout=self.scheduler_timeout,
        )
        ingester = Ingester(
            store, max_workers=int(os.environ.get("ECMWF_WORKERS", "4")),
        )
        ingester.start()
        try:
            async with asyncio.TaskGroup() as tg:
                for product in self.products:
                    scheduler = Scheduler(store, ingester, product, http=async_http)
                    tg.create_task(scheduler.run())
        finally:
            ingester.stop()
            if self._http is not None:
                self._http.close()
                self._http = None
            await async_http.aclose()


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
