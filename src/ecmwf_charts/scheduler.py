"""Scheduler — detects new ECMWF forecast runs and dispatches download jobs.

One Scheduler instance per model. Runs a loop:

  1. On startup, find the latest run whose release time is in the past.
  2. Create it (INSERT OR IGNORE) and iterate steps.
  3. For each step: if already in the store, skip. HEAD-check each
     member type independently, submit downloads for what's available.
  4. Steps that are missing get backburned and retried after the main
     sweep with fixed-interval polling until the deadline.
  5. Once all steps are submitted or the deadline is exceeded, advance
     to the next scheduled run.

Detect and chase strategies differ by model:
  - AIFS: release time is unpredictable. Detect polls at a slow fixed
    interval (300s). Chase polls each step immediately with 30s backoff.
  - IFS: release time is predictable. Detect polls at 30s around the
    expected time. Chase is the same — poll immediately, 30s backoff.

Pure scheduling functions (no I/O) are module-level for easy testing.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable

import httpx

from ecmwf_charts.downloader import GribRef
from ecmwf_charts.ingester import DownloadJob, Ingester
from ecmwf_charts.store import MemberType, Run, Store

log = logging.getLogger(__name__)


# -- ProductConfig --

@dataclass
class ProductConfig:
    name: str    # display name for logging
    model: str   # ECMWF model name in URLs
    params: list[str]
    steps: list[int] | dict[int, list[int]]  # plain list or keyed by run hour
    run_hours: list[int]
    earliest_release_minutes: int | dict[int, int]  # init time → sleep until this, then start polling
    initial_detect_interval_seconds: int  # starting interval, doubles until detect_interval_seconds
    detect_interval_seconds: int          # max polling interval during detect phase
    stream: str | dict[int, str]
    member_types: list[str]

    def steps_for(self, hour: int) -> list[int]:
        if isinstance(self.steps, dict):
            return self.steps[hour]
        return self.steps

    def stream_for(self, hour: int) -> str:
        if isinstance(self.stream, dict):
            return self.stream[hour]
        return self.stream

    def release_minutes_for(self, hour: int) -> int:
        if isinstance(self.earliest_release_minutes, dict):
            return self.earliest_release_minutes[hour]
        return self.earliest_release_minutes


AIFS_ENS = ProductConfig(
    name="aifs-ens",
    model="aifs-ens",
    params=["2t", "2d", "10u", "10v", "tp", "tcc"],
    steps=list(range(0, 366, 6)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=330,       # 5h30m
    initial_detect_interval_seconds=300, # flat 5 min — data arrives unpredictably
    detect_interval_seconds=300,
    stream="enfo",
    member_types=["cf", "pf"],
)

_IFS_STEPS_LONG = list(range(0, 147, 3)) + list(range(150, 366, 6))
_IFS_STEPS_SHORT = list(range(0, 147, 3))

IFS_ENS = ProductConfig(
    name="ifs-ens",
    model="ifs",
    params=["2t", "2d", "10u", "10v", "tp", "tcc"],
    steps={0: _IFS_STEPS_LONG, 6: _IFS_STEPS_SHORT,
           12: _IFS_STEPS_LONG, 18: _IFS_STEPS_SHORT},
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 454, 6: 424, 12: 454, 18: 424},
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    stream="enfo",
    member_types=["ef"],
)

IFS_SINGLE = ProductConfig(
    name="ifs-single",
    model="ifs",
    params=["2t", "2d", "10u", "10v", "tp", "tcc"],
    steps={0: _IFS_STEPS_LONG, 6: _IFS_STEPS_SHORT,
           12: _IFS_STEPS_LONG, 18: _IFS_STEPS_SHORT},
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 454, 6: 387, 12: 454, 18: 387},
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    stream={0: "oper", 6: "scda", 12: "oper", 18: "scda"},
    member_types=["fc"],
)

AIFS_SINGLE = ProductConfig(
    name="aifs-single",
    model="aifs-single",
    params=["2t", "2d", "10u", "10v", "tp", "tcc"],
    steps=list(range(0, 366, 6)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=300,       # 5h
    initial_detect_interval_seconds=300, # flat 5 min — data arrives unpredictably
    detect_interval_seconds=300,
    stream="oper",
    member_types=["fc"],
)


# -- Pure scheduling functions --

def startup_init_time(now: datetime, config: ProductConfig) -> datetime:
    """Latest init time whose earliest release time is in the past.

    Checks today and yesterday to handle runs whose release time
    crosses midnight (e.g. 18z run releases at 00:40 next day).
    """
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


def build_url(
    config: ProductConfig, init_time: datetime, step: int, url_type: str,
) -> str:
    """Construct the ECMWF data URL for a GRIB file."""
    return GribRef(
        model=config.model, stream=config.stream_for(init_time.hour),
        init_time=init_time, step=step, member_type=url_type,
    ).url


# -- Scheduler --

CHASE_RETRY_SECONDS = 30

def _default_clock() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Scheduler:
    def __init__(
        self,
        store: Store,
        ingester: Ingester,
        config: ProductConfig,
        http: httpx.AsyncClient,
        clock: Callable[[], datetime] = _default_clock,
    ):
        self.store = store
        self.ingester = ingester
        self.config = config
        self._http = http
        self.clock = clock

    async def run(self):
        stop = asyncio.Event()
        init_time = startup_init_time(self.clock(), self.config)

        while True:
            try:
                await self._process_run(init_time, stop)
            except Exception:
                log.exception("[%s] Unexpected error processing %s run",
                              self.config.name, init_time.strftime("%Y-%m-%d %Hz"))

            # Always advance to next scheduled run
            init_time = next_scheduled(init_time, self.config.run_hours)

    async def _process_run(self, init_time: datetime, stop: asyncio.Event):
        run = Run(model=self.config.model, init_time=init_time)
        dl = deadline_for(init_time, self.config)
        earliest = init_time + timedelta(minutes=self.config.release_minutes_for(init_time.hour))

        # Sleep until earliest possible release
        if not await self._sleep_until(earliest, stop):
            return

        # Detect + chase
        log.info("[%s] Detecting %s run", self.config.name, init_time.strftime("%Y-%m-%d %Hz"))
        self.store.create_run(run)

        if await self._detect(run, dl, stop):
            log.info("[%s] Chasing %s run", self.config.name, init_time.strftime("%Y-%m-%d %Hz"))
            await self._chase(run, dl, stop)

    # -- I/O helpers --

    async def _sleep_until(self, when: datetime, stop: asyncio.Event) -> bool:
        """Returns False if stop was set."""
        delay = (when - self.clock()).total_seconds()
        if delay <= 0:
            return True
        log.info("[%s] Sleeping %.0fm", self.config.name, delay / 60)
        try:
            await asyncio.wait_for(stop.wait(), timeout=delay)
            return False
        except asyncio.TimeoutError:
            return True

    async def _head(self, url: str) -> int:
        try:
            return (await self._http.head(url)).status_code
        except httpx.HTTPError as e:
            log.warning("[%s] HEAD failed: %s", self.config.name, e)
            return 0

    def _step_already_downloaded(self, run: Run, step: int) -> bool:
        for mt_name in self.config.member_types:
            if not self.store.get_grib_files(run, steps=[step], member_type=MemberType(mt_name)):
                return False
        return True

    async def _check_and_submit_step(self, run: Run, step: int) -> bool:
        """HEAD-check each member type, submit available ones.

        Returns True if all types were submitted or already downloaded.
        """
        existing_types = {
            f.member_type.value
            for f in self.store.get_grib_files(run, steps=[step])
        }
        all_handled = True
        for mt_name in self.config.member_types:
            if mt_name in existing_types:
                continue
            ref = GribRef(
                model=self.config.model, stream=self.config.stream_for(run.init_time.hour),
                init_time=run.init_time, step=step, member_type=mt_name,
            )
            status = await self._head(ref.url)
            if status == 200:
                log.debug("[%s] Submitting step %d %s", self.config.name, step, mt_name)
                self.ingester.submit(DownloadJob(
                    run=run,
                    step=step,
                    member_type=MemberType(mt_name),
                    params=self.config.params,
                    ref=ref,
                ))
            else:
                log.info("[%s] Step %d %s not ready (%d)", self.config.name, step, mt_name, status)
                all_handled = False
        return all_handled

    # -- Detect --

    async def _detect(self, run: Run, dl: datetime, stop: asyncio.Event) -> bool:
        """Poll for step 0 with exponential backoff until found or deadline."""
        url = build_url(self.config, run.init_time, step=0, url_type=self.config.member_types[0])
        interval = self.config.initial_detect_interval_seconds

        while not stop.is_set() and self.clock() < dl:
            status = await self._head(url)
            if status == 200:
                log.info("[%s] Detected step 0", self.config.name)
                return True
            log.info("[%s] Polling step 0: %d", self.config.name, status)

            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                return False
            except asyncio.TimeoutError:
                pass
            interval = min(interval * 2, self.config.detect_interval_seconds)

        log.warning("[%s] Gave up detecting %s", self.config.name, run.init_time)
        return False

    # -- Chase --

    async def _chase(self, run: Run, dl: datetime, stop: asyncio.Event):
        backburner: list[int] = []
        steps = self.config.steps_for(run.init_time.hour)

        for i, step in enumerate(steps):
            if stop.is_set() or self.clock() > dl:
                break

            try:
                if self._step_already_downloaded(run, step):
                    log.debug("[%s] Step %d already downloaded, skipping", self.config.name, step)
                    continue

                # HEAD-check each member type, submit what's available
                if await self._check_and_submit_step(run, step):
                    continue  # all types handled

                # Some types missing — check if next step leapfrogged
                if i + 1 < len(steps):
                    next_url = build_url(
                        self.config, run.init_time, steps[i + 1], "cf",
                    )
                    if await self._head(next_url) == 200:
                        log.info("[%s] Step %d partially missing, backburning", self.config.name, step)
                        backburner.append(step)
                        continue

                # Neither current nor next fully available — wait and retry
                complete = False
                for _ in range(6):
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=CHASE_RETRY_SECONDS)
                        break
                    except asyncio.TimeoutError:
                        pass
                    if self.clock() > dl:
                        break
                    if await self._check_and_submit_step(run, step):
                        complete = True
                        break

                if not complete:
                    log.info("[%s] Step %d not fully available after retries, backburning", self.config.name, step)
                    backburner.append(step)

            except Exception:
                log.exception("[%s] Error processing step %d, backburning", self.config.name, step)
                backburner.append(step)

        # Retry backburned steps
        await self._sweep_backburner(run, backburner, dl, stop)

        log.info("[%s] Run %s: all steps submitted", self.config.name, run.init_time)

    async def _sweep_backburner(
        self, run: Run, backburner: list[int], dl: datetime, stop: asyncio.Event,
    ):
        if not backburner:
            return

        log.info("[%s] Retrying %d backburned steps", self.config.name, len(backburner))

        while backburner and not stop.is_set() and self.clock() < dl:
            still_missing = []
            for step in backburner:
                if stop.is_set() or self.clock() > dl:
                    still_missing.append(step)
                    continue
                if self._step_already_downloaded(run, step):
                    continue
                if await self._check_and_submit_step(run, step):
                    log.info("[%s] Backburned step %d now complete", self.config.name, step)
                else:
                    still_missing.append(step)

            backburner = still_missing
            if not backburner:
                break

            try:
                await asyncio.wait_for(stop.wait(), timeout=CHASE_RETRY_SECONDS)
                break
            except asyncio.TimeoutError:
                pass
