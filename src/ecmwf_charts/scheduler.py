"""Scheduler — detects new forecast runs and dispatches download jobs.

One Scheduler instance per model. Runs a loop:

  1. On startup, find the latest run whose release time is in the past.
  2. Create it (INSERT OR IGNORE) and get the Source's file list for the run.
  3. Detect: poll the first file until it's available or the deadline passes.
  4. Chase: iterate the file list. For each file, skip if already on disk,
     HEAD-check, submit the download if available, otherwise backburner.
  5. Sweep backburner: periodically retry unavailable files until deadline.
  6. Once all files are submitted or the deadline is exceeded, advance
     to the next scheduled run.

Detect polling differs per model:
  - AIFS: release time is unpredictable. Flat 300s polling interval.
  - IFS: release time is predictable. Starts at 30s, doubles to 300s.

The scheduler is source-agnostic: it iterates the file list the Source
provides, without knowing URLs, params, or member_types.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import httpx

from ecmwf_charts.ingester import DownloadJob, Ingester
from ecmwf_charts.source import DwdSource, EcmwfSource, RemoteFile
from ecmwf_charts.store import Run, Store

log = logging.getLogger(__name__)


# -- ProductConfig --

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

    def steps_for(self, hour: int) -> list[int]:
        if isinstance(self.steps, dict):
            return self.steps[hour]
        return self.steps

    def release_minutes_for(self, hour: int) -> int:
        if isinstance(self.earliest_release_minutes, dict):
            return self.earliest_release_minutes[hour]
        return self.earliest_release_minutes


_ECMWF_PARAMS = ["2t", "2d", "10u", "10v", "tp", "tcc"]


AIFS_ENS = ProductConfig(
    name="aifs-ens",
    model="aifs-ens",
    steps=list(range(0, 366, 6)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=330,       # 5h30m
    initial_detect_interval_seconds=300, # flat 5 min — data arrives unpredictably
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=EcmwfSource(
        model="aifs-ens", stream="enfo",
        member_types=["cf", "pf"], params=_ECMWF_PARAMS,
    ),
)

_IFS_STEPS_LONG = list(range(0, 147, 3)) + list(range(150, 366, 6))
_IFS_STEPS_SHORT = list(range(0, 147, 3))

IFS_ENS = ProductConfig(
    name="ifs-ens",
    model="ifs",
    steps={0: _IFS_STEPS_LONG, 6: _IFS_STEPS_SHORT,
           12: _IFS_STEPS_LONG, 18: _IFS_STEPS_SHORT},
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 454, 6: 424, 12: 454, 18: 424},
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=EcmwfSource(
        model="ifs", stream="enfo",
        member_types=["ef"], params=_ECMWF_PARAMS,
    ),
)

IFS_SINGLE = ProductConfig(
    name="ifs-single",
    model="ifs",
    steps={0: _IFS_STEPS_LONG, 6: _IFS_STEPS_SHORT,
           12: _IFS_STEPS_LONG, 18: _IFS_STEPS_SHORT},
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 454, 6: 387, 12: 454, 18: 387},
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=EcmwfSource(
        model="ifs", stream={0: "oper", 6: "scda", 12: "oper", 18: "scda"},
        member_types=["fc"], params=_ECMWF_PARAMS,
    ),
)

AIFS_SINGLE = ProductConfig(
    name="aifs-single",
    model="aifs-single",
    steps=list(range(0, 366, 6)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=300,       # 5h
    initial_detect_interval_seconds=300, # flat 5 min — data arrives unpredictably
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=EcmwfSource(
        model="aifs-single", stream="oper",
        member_types=["fc"], params=_ECMWF_PARAMS,
    ),
)


_ICON_D2_PARAMS = _ECMWF_PARAMS  # same WMO shortNames; DwdSource translates at URL boundary
_ICON_D2_STEPS = list(range(0, 49))           # hourly, 0–48h
_ICON_D2_RUN_HOURS = [0, 3, 6, 9, 12, 15, 18, 21]

ICON_D2_SINGLE = ProductConfig(
    name="icon-d2-single",
    model="icon-d2",
    steps=_ICON_D2_STEPS,
    run_hours=_ICON_D2_RUN_HOURS,
    earliest_release_minutes=43,         # empirical: step 0 publishes ~44m after init
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,
    source=DwdSource(
        endpoint="icon-d2", member_type="fc", params=_ICON_D2_PARAMS,
    ),
)

ICON_D2_ENS = ProductConfig(
    name="icon-d2-ens",
    model="icon-d2",
    steps=_ICON_D2_STEPS,
    run_hours=_ICON_D2_RUN_HOURS,
    earliest_release_minutes=91,         # empirical: EPS step 0 publishes ~92m after init
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,
    source=DwdSource(
        endpoint="icon-d2-eps", member_type="pf", params=_ICON_D2_PARAMS,
    ),
)


ALL_CONFIGS = [AIFS_ENS, AIFS_SINGLE, IFS_ENS, IFS_SINGLE, ICON_D2_SINGLE, ICON_D2_ENS]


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

        steps = self.config.steps_for(init_time.hour)
        files = self.config.source.files_for_run(init_time, steps)
        if not files:
            return

        log.info("[%s] Detecting %s run", self.config.name, init_time.strftime("%Y-%m-%d %Hz"))
        self.store.create_run(run)

        if await self._detect(files[0].url, dl, stop):
            log.info("[%s] Chasing %s run", self.config.name, init_time.strftime("%Y-%m-%d %Hz"))
            await self._chase(run, files, dl, stop)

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

    # -- Detect --

    async def _detect(self, url: str, dl: datetime, stop: asyncio.Event) -> bool:
        """Poll the first file with exponential backoff until found or deadline."""
        interval = self.config.initial_detect_interval_seconds

        while not stop.is_set() and self.clock() < dl:
            status = await self._head(url)
            if status == 200:
                log.info("[%s] Detected", self.config.name)
                return True
            log.info("[%s] Polling: %d", self.config.name, status)

            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                return False
            except asyncio.TimeoutError:
                pass
            interval = min(interval * 2, self.config.detect_interval_seconds)

        log.warning("[%s] Gave up detecting", self.config.name)
        return False

    # -- Chase --

    async def _chase(
        self, run: Run, files: list[RemoteFile], dl: datetime, stop: asyncio.Event,
    ):
        """Iterate files in source-provided order. For each file, poll HEAD
        up to `config.chase_file_timeout_seconds`; submit on 200, backburn if
        the timeout expires. Files whose HEAD raises are backburned and the
        next file is processed normally.

        The scheduler has no step or domain awareness — it's a sequential
        cursor over a file list, with per-file polling. Dedupe against
        already-downloaded files happens inside the ingester at the write
        boundary (the DB is source of truth, not the filesystem).
        """
        backburner: list[RemoteFile] = []

        for file in files:
            if stop.is_set() or self.clock() > dl:
                break

            if self.store.is_source_registered(file.url):
                log.debug("[%s] Already registered, skipping %s",
                          self.config.name, file.relative_path)
                continue

            file_dl = min(
                self.clock() + timedelta(seconds=self.config.chase_file_timeout_seconds),
                dl,
            )
            submitted = False
            errored = False

            while self.clock() < file_dl and not stop.is_set():
                try:
                    status = await self._head(file.url)
                except Exception:
                    log.exception("[%s] HEAD failed for %s, backburning",
                                  self.config.name, file.relative_path)
                    errored = True
                    break
                if status == 200:
                    log.debug("[%s] Submitting %s",
                              self.config.name, file.relative_path)
                    self.ingester.submit(DownloadJob(
                        run=run, file=file, source=self.config.source,
                    ))
                    submitted = True
                    break
                log.info("[%s] %s not ready (%d)",
                         self.config.name, file.relative_path, status)

                try:
                    await asyncio.wait_for(stop.wait(), timeout=CHASE_RETRY_SECONDS)
                    break  # stop was set
                except asyncio.TimeoutError:
                    pass

            if not submitted and not stop.is_set():
                if not errored:
                    log.info("[%s] %s unavailable after %ds, backburning",
                             self.config.name, file.relative_path,
                             self.config.chase_file_timeout_seconds)
                backburner.append(file)

        await self._sweep_backburner(run, backburner, dl, stop)

        log.info("[%s] Run %s: chase complete", self.config.name, run.init_time)

    async def _sweep_backburner(
        self, run: Run, backburner: list[RemoteFile], dl: datetime, stop: asyncio.Event,
    ):
        if not backburner:
            return

        log.info("[%s] Retrying %d backburned files", self.config.name, len(backburner))

        while backburner and not stop.is_set() and self.clock() < dl:
            still_missing: list[RemoteFile] = []
            for file in backburner:
                if stop.is_set() or self.clock() > dl:
                    still_missing.append(file)
                    continue

                status = await self._head(file.url)
                if status == 200:
                    log.info("[%s] Backburned %s now available",
                             self.config.name, file.relative_path)
                    self.ingester.submit(DownloadJob(
                        run=run, file=file, source=self.config.source,
                    ))
                else:
                    still_missing.append(file)

            backburner = still_missing
            if not backburner:
                break

            try:
                await asyncio.wait_for(stop.wait(), timeout=CHASE_RETRY_SECONDS)
                break
            except asyncio.TimeoutError:
                pass
