"""Scheduler — detects new ECMWF forecast runs and dispatches download jobs.

One Scheduler instance per model. Runs a loop:

  1. On startup, find the latest run whose release time is in the past.
  2. Create it (INSERT OR IGNORE) and iterate steps.
  3. For each step: if already in the store, skip. Otherwise wait until
     its predicted release time, HEAD check, and submit downloads.
  4. Steps that are missing past their release time get backburned and
     retried with logarithmic backoff after the main sweep.
  5. Once all steps are downloaded or the deadline (next run's release
     time) is exceeded, mark FAILED if incomplete, and advance to the
     next scheduled run.

Pure scheduling functions (no I/O) are module-level for easy testing.
"""

import asyncio
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable

import httpx

from ecmwf_charts.ingester import DownloadJob, Ingester
from ecmwf_charts.store import MemberType, Run, Status, Store

log = logging.getLogger(__name__)

ECMWF_BASE = "https://data.ecmwf.int/forecasts"


# -- ProductConfig --

@dataclass
class ProductConfig:
    model: str
    params: list[str]
    steps: list[int]
    run_hours: list[int]
    expected_delay_minutes: int   # init time → first step appearing
    step_cadence_seconds: int     # gap between consecutive steps appearing
    stream: str = "enfo"
    member_types: list[str] = field(default_factory=lambda: ["cf", "pf"])


AIFS_ENS = ProductConfig(
    model="aifs-ens",
    params=["2t", "2d", "10u", "10v", "tp", "tcc"],
    steps=list(range(0, 366, 6)),
    run_hours=[0, 6, 12, 18],
    expected_delay_minutes=400,   # 6h40m
    step_cadence_seconds=60,
)


# -- Pure scheduling functions --

def startup_init_time(
    now: datetime, run_hours: list[int], expected_delay_minutes: int,
) -> datetime:
    """Latest init time whose release time (init + delay) is in the past.

    Checks today and yesterday to handle runs whose release time
    crosses midnight (e.g. 18z run releases at 00:40 next day).
    """
    delay = timedelta(minutes=expected_delay_minutes)
    hours = sorted(run_hours, reverse=True)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)

    for day in [today, today - timedelta(days=1)]:
        for h in hours:
            init = day.replace(hour=h)
            if init + delay <= now:
                return init

    # Nothing released yet — return the next future run
    return next_scheduled(today - timedelta(days=1), run_hours)


def next_scheduled(current_init: datetime, run_hours: list[int]) -> datetime:
    """Next run after current_init in the schedule."""
    hours = sorted(run_hours)
    for h in hours:
        if h > current_init.hour:
            return current_init.replace(hour=h, minute=0, second=0, microsecond=0)
    return current_init.replace(
        hour=hours[0], minute=0, second=0, microsecond=0,
    ) + timedelta(days=1)


def deadline_for(
    init_time: datetime, run_hours: list[int], expected_delay_minutes: int,
) -> datetime:
    """Next run's expected release time — the hard deadline for this run."""
    nxt = next_scheduled(init_time, run_hours)
    return nxt + timedelta(minutes=expected_delay_minutes)


def step_release_time(
    release_time: datetime, step_index: int, cadence_seconds: int,
) -> datetime:
    """Predicted time a step becomes available on the server."""
    return release_time + timedelta(seconds=step_index * cadence_seconds)


def build_url(
    config: ProductConfig, init_time: datetime, step: int, url_type: str,
) -> str:
    """Construct the ECMWF data URL for a GRIB file."""
    date = init_time.strftime("%Y%m%d")
    hour = init_time.strftime("%H")
    dt = init_time.strftime("%Y%m%d%H%M%S")
    return (
        f"{ECMWF_BASE}/{date}/{hour}z/{config.model}/0p25/{config.stream}/"
        f"{dt}-{step}h-{config.stream}-{url_type}.grib2"
    )


def log_backoff_interval(base: float, attempt: int) -> float:
    """Logarithmic backoff: base * (1 + ln(attempt))."""
    return base * (1 + math.log(attempt))


# -- Scheduler --

def _default_clock() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Scheduler:
    def __init__(
        self,
        store: Store,
        ingester: Ingester,
        config: ProductConfig,
        clock: Callable[[], datetime] = _default_clock,
    ):
        self.store = store
        self.ingester = ingester
        self.config = config
        self.clock = clock
        self._http = httpx.AsyncClient(timeout=10)

    async def run(self, stop: asyncio.Event):
        init_time = startup_init_time(
            self.clock(), self.config.run_hours, self.config.expected_delay_minutes,
        )

        while not stop.is_set():
            try:
                await self._process_run(init_time, stop)
            except Exception:
                log.exception("[%s] Unexpected error processing %s run",
                              self.config.model, init_time.strftime("%Y-%m-%d %Hz"))

            # Always advance to next scheduled run
            init_time = next_scheduled(init_time, self.config.run_hours)

    async def _process_run(self, init_time: datetime, stop: asyncio.Event):
        run = Run(model=self.config.model, init_time=init_time, status=Status.PENDING)
        dl = deadline_for(init_time, self.config.run_hours, self.config.expected_delay_minutes)
        release = init_time + timedelta(minutes=self.config.expected_delay_minutes)

        # Sleep until shortly before expected release
        if not await self._sleep_until(release - timedelta(minutes=5), stop):
            return

        # Detect + chase
        log.info("[%s] Detecting %s run", self.config.model, init_time.strftime("%Y-%m-%d %Hz"))
        self.store.create_run(run)

        if await self._detect(run, dl, stop):
            log.info("[%s] Chasing %s run", self.config.model, init_time.strftime("%Y-%m-%d %Hz"))
            await self._chase(run, release, dl, stop)
        else:
            self.store.update_run_status(run, Status.FAILED)

    # -- I/O helpers --

    async def _sleep_until(self, when: datetime, stop: asyncio.Event) -> bool:
        """Returns False if stop was set."""
        delay = (when - self.clock()).total_seconds()
        if delay <= 0:
            return True
        log.info("[%s] Sleeping %.0fm", self.config.model, delay / 60)
        try:
            await asyncio.wait_for(stop.wait(), timeout=delay)
            return False
        except asyncio.TimeoutError:
            return True

    async def _head(self, url: str) -> int:
        try:
            return (await self._http.head(url)).status_code
        except httpx.HTTPError as e:
            log.debug("[%s] HEAD %s failed: %s", self.config.model, url, e)
            return 0

    def _step_already_downloaded(self, run: Run, step: int) -> bool:
        files = self.store.get_grib_files(run, steps=[step])
        return len(files) >= len(self.config.member_types)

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
            url = build_url(self.config, run.init_time, step, mt_name)
            if await self._head(url) == 200:
                log.info("[%s] Submitting step %d %s", self.config.model, step, mt_name)
                await self.ingester.submit(DownloadJob(
                    run=run,
                    step=step,
                    member_type=MemberType(mt_name),
                    params=self.config.params,
                ))
            else:
                all_handled = False
        return all_handled

    # -- Detect --

    async def _detect(self, run: Run, dl: datetime, stop: asyncio.Event) -> bool:
        """Poll for step 0 with logarithmic backoff until found or deadline."""
        url = build_url(self.config, run.init_time, step=0, url_type="cf")
        attempt = 1

        while not stop.is_set() and self.clock() < dl:
            if await self._head(url) == 200:
                log.info("[%s] Detected step 0", self.config.model)
                return True

            interval = log_backoff_interval(30, attempt)
            attempt += 1
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                return False
            except asyncio.TimeoutError:
                pass

        log.warning("[%s] Gave up detecting %s", self.config.model, run.init_time)
        return False

    # -- Chase --

    async def _chase(
        self, run: Run, release_time: datetime, dl: datetime, stop: asyncio.Event,
    ):
        backburner: list[int] = []

        for i, step in enumerate(self.config.steps):
            if stop.is_set() or self.clock() > dl:
                break

            try:
                if self._step_already_downloaded(run, step):
                    log.debug("[%s] Step %d already downloaded, skipping", self.config.model, step)
                    continue

                # Wait until predicted release time
                predicted = step_release_time(
                    release_time, i, self.config.step_cadence_seconds,
                )
                if not await self._sleep_until(predicted, stop):
                    break

                # HEAD-check each member type, submit what's available
                if await self._check_and_submit_step(run, step):
                    continue  # all types handled

                # Some types missing past predicted release — check if next step leapfrogged
                if self.clock() >= predicted and i + 1 < len(self.config.steps):
                    next_url = build_url(
                        self.config, run.init_time, self.config.steps[i + 1], "cf",
                    )
                    if await self._head(next_url) == 200:
                        log.info("[%s] Step %d partially missing, backburning", self.config.model, step)
                        backburner.append(step)
                        continue

                # Release is slow — short retries before backburning
                complete = False
                for _ in range(6):
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=30)
                        break
                    except asyncio.TimeoutError:
                        pass
                    if self.clock() > dl:
                        break
                    if await self._check_and_submit_step(run, step):
                        complete = True
                        break

                if not complete:
                    log.info("[%s] Step %d not fully available after retries, backburning", self.config.model, step)
                    backburner.append(step)

            except Exception:
                log.exception("[%s] Error processing step %d, backburning", self.config.model, step)
                backburner.append(step)

        # Retry backburned steps with logarithmic backoff
        await self._sweep_backburner(run, backburner, dl, stop)

        # Report result
        available = set(self.store.get_available_steps(run))
        missing = set(self.config.steps) - available
        if missing:
            log.warning(
                "[%s] Run %s: %d steps missing", self.config.model, run.init_time, len(missing),
            )
            self.store.update_run_status(run, Status.FAILED)
        else:
            self.store.update_run_status(run, Status.READY)
            log.info("[%s] Run %s complete", self.config.model, run.init_time)

    async def _sweep_backburner(
        self, run: Run, backburner: list[int], dl: datetime, stop: asyncio.Event,
    ):
        if not backburner:
            return

        log.info("[%s] Retrying %d backburned steps", self.config.model, len(backburner))
        attempt = 1

        while backburner and not stop.is_set() and self.clock() < dl:
            still_missing = []
            for step in backburner:
                if stop.is_set() or self.clock() > dl:
                    still_missing.append(step)
                    continue
                if self._step_already_downloaded(run, step):
                    continue
                if await self._check_and_submit_step(run, step):
                    log.info("[%s] Backburned step %d now complete", self.config.model, step)
                else:
                    still_missing.append(step)

            backburner = still_missing
            if not backburner:
                break

            interval = log_backoff_interval(30, attempt)
            attempt += 1
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                break
            except asyncio.TimeoutError:
                pass
