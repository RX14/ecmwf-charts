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
from datetime import datetime, timedelta, timezone
from typing import Callable

import httpx

from ecmwf_charts.ingester import DownloadJob, Ingester
from ecmwf_charts.products import (
    ProductConfig,
    deadline_for,
    next_scheduled,
    startup_init_time,
)
from ecmwf_charts.source import RemoteFile
from ecmwf_charts.store import Run, Store

log = logging.getLogger(__name__)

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
        dl = deadline_for(init_time, self.config)
        earliest = init_time + timedelta(minutes=self.config.release_minutes_for(init_time.hour))

        # Sleep until earliest possible release
        if not await self._sleep_until(earliest, stop):
            return

        steps = self.config.steps_for(init_time)
        files = self.config.files_for_run(init_time, steps)
        if not files:
            return

        run = self.store.create_run(self.config.model, init_time)

        if not self.store.is_source_registered(files[0].dedup_key):
            log.info("[%s] Detecting %s run", self.config.name, init_time.strftime("%Y-%m-%d %Hz"))
            if not await self._detect(files[0].url, dl, stop):
                return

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
            r = await self._http.head(url, follow_redirects=True)
            return r.status_code
        except httpx.HTTPError as e:
            log.warning("[%s] HEAD failed for %s: %r", self.config.name, url, e)
            pool = getattr(getattr(self._http, "_transport", None), "_pool", None)
            if pool is not None:
                log.warning("[%s] HEAD pool state: %r", self.config.name, pool)
                for request in getattr(pool, "_requests", ()):
                    log.warning(
                        "[%s] pool request queued=%s method=%s url=%s connection=%r",
                        self.config.name,
                        request.is_queued(),
                        request.request.method.decode(errors="replace"),
                        request.request.url,
                        request.connection,
                    )
                for connection in getattr(pool, "_connections", ()):
                    log.warning(
                        "[%s] pool connection=%r idle=%s available=%s closed=%s",
                        self.config.name,
                        connection,
                        connection.is_idle(),
                        connection.is_available(),
                        connection.is_closed(),
                    )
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

            if self.store.is_source_registered(file.dedup_key):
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

        log.info("[%s] Run %s: chase complete", self.config.name, run.id)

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
