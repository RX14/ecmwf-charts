"""Download worker pool — fetches GRIB files and registers them in the store.

The ingester owns no state of its own. The scheduler submits DownloadJob
objects; workers pull from the queue, call the job's Source to download
the file, scan it for message offsets, and register it in the store.

Each worker is a long-running thread. Downloads, scanning, and store
registration all happen in the worker thread — nothing blocks the
asyncio event loop.

The ingester is source-agnostic: it wraps source.download() with retry
and error handling, then runs the universal scan + register pipeline.
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import eccodes
import httpx
from httpx_retries import Retry, RetryTransport

from ecmwf_charts.source import RemoteFile
from ecmwf_charts.store import GribMessage, MemberType, Run, Store

log = logging.getLogger(__name__)

TRANSPORT_RETRY_CODES = frozenset([429, 500, 502, 503, 504])

RETRY = Retry(
    total=5,
    backoff_factor=15,
    max_backoff_wait=600,
    status_forcelist=TRANSPORT_RETRY_CODES,
)


def _scan_messages(grib_path: Path) -> list[GribMessage]:
    """Scan a GRIB file and return byte offsets for each message."""
    messages = []
    with open(grib_path, "rb") as f:
        while (msgid := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                param = eccodes.codes_get(msgid, "shortName")
                offset = int(eccodes.codes_get(msgid, "offset"))
                try:
                    member = eccodes.codes_get(msgid, "number")
                except eccodes.KeyValueNotFoundError:
                    member = 0
                messages.append(GribMessage(param=param, member=member, offset=offset))
            finally:
                eccodes.codes_release(msgid)
    return messages


@dataclass
class DownloadJob:
    run: Run
    file: RemoteFile
    source: object  # duck-typed: has .download(http, file, target)


class Ingester:
    def __init__(self, store: Store, max_workers: int = 2, max_connections: int = 2):
        self.store = store
        self.http = httpx.Client(
            transport=RetryTransport(
                transport=httpx.HTTPTransport(
                    limits=httpx.Limits(max_connections=max_connections),
                ),
                retry=RETRY,
            ),
            timeout=httpx.Timeout(10.0, read=300.0),
        )
        self.max_workers = max_workers
        self._queue: queue.Queue[DownloadJob | None] = queue.Queue()
        self._threads: list[threading.Thread] = []

    def start(self):
        for i in range(self.max_workers):
            t = threading.Thread(target=self._worker, args=(i,), daemon=True)
            t.start()
            self._threads.append(t)
        log.info("Ingester started with %d workers", self.max_workers)

    def stop(self):
        for _ in self._threads:
            self._queue.put(None)
        for t in self._threads:
            t.join()
        self._threads.clear()
        self.http.close()
        log.info("Ingester stopped")

    def submit(self, job: DownloadJob):
        self._queue.put(job)

    MAX_RETRIES = 3

    def _worker(self, worker_id: int):
        while True:
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                break
            try:
                self._download(job)
            except Exception:
                log.exception("Worker %d: failed %s", worker_id, job.file.relative_path)
            finally:
                self._queue.task_done()

    def _download(self, job: DownloadJob) -> None:
        target = _target_path(self.store.grib_dir, job.run, job.file)
        if self.store.is_registered(target):
            log.debug("Already registered, skipping %s", job.file.relative_path)
            return
        target.parent.mkdir(parents=True, exist_ok=True)

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                job.source.download(self.http, job.file, target)
                break
            except httpx.HTTPStatusError as e:
                if e.response.status_code in TRANSPORT_RETRY_CODES:
                    raise
                if attempt == self.MAX_RETRIES:
                    raise
                delay = 60 * attempt
                log.warning("Attempt %d/%d failed for %s, retrying in %ds: %s",
                            attempt, self.MAX_RETRIES, job.file.relative_path, delay, e)
                time.sleep(delay)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                raise
            except Exception as e:
                if attempt == self.MAX_RETRIES:
                    raise
                delay = 60 * attempt
                log.warning("Attempt %d/%d failed for %s, retrying in %ds: %s",
                            attempt, self.MAX_RETRIES, job.file.relative_path, delay, e)
                time.sleep(delay)

        messages = _scan_messages(target)

        self.store.register_grib(
            job.run, job.file.step, MemberType(job.file.member_type), target, messages,
        )
        log.info("Registered %s", job.file.relative_path)


def _target_path(grib_dir: Path, run: Run, file: RemoteFile) -> Path:
    init = run.init_time
    return (
        grib_dir
        / run.model
        / f"{init:%Y-%m-%d-%Hz}"
        / file.relative_path
    )
