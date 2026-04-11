"""Download worker pool — fetches GRIB files and registers them in the store.

The ingester owns no state of its own. The scheduler submits DownloadJob
objects; workers pull from the queue, download via httpx byte-range
requests, re-encode from CCSDS to grid_simple, and register in the store.
"""

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

import eccodes
import httpx
from httpx_retries import Retry, RetryTransport

from ecmwf_charts.downloader import GribRef, download_step
from ecmwf_charts.store import MemberType, Run, Store

log = logging.getLogger(__name__)

RETRY = Retry(
    total=5,
    backoff_factor=15,
    max_backoff_wait=600,
    status_forcelist=[429, 500, 502, 503, 504],
)


def _build_index(grib_path: Path):
    """Build an eccodes index file alongside the GRIB for fast param lookups."""
    index_path = grib_path.with_suffix(".gidx")
    idx = eccodes.codes_index_new_from_file(str(grib_path), ["shortName"])
    eccodes.codes_index_write(idx, str(index_path))
    eccodes.codes_index_release(idx)


def _reencode_grib(src: Path, dst: Path):
    """Re-encode all messages from CCSDS to grid_simple packing.

    ECMWF publishes with CCSDS compression which requires decompressing
    the entire field for point extraction. grid_simple allows direct
    index seeking — ~25x faster for point reads.
    """
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while True:
            msgid = eccodes.codes_grib_new_from_file(fin)
            if msgid is None:
                break
            try:
                vals = eccodes.codes_get_values(msgid)
                eccodes.codes_set(msgid, "packingType", "grid_simple")
                eccodes.codes_set(msgid, "bitsPerValue", 12)
                eccodes.codes_set_values(msgid, vals)
                eccodes.codes_write(msgid, fout)
            finally:
                eccodes.codes_release(msgid)


@dataclass
class DownloadJob:
    run: Run
    step: int
    member_type: MemberType
    params: list[str]
    ref: GribRef


class Ingester:
    def __init__(self, store: Store, max_workers: int = 2):
        self.store = store
        self.http = httpx.AsyncClient(
            transport=RetryTransport(
                transport=httpx.AsyncHTTPTransport(
                    limits=httpx.Limits(max_connections=max_workers),
                ),
                retry=RETRY,
            ),
            timeout=httpx.Timeout(10.0, read=300.0),
        )
        self.max_workers = max_workers
        self.queue: asyncio.Queue[DownloadJob | None] = asyncio.Queue()
        self._workers: list[asyncio.Task] = []

    async def start(self):
        for i in range(self.max_workers):
            self._workers.append(asyncio.create_task(self._worker(i)))
        log.info("Ingester started with %d workers", self.max_workers)

    async def stop(self):
        for task in self._workers:
            task.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        await self.http.aclose()
        log.info("Ingester stopped")

    async def submit(self, job: DownloadJob):
        await self.queue.put(job)

    MAX_RETRIES = 3

    async def _worker(self, worker_id: int):
        while True:
            job = await self.queue.get()
            if job is None:
                self.queue.task_done()
                break
            try:
                await self._download(job)
            except Exception:
                log.exception("Worker %d: failed %s", worker_id, job.ref.label)
            finally:
                self.queue.task_done()

    async def _download(self, job: DownloadJob) -> None:
        target = self._target_path(job)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                await download_step(self.http, job.ref, job.params, tmp)
                _reencode_grib(tmp, target)
                break
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.HTTPStatusError):
                raise
            except Exception:
                if attempt == self.MAX_RETRIES:
                    raise
                delay = 60 * attempt
                log.warning("Attempt %d/%d failed for %s, retrying in %ds",
                            attempt, self.MAX_RETRIES, job.ref.label, delay)
                await asyncio.sleep(delay)
            finally:
                tmp.unlink(missing_ok=True)

        _build_index(target)

        self.store.register_grib(
            job.run, job.step, job.member_type, target, job.params,
        )
        log.info("Registered %s", job.ref.label)

    def _target_path(self, job: DownloadJob) -> Path:
        init = job.run.init_time
        return (
            self.store.grib_dir
            / job.run.model
            / f"{init:%Y-%m-%d-%Hz}"
            / f"{job.member_type.value}_{job.step:03d}.grib2"
        )
