"""Download worker pool — fetches GRIB files and registers them in the store.

The ingester owns no state of its own. The scheduler submits DownloadJob
objects; workers pull from the queue, download via ecmwf-opendata, and
register the result in the store.
"""

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

import eccodes
from ecmwf.opendata import Client

from ecmwf_charts.store import MemberType, Run, Store

log = logging.getLogger(__name__)

MAX_RETRIES = 3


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
    attempt: int = 0


class Ingester:
    def __init__(self, store: Store, max_workers: int = 4):
        self.store = store
        self.max_workers = max_workers
        self.queue: asyncio.Queue[DownloadJob | None] = asyncio.Queue()
        self._workers: list[asyncio.Task] = []

    async def start(self):
        for i in range(self.max_workers):
            self._workers.append(asyncio.create_task(self._worker(i)))
        log.info("Ingester started with %d workers", self.max_workers)

    async def stop(self):
        for _ in self._workers:
            await self.queue.put(None)
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        log.info("Ingester stopped")

    async def submit(self, job: DownloadJob):
        await self.queue.put(job)

    async def _worker(self, worker_id: int):
        client = None
        while True:
            job = await self.queue.get()
            if job is None:
                self.queue.task_done()
                break
            try:
                client = await self._download(job, client)
            except Exception:
                log.exception(
                    "Worker %d: failed step=%d %s (attempt %d/%d)",
                    worker_id, job.step, job.member_type.value,
                    job.attempt + 1, MAX_RETRIES,
                )
                client = None
                if job.attempt < MAX_RETRIES:
                    await self.queue.put(DownloadJob(
                        run=job.run, step=job.step, member_type=job.member_type,
                        params=job.params, attempt=job.attempt + 1,
                    ))
            finally:
                self.queue.task_done()

    async def _download(self, job: DownloadJob, client: Client | None) -> Client:
        target = self._target_path(job)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")

        log.info(
            "Downloading %s step=%d %s → %s",
            job.run.model, job.step, job.member_type.value, target,
        )

        try:
            client = await asyncio.to_thread(self._sync_download, job, tmp, client)
            _reencode_grib(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)

        self.store.register_grib(
            job.run, job.step, job.member_type, target, job.params,
        )
        log.info("Registered %s step=%d %s", job.run.model, job.step, job.member_type.value)
        return client

    def _sync_download(self, job: DownloadJob, target: Path, client: Client | None) -> Client:
        if client is None:
            client = Client(source="ecmwf", model=job.run.model)
        client.retrieve(
            date=job.run.init_time,
            time=job.run.init_time.hour,
            step=job.step,
            type=job.member_type.value,
            param=job.params,
            target=str(target),
        )
        return client

    def _target_path(self, job: DownloadJob) -> Path:
        init = job.run.init_time
        return (
            self.store.grib_dir
            / job.run.model
            / f"{init:%Y%m%d%H}"
            / f"{job.member_type.value}_{job.step:03d}.grib2"
        )
