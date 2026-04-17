"""Download worker pool — fetches GRIB files, converts to OM, and registers.

The ingester owns no state of its own. The scheduler submits DownloadJob
objects; workers pull from the queue, call the job's Source to download
the file, convert to OM format, and register in the store.

Each worker is a long-running thread. Downloads, conversion, and store
registration all happen in the worker thread — nothing blocks the
asyncio event loop.

The ingester is source-agnostic: it wraps source.download() with retry
and error handling, then runs the universal convert + register pipeline.
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import eccodes
import httpx
import numpy as np
from httpx_retries import Retry, RetryTransport
from omfiles import OmFileWriter

from ecmwf_charts.reader import GRID_0_25, _EXPECTED_GRID_UUID, _MODEL_GRID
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


# -- Per-param OM encoding (meteorological display units) --

@dataclass(frozen=True)
class ParamEncoding:
    scale_factor: float
    add_offset: float
    unit_add: float = 0.0       # applied before encoding: val = (raw + unit_add) * unit_mul
    unit_mul: float = 1.0

    def convert(self, vals: np.ndarray) -> np.ndarray:
        if self.unit_add == 0.0 and self.unit_mul == 1.0:
            return vals
        return (vals + self.unit_add) * self.unit_mul


# Non-WMO shortNames that eccodes reports for some providers (e.g. DWD).
_SHORTNAME_ALIASES = {
    "CLCT": "tcc",  # DWD total cloud cover
}

PARAM_ENCODING: dict[str, ParamEncoding] = {
    "2t":  ParamEncoding(scale_factor=20.0, add_offset=0.0, unit_add=-273.15),  # K → °C
    "2d":  ParamEncoding(scale_factor=20.0, add_offset=0.0, unit_add=-273.15),  # K → °C
    "10u": ParamEncoding(scale_factor=10.0, add_offset=0.0),                     # m/s
    "10v": ParamEncoding(scale_factor=10.0, add_offset=0.0),                     # m/s
    "tp":  ParamEncoding(scale_factor=10.0, add_offset=0.0, unit_mul=1000.0),   # m → mm
    "tcc": ParamEncoding(scale_factor=1.0,  add_offset=0.0, unit_mul=100.0),    # frac → %
}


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


def _convert_to_om(
    grib_path: Path, out_dir: Path, member_type: str, step: int,
) -> list[tuple[str, Path]]:
    """Read a GRIB file, convert each param to an OM file in display units.

    Returns [(param, om_path), ...] for registration.
    """
    # Group values by param → {param: {member: values}}
    param_members: dict[str, dict[int, np.ndarray]] = {}
    grid_checked = False

    with open(grib_path, "rb") as f:
        while (msgid := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                param = eccodes.codes_get(msgid, "shortName")
                param = _SHORTNAME_ALIASES.get(param, param)
                if param not in PARAM_ENCODING:
                    continue
                if not grid_checked:
                    _assert_grid(msgid)
                    grid_checked = True
                try:
                    member = eccodes.codes_get(msgid, "number")
                except eccodes.KeyValueNotFoundError:
                    member = 0
                vals = eccodes.codes_get_values(msgid).astype(np.float32)
                param_members.setdefault(param, {})[member] = vals
            finally:
                eccodes.codes_release(msgid)

    result = []
    for param, members in param_members.items():
        enc = PARAM_ENCODING[param]
        n_members = max(members.keys()) + 1
        n_grid = next(iter(members.values())).shape[0]

        if n_grid in (g.ni * g.nj for g in _MODEL_GRID.values()):
            # Regular grid → 3D [ny, nx, n_members]
            grid = next(g for g in _MODEL_GRID.values() if g.ni * g.nj == n_grid)
            arr = np.full((grid.nj, grid.ni, n_members), np.nan, dtype=np.float32)
            for m, vals in members.items():
                arr[:, :, m] = enc.convert(vals).reshape(grid.nj, grid.ni)
            chunks = [8, 8, n_members]
        else:
            # Unstructured grid → 2D [n_cells, n_members]
            arr = np.full((n_grid, n_members), np.nan, dtype=np.float32)
            for m, vals in members.items():
                arr[:, m] = enc.convert(vals)
            chunks = [min(128, n_grid), n_members]

        om_path = out_dir / f"{param}_{step:03d}_{member_type}.om"
        writer = OmFileWriter(str(om_path))
        child = writer.write_array(
            arr, chunks=chunks,
            scale_factor=enc.scale_factor, add_offset=enc.add_offset,
            compression="pfor_delta_2d",
            name="data",
        )
        writer.close(child)
        result.append((param, om_path))

    return result


def _assert_grid(msgid) -> None:
    """Verify the GRIB's grid matches the hardcoded spec. Raises on mismatch."""
    grid_type = eccodes.codes_get(msgid, "gridType")
    if grid_type == "unstructured_grid":
        uuid = eccodes.codes_get(msgid, "uuidOfHGrid")
        for model, expected in _EXPECTED_GRID_UUID.items():
            if uuid == expected:
                return
        raise ValueError(f"Unknown unstructured grid UUID: {uuid}")

    ni = eccodes.codes_get(msgid, "Ni")
    nj = eccodes.codes_get(msgid, "Nj")
    lat0 = eccodes.codes_get(msgid, "latitudeOfFirstGridPointInDegrees")
    lon0 = eccodes.codes_get(msgid, "longitudeOfFirstGridPointInDegrees")
    dlat = eccodes.codes_get(msgid, "jDirectionIncrementInDegrees")
    dlon = eccodes.codes_get(msgid, "iDirectionIncrementInDegrees")
    for grid in _MODEL_GRID.values():
        if (ni == grid.ni and nj == grid.nj
                and lat0 == grid.lat0 and lon0 == grid.lon0
                and dlat == grid.dlat and dlon == grid.dlon):
            return
    raise ValueError(
        f"Unknown grid: Ni={ni}, Nj={nj}, lat0={lat0}, lon0={lon0}, "
        f"dlat={dlat}, dlon={dlon}, gridType={grid_type}"
    )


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
                log.exception("[%s] Worker %d: failed %s", job.run.model, worker_id, job.file.relative_path)
            finally:
                self._queue.task_done()

    def _download(self, job: DownloadJob) -> None:
        if self.store.is_source_registered(job.file.url):
            log.debug("[%s] Already registered, skipping %s", job.run.model, job.file.relative_path)
            return

        target = _target_path(self.store.grib_dir, job.run, job.file)
        if self.store.is_registered(target):
            log.debug("[%s] Already registered (grib), skipping %s", job.run.model, job.file.relative_path)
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
                log.warning("[%s] Attempt %d/%d failed for %s, retrying in %ds: %s",
                            job.run.model, attempt, self.MAX_RETRIES, job.file.relative_path, delay, e)
                time.sleep(delay)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                raise
            except Exception as e:
                if attempt == self.MAX_RETRIES:
                    raise
                delay = 60 * attempt
                log.warning("[%s] Attempt %d/%d failed for %s, retrying in %ds: %s",
                            job.run.model, attempt, self.MAX_RETRIES, job.file.relative_path, delay, e)
                time.sleep(delay)

        param_files = _convert_to_om(
            target, target.parent, job.file.member_type, job.file.step,
        )
        self.store.register_forecasts(
            job.run, job.file.step, MemberType(job.file.member_type),
            job.file.url, param_files,
        )
        target.unlink()
        log.info("[%s] Ingested %s (%d om files)", job.run.model, job.file.relative_path, len(param_files))


def _target_path(grib_dir: Path, run: Run, file: RemoteFile) -> Path:
    init = run.init_time
    return (
        grib_dir
        / run.model
        / f"{init:%Y-%m-%d-%Hz}"
        / file.relative_path
    )
