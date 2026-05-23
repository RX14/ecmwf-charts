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
import re
import shutil
import threading
import time
from datetime import timedelta
from dataclasses import dataclass
from typing import Iterator
from pathlib import Path

import eccodes
import httpx
import numpy as np
from omfiles import OmFileWriter

from ecmwf_charts.param import Param, resolve_unknown_triplet
from ecmwf_charts.reader import GRID_REGISTRY, _UNSTRUCTURED_GRIDS
from ecmwf_charts.source import RemoteFile
from ecmwf_charts.store import MemberType, Run, Store

log = logging.getLogger(__name__)

# Status codes the ingester treats as "already retried by the transport" —
# if one bubbles up here, the office-level RetryTransport has exhausted its
# budget, so the ingester doesn't pile on more retries.
TRANSPORT_RETRY_CODES = frozenset([429, 500, 502, 503, 504])


# -- Unit conversion + OM encoding --
#
# Conversions are keyed by the GRIB unit string (from eccodes). The
# target is always meteorological display units (°C, mm, %, m/s).
# The OM scale_factor is determined by the target unit.

# GRIB unit → (display unit label, add, mul) to convert to meteorological units.
_UNIT_CONVERSIONS: dict[str, tuple[str, float, float]] = {
    "K":          ("°C",   -273.15, 1.0),
    "m":          ("mm",   0.0,     1000.0),
    "(0 - 1)":    ("%",    0.0,     100.0),
    "m s**-1":    ("m/s",  0.0,     1.0),
    "kg m**-2":   ("mm",   0.0,     1.0),
    "kg kg**-1":  ("g/kg", 0.0,     1000.0),
    "%":          ("%",    0.0,     1.0),
    "Pa":         ("hPa",  0.0,     0.01),
    "m**2 s**-2": ("J/kg", 0.0,     1.0),
}

# Display unit → OM scale_factor (quantization precision in display units).
_OM_SCALE_FACTOR: dict[str, float] = {
    "°C":    20.0,    # 0.05°C
    "mm":    10.0,    # 0.1 mm
    "%":     1.0,     # 1%
    "m/s":   10.0,    # 0.1 m/s
    "hPa":   10.0,    # 0.1 hPa
    "J/kg":  1.0,     # 1 J/kg
    "g/kg":  100.0,   # 0.01 g/kg
}


@dataclass(frozen=True)
class Field:
    """A single 2D atmospheric field read from one GRIB message.

    Values are in display units (°C, mm, %, m/s …) — unit conversion
    is applied at read time. ``member_type`` carries the file-declared
    mt (e.g. ``"ef"``); the router rewrites it to the storage target
    (``"cf"`` / ``"pf"``) before bucketing.
    """
    param: str
    step: int
    member: int
    member_type: str
    vals: np.ndarray
    grid_id: str
    display_unit: str
    scale_factor: float


def _grib_param(msgid) -> tuple[str, str] | None:
    """Resolve a GRIB message to (canonical_param_code, grib_unit).
    Returns None for unrecognised params that should be skipped."""
    short = eccodes.codes_get(msgid, "shortName")
    units = eccodes.codes_get(msgid, "units")
    if short == "unknown":
        resolved = resolve_unknown_triplet(
            eccodes.codes_get(msgid, "discipline"),
            eccodes.codes_get(msgid, "parameterCategory"),
            eccodes.codes_get(msgid, "parameterNumber"),
        )
        if resolved is None:
            return None
        short, units = resolved
    try:
        p = Param.from_grib(
            short,
            eccodes.codes_get(msgid, "typeOfLevel"),
            eccodes.codes_get(msgid, "level"),
        )
    except ValueError:
        return None
    return p.code, units


def _grib_unit(msgid, units: str) -> str:
    """Normalise the GRIB unit string. Accumulated fields carry the base
    rate label (``kg m**-2 s**-1``) even though the value is a time-
    integral; detect via typeOfStatisticalProcessing=1 and correct."""
    if units == "kg m**-2 s**-1":
        try:
            if eccodes.codes_get(msgid, "typeOfStatisticalProcessing") == 1:
                return "kg m**-2"
        except eccodes.KeyValueNotFoundError:
            pass
    return units


def _grib_member(msgid) -> int:
    try:
        return eccodes.codes_get(msgid, "number")
    except eccodes.KeyValueNotFoundError:
        return 0


def read_grib_fields(
    grib_path: Path,
    member_type: str,
    expected_params: set[str],
) -> Iterator[Field]:
    """Read a GRIB file and yield one Field per message.

    Applies param identification, expected-params filtering, and unit
    conversion. Yields the raw per-message data without bucketing or
    writing — the router and bucketer compose with this output.
    """
    grid_id: str | None = None
    with open(grib_path, "rb") as f:
        while (msgid := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                resolved = _grib_param(msgid)
                if resolved is None:
                    continue
                param, raw_units = resolved
                if param not in expected_params:
                    continue

                units = _grib_unit(msgid, raw_units)
                if units not in _UNIT_CONVERSIONS:
                    raise ValueError(
                        f"Unknown GRIB unit '{units}' for param {param} in {grib_path}"
                    )

                if grid_id is None:
                    grid_id = _identify_grid(msgid)

                display_unit, add, mul = _UNIT_CONVERSIONS[units]
                vals = eccodes.codes_get_values(msgid).astype(np.float32)
                vals[vals == 9999.0] = np.nan
                vals = (vals + add) * mul

                yield Field(
                    param=param,
                    step=eccodes.codes_get_long(msgid, "endStep"),
                    member=_grib_member(msgid),
                    member_type=member_type,
                    vals=vals,
                    grid_id=grid_id,
                    display_unit=display_unit,
                    scale_factor=_OM_SCALE_FACTOR[display_unit],
                )
            finally:
                eccodes.codes_release(msgid)


def _convert_to_om(
    grib_path: Path, out_dir: Path, member_type: str,
    expected_params: set[str],
    *,
    stored_member_types: list[str],
) -> dict[str, list[tuple[str, int, Path]]]:
    """Read a GRIB file, convert each (param, step) to an OM file in display units.

    Returns ``{target_mt: [(param, step, om_path), ...]}``. ef inputs split
    per-member into ``cf`` (member 0) and ``pf`` (others); other inputs land
    in a single bucket keyed by ``member_type``. Buckets whose target_mt
    isn't in ``stored_member_types`` are dropped before OM write -- IFS
    passes ``["pf"]`` to strip its throwaway control, GEPS passes
    ``["cf", "pf"]`` to keep both.

    Step is read from each message rather than taken as an argument: a
    multi-step package emits one OM per (param, step) bucket; a single-step
    file collapses naturally to one OM per param.

    GRIB messages whose shortName isn't in expected_params are skipped — this
    defends against bulk GRIB files (Météo-France packages, ECMWF full-file
    downloads) that bundle many params we don't want and may use units we
    don't have conversions for.
    """
    stored_set = set(stored_member_types)

    # {(param, step, target_mt): (scale_factor, display_unit, {member: vals})}
    bucket_members: dict[
        tuple[str, int, str],
        tuple[float, str, dict[int, np.ndarray]],
    ] = {}

    grid_id: str | None = None
    for field in read_grib_fields(grib_path, member_type, expected_params):
        target_mt = member_type
        if member_type == "ef":
            target_mt = "cf" if field.member == 0 else "pf"
        if target_mt not in stored_set:
            continue

        if grid_id is None:
            grid_id = field.grid_id
        key = (field.param, field.step, target_mt)
        if key not in bucket_members:
            bucket_members[key] = (field.scale_factor, field.display_unit, {})
        bucket_members[key][2][field.member] = field.vals

    result: dict[str, list[tuple[str, int, Path]]] = {}
    for (param, step, target_mt), (sf, display_unit, members) in bucket_members.items():
        sorted_keys = sorted(members.keys())
        n_members = len(sorted_keys)
        n_grid = next(iter(members.values())).shape[0]

        if grid_id in GRID_REGISTRY:
            grid = GRID_REGISTRY[grid_id]
            arr = np.full((grid.nj, grid.ni, n_members), np.nan, dtype=np.float32)
            for i, m in enumerate(sorted_keys):
                arr[:, :, i] = members[m].reshape(grid.nj, grid.ni)
            chunks = [8, 8, n_members]
        else:
            # Unstructured grid → 2D [n_cells, n_members]
            arr = np.full((n_grid, n_members), np.nan, dtype=np.float32)
            for i, m in enumerate(sorted_keys):
                arr[:, i] = members[m]
            chunks = [min(128, n_grid), n_members]

        om_path = out_dir / f"{param}_{step:03d}_{target_mt}.om"
        om_tmp = om_path.with_suffix(f".{threading.get_ident()}.tmp")
        writer = OmFileWriter(str(om_tmp))
        data_var = writer.write_array(
            arr, chunks=chunks,
            scale_factor=sf, add_offset=0.0,
            compression="pfor_delta_2d",
            name="data",
        )
        grid_var = writer.write_scalar(grid_id, name="grid")
        unit_var = writer.write_scalar(display_unit, name="unit")
        root = writer.write_group("root", children=[data_var, grid_var, unit_var])
        writer.close(root)
        om_tmp.rename(om_path)
        result.setdefault(target_mt, []).append((param, step, om_path))

    if set(result) != stored_set:
        log.warning(
            "Member-type mismatch in %s: expected %s, got %s",
            grib_path.name, sorted(stored_set), sorted(result),
        )
    return result


def _convert_ensemble_member(
    member_grib: Path, file: RemoteFile, source, expected_params: set[str],
) -> dict[str, list[tuple[str, int, Path]]]:
    """After downloading one ensemble member GRIB, check if all members
    for this (step, member_type, param) are present. If so, concatenate
    them, convert to OM, register, and clean up. If not, return empty —
    the OM is only written once the full set is available.
    """
    run_dir = member_grib.parent

    # Find all member GRIBs for this (member_type, param, step)
    pattern = re.sub(r"_m\d+\.grib2$", "_m*.grib2", member_grib.name)
    member_gribs = sorted(run_dir.glob(pattern))

    if not file.n_members or len(member_gribs) < file.n_members:
        return {}

    # All members present — concatenate and convert. The concat tmpfile name
    # only has to be unique per worker; thread id alone suffices.
    concat_tmp = run_dir / f".concat_{file.member_type}_{threading.get_ident()}.grib2"
    try:
        with open(concat_tmp, "wb") as f:
            for mg in member_gribs:
                f.write(mg.read_bytes())

        out = _convert_to_om(
            concat_tmp, run_dir, file.member_type, expected_params,
            stored_member_types=source.stored_member_types,
        )
    finally:
        concat_tmp.unlink(missing_ok=True)

    for mg in member_gribs:
        mg.unlink(missing_ok=True)

    return out


def _identify_grid(msgid) -> str:
    """Identify the GRIB's grid and return its registry ID. Raises on unknown grid."""
    grid_type = eccodes.codes_get(msgid, "gridType")
    if grid_type == "unstructured_grid":
        uuid = eccodes.codes_get(msgid, "uuidOfHGrid")
        if uuid in _UNSTRUCTURED_GRIDS:
            return uuid
        raise ValueError(f"Unknown unstructured grid UUID: {uuid}")

    ni = eccodes.codes_get(msgid, "Ni")
    nj = eccodes.codes_get(msgid, "Nj")
    lat0 = eccodes.codes_get(msgid, "latitudeOfFirstGridPointInDegrees")
    lon0 = eccodes.codes_get(msgid, "longitudeOfFirstGridPointInDegrees")
    dlat = eccodes.codes_get(msgid, "jDirectionIncrementInDegrees")
    dlon = eccodes.codes_get(msgid, "iDirectionIncrementInDegrees")
    # GRIB2 scanningMode bit 0x40 means j scans positively (S→N). In
    # RegularGrid we encode that as negative dlat (lat0 = south edge,
    # subtract per row → row 0 is south). Default north-first scan
    # keeps positive dlat.
    scanning_mode = eccodes.codes_get(msgid, "scanningMode")
    if scanning_mode & 0x40:
        dlat = -dlat
    for grid_id, grid in GRID_REGISTRY.items():
        if (ni == grid.ni and nj == grid.nj
                and lat0 == grid.lat0 and lon0 == grid.lon0
                and dlat == grid.dlat and dlon == grid.dlon):
            return grid_id
    raise ValueError(
        f"Unknown grid: Ni={ni}, Nj={nj}, lat0={lat0}, lon0={lon0}, "
        f"dlat={dlat}, dlon={dlon}, gridType={grid_type}"
    )


@dataclass
class DownloadJob:
    run: Run
    file: RemoteFile
    source: object  # duck-typed: has .download(file, target) using its own .http
    # Steps whose converted OMs the ingester should also copy into the
    # analysis dir (and register under the model's analysis run). Per-job
    # rather than per-file because the policy is per-product/run, not
    # per-file -- a multi-step package can contain both analysis-eligible
    # and not-eligible steps, decided per-message-step at conversion.
    analysis_steps: frozenset[int] = frozenset()


class Ingester:
    def __init__(self, store: Store, max_workers: int = 2):
        self.store = store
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
        if self.store.is_source_registered(job.file.dedup_key):
            log.debug("[%s] Already registered, skipping %s", job.run.model, job.file.relative_path)
            return

        target = _target_path(self.store.data_dir, job.run, job.file)
        target.parent.mkdir(parents=True, exist_ok=True)

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                job.source.download(job.file, target)
                break
            except httpx.HTTPStatusError as e:
                if e.response.status_code in TRANSPORT_RETRY_CODES:
                    raise
                if attempt == self.MAX_RETRIES:
                    raise
                delay = 60 * attempt
                log.warning("[%s] Attempt %d/%d failed for %s, retrying in %ds: %r",
                            job.run.model, attempt, self.MAX_RETRIES, job.file.relative_path, delay, e)
                time.sleep(delay)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                raise
            except Exception as e:
                if attempt == self.MAX_RETRIES:
                    raise
                delay = 60 * attempt
                log.warning("[%s] Attempt %d/%d failed for %s, retrying in %ds: %r",
                            job.run.model, attempt, self.MAX_RETRIES, job.file.relative_path, delay, e)
                time.sleep(delay)

        # Every RemoteFile from a real Source.files_for_run declares the params
        # that specific file is expected to contain — bulk grib files (ECMWF, MF)
        # declare the source's full set, per-param sources (DWD) declare just
        # their one param. The conversion filter and the mismatch warning both
        # use this per-file declaration.
        expected_params = set(job.file.expected_params)
        if job.file.n_members:
            # Ensemble member — accumulate with siblings and reconvert
            mt_to_files = _convert_ensemble_member(
                target, job.file, job.source, expected_params,
            )
        else:
            mt_to_files = _convert_to_om(
                target, target.parent, job.file.member_type,
                expected_params,
                stored_member_types=job.source.stored_member_types,
            )
            target.unlink()

        if not mt_to_files:
            return

        # Every bucket sees the same param set, so any one suffices.
        got_params = {p for p, _, _ in next(iter(mt_to_files.values()))}
        if got_params != expected_params:
            log.warning("[%s] Param mismatch in %s: expected %s, got %s",
                        job.run.model, job.file.relative_path,
                        sorted(expected_params), sorted(got_params))

        analysis_run = None
        analysis_dir: Path | None = None
        total_analysis = 0
        total_files = 0

        # Group by step so a multi-step file produces one register_forecasts
        # call per (step, member_type) bucket. Per-step grouping is structural
        # -- the OM filename + valid_time are step-dependent, and analysis-dir
        # routing is decided per-step against job.analysis_steps.
        for actual_mt, param_files in mt_to_files.items():
            mt = MemberType(actual_mt)
            total_files += len(param_files)
            by_step: dict[int, list[tuple[str, Path]]] = {}
            for param, step, om_path in param_files:
                by_step.setdefault(step, []).append((param, om_path))

            for step in sorted(by_step):
                step_files = by_step[step]
                valid_time = (job.run.init_time + timedelta(hours=step)).isoformat()

                # Copy to analysis dir before any DB registration (crash safety)
                analysis_step_files: list[tuple[str, Path]] = []
                if step in job.analysis_steps:
                    if analysis_dir is None:
                        analysis_dir = self.store.data_dir / job.run.model / "analysis"
                        analysis_dir.mkdir(parents=True, exist_ok=True)
                    for param, om_path in step_files:
                        analysis_path = analysis_dir / f"{valid_time}_{param}.om"
                        shutil.copyfile(om_path, analysis_path)
                        analysis_step_files.append((param, analysis_path))

                self.store.register_forecasts(
                    job.run, valid_time, mt, job.file.dedup_key, step_files,
                )
                if analysis_step_files:
                    if analysis_run is None:
                        analysis_run = self.store.analysis_run(job.run.model)
                    self.store.register_forecasts(
                        analysis_run, valid_time, MemberType.AN,
                        job.file.dedup_key, analysis_step_files,
                    )
                    total_analysis += len(analysis_step_files)

        log.info("[%s] Ingested %s (%d om files%s)", job.run.model, job.file.relative_path,
                 total_files,
                 f" +{total_analysis} analysis" if total_analysis else "")


def _target_path(data_dir: Path, run: Run, file: RemoteFile) -> Path:
    init = run.init_time
    return (
        data_dir
        / run.model
        / f"{init:%Y-%m-%d-%Hz}"
        / file.relative_path
    )
