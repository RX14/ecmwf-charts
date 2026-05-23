"""Read point data from OM files in the store.

The reader extracts forecast traces for a given param and location.
It returns structured data that the API layer converts for web consumers.

Grid-type dispatch: for regular grids the cell index is computed from
hardcoded grid specs. For unstructured grids (DWD ICON's icosahedral
mesh) we load the clat/clon description shipped in the repo under
``grids/{model}/`` and build a KDTree.
"""

import asyncio
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol
from datetime import datetime
from pathlib import Path

import eccodes
import numpy as np
from omfiles import OmFileReader
from scipy.spatial import cKDTree

from ecmwf_charts.param import Param

from ecmwf_charts.offices import expected_for_run, stored_params
from ecmwf_charts.store import ForecastFile, Run, Store

_GRIDS_DIR = Path(__file__).parent / "grids"

log = logging.getLogger(__name__)

# Per-process thread pool for synchronous OM reads. Each read is one
# open + mmap + chunk-decompress and is I/O-bound (waiting on the
# bcachefs HDD pool for the chunk page). 12 workers sits comfortably
# at typical HDD NCQ depth with headroom for the SSD tier; raising
# past ~16 mostly queues at the disk scheduler without further
# wall-time gain.
_READ_POOL = ThreadPoolExecutor(
    max_workers=12,
    thread_name_prefix="om-read",
)


# -- Regular lat-lon grid spec --

class OutOfDomainError(ValueError):
    """A query point lies outside a grid's covered domain."""


@dataclass(frozen=True)
class RegularGrid:
    ni: int     # points per parallel (longitude)
    nj: int     # points per meridian (latitude)
    lat0: float # latitude of first grid point
    lon0: float # longitude of first grid point
    dlat: float # latitude increment: positive for north-first scan
                # (lat0 = north edge), negative for south-first scan
                # (lat0 = south edge). Sign keeps the same nearest()
                # math working for both conventions.
    dlon: float # longitude increment

    def nearest(self, lat: float, lon: float) -> tuple[tuple[slice, ...], float, float]:
        """Return (point_slices, actual_lat, actual_lon).

        Raises OutOfDomainError if the point lies outside the grid. For global
        grids (where ni*dlon == 360) the column wraps the antimeridian; for
        regional grids the bounds-check fires when the point is east/west of
        the covered swath.
        """
        row = round((self.lat0 - lat) / self.dlat)
        # period = number of cells in a full longitudinal revolution. Equals
        # ni for global grids and exceeds it for regional ones.
        period = round(360 / self.dlon)
        col = round(((lon - self.lon0) % 360) / self.dlon) % period
        if not (0 <= row < self.nj) or col >= self.ni:
            raise OutOfDomainError(
                f"({lat}, {lon}) is outside grid (ni={self.ni}, nj={self.nj}, "
                f"lat0={self.lat0}, lon0={self.lon0})"
            )
        actual_lat = self.lat0 - row * self.dlat
        actual_lon = (self.lon0 + col * self.dlon) % 360
        if actual_lon > 180:
            actual_lon -= 360
        return (slice(row, row + 1), slice(col, col + 1)), actual_lat, actual_lon


GRID_REGISTRY: dict[str, RegularGrid] = {
    "ecmwf_0.25_180":         RegularGrid(ni=1440, nj=721, lat0=90.0, lon0=180.0, dlat=0.25, dlon=0.25),
    "ecmwf_0.25_0":           RegularGrid(ni=1440, nj=721, lat0=90.0, lon0=0.0,   dlat=0.25, dlon=0.25),
    "meteofrance_eurw1s100":  RegularGrid(ni=2801, nj=1791, lat0=55.4, lon0=348.0, dlat=0.01, dlon=0.01),
    # ICON-EU only publishes on a regular lat-lon grid (no icosahedral
    # variant on opendata). Scans south-first → negative dlat with lat0
    # at the southern edge.
    "dwd_icon_eu":            RegularGrid(ni=1377, nj=657, lat0=29.5, lon0=336.5, dlat=-0.0625, dlon=0.0625),
    # ARPEGE 0.1° EURAT01: 72N-20N x 32W-42E, north-first scan. lon0 in
    # 0-360 convention (328 = -32). Same grid used by deterministic
    # ARPEGE and PE-ARPEGE.
    "arpege_eurat01":         RegularGrid(ni=741, nj=521, lat0=72.0, lon0=328.0, dlat=0.1, dlon=0.1),
    # CMC GDPS 0.15° global lat-lon. South-first scan (lat0=-90, dlat
    # negative). lon0=180 (anti-meridian), so the grid wraps the date
    # line -- nearest() handles wrap via mod-360.
    "cmc_gem_0.15":           RegularGrid(ni=2400, nj=1201, lat0=-90.0, lon0=180.0, dlat=-0.15, dlon=0.15),
    # CMC GEPS 0.5° global lat-lon ensemble grid. South-first scan;
    # lon0=0 (prime meridian). Per-message _identify_grid in the
    # ingester routes each ensemble GRIB to this entry; the model
    # default points at the 0.15° GDPS grid for both deterministic and
    # ensemble queries since both are global and the initial bounds
    # check passes either way.
    "cmc_geps_0.5":           RegularGrid(ni=720, nj=361, lat0=-90.0, lon0=0.0, dlat=-0.5, dlon=0.5),
}

# Grid ID for shipped unstructured grids (uuid → model directory name).
# The grid files live at grids/{model}/clat.grib2 and clon.grib2.
_UNSTRUCTURED_GRIDS: dict[str, str] = {
    "c6b12daa91ad64045b26c1b6452a2a20": "icon-d2",
    "a27b8de618c411e4820ab5b098c6a5c0": "icon",
    "ae487d14fe2e11e4af85e50a2a56a360": "icon-eps",
    "ae487d28fe2e11e4af85e50a2a56a360": "icon-eu-eps",
}

# Initial grid for nearest() lookup before any OM file is opened — the
# stream needs to know which grid each model uses to bounds-check the query
# point ahead of data arrival.
_MODEL_DEFAULT_GRID: dict[str, str] = {
    "ifs":          "ecmwf_0.25_180",
    "aifs":         "ecmwf_0.25_180",
    "icon-d2":      "c6b12daa91ad64045b26c1b6452a2a20",
    "icon-d2-ruc":  "c6b12daa91ad64045b26c1b6452a2a20",
    "icon":         "a27b8de618c411e4820ab5b098c6a5c0",
    "icon-eps":     "ae487d14fe2e11e4af85e50a2a56a360",
    "icon-eu":      "dwd_icon_eu",
    "icon-eu-eps":  "ae487d28fe2e11e4af85e50a2a56a360",
    "arome-france": "meteofrance_eurw1s100",
    "arpege-eurat01": "arpege_eurat01",
    "gem":          "cmc_gem_0.15",
}


# -- Unstructured grid lookup --

class UnstructuredGrid:
    """Nearest-cell lookup over an icosahedral / unstructured mesh.

    Construction builds a KDTree on ~500k cells (tens of ms).  Queries
    are O(log N) — microseconds.  Instances are cached per uuidOfHGrid
    in the Reader since they're expensive to build and immutable.
    """

    def __init__(self, uuid: str, clat: np.ndarray, clon: np.ndarray):
        if clat.shape != clon.shape:
            raise ValueError(
                f"clat/clon shape mismatch: {clat.shape} vs {clon.shape}",
            )
        self.uuid = uuid
        self._clat = clat
        self._clon = clon
        points = _to_unit_sphere(clat, clon)
        self._tree = cKDTree(points)
        # Out-of-domain threshold: 1.5× max nearest-neighbour distance over a
        # sample of cells. Any in-mesh query is at most NN/2 from its cell
        # centre, so 1.5× NN_max is comfortably above all in-mesh distances
        # while still rejecting off-mesh points (which observed ≥ 80× higher).
        # Sphere-chord distance — same metric cKDTree.query returns.
        rng = np.random.default_rng(0)
        sample = rng.choice(len(points), min(2000, len(points)), replace=False)
        sample_dists, _ = self._tree.query(points[sample], k=2)
        self._max_query_distance = float(sample_dists[:, 1].max() * 1.5)

    @classmethod
    def from_files(cls, clat_path: Path, clon_path: Path) -> "UnstructuredGrid":
        clat, clat_uuid = _read_grid_values(clat_path)
        clon, clon_uuid = _read_grid_values(clon_path)
        if clat_uuid != clon_uuid:
            raise ValueError(
                f"uuidOfHGrid mismatch between {clat_path.name} ({clat_uuid}) "
                f"and {clon_path.name} ({clon_uuid})",
            )
        return cls(uuid=clat_uuid, clat=clat, clon=clon)

    def nearest(self, lat: float, lon: float) -> tuple[tuple[slice, ...], float, float]:
        """Return (point_slices, actual_lat, actual_lon).

        Raises OutOfDomainError if the kdtree's nearest cell is farther than
        the mesh's max cell-to-cell spacing — i.e. the query lies outside
        the mesh and we'd otherwise project onto a meaningless edge cell.
        """
        query = _to_unit_sphere(np.array([lat]), np.array([lon]))
        dist, idx = self._tree.query(query)
        if dist[0] > self._max_query_distance:
            raise OutOfDomainError(
                f"({lat}, {lon}) is outside mesh "
                f"(distance {dist[0]:.4f} > {self._max_query_distance:.4f})"
            )
        i = int(idx[0])
        return (slice(i, i + 1),), float(self._clat[i]), float(self._clon[i])


def _to_unit_sphere(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """(lat, lon) in degrees → 3D unit-sphere Cartesian. Monotonic proxy for
    great-circle distance; avoids cos(lat) distortion and antimeridian wrap."""
    lat_r = np.deg2rad(lat_deg)
    lon_r = np.deg2rad(lon_deg)
    cos_lat = np.cos(lat_r)
    return np.stack(
        [cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)],
        axis=-1,
    )


def _read_grid_values(grib_path: Path) -> tuple[np.ndarray, str]:
    """Read the values array + uuidOfHGrid from a single-message grid GRIB."""
    with open(grib_path, "rb") as f:
        msgid = eccodes.codes_grib_new_from_file(f)
        if msgid is None:
            raise ValueError(f"No GRIB messages in {grib_path}")
        try:
            values = eccodes.codes_get_array(msgid, "values")
            uuid = eccodes.codes_get(msgid, "uuidOfHGrid")
            return np.asarray(values, dtype=np.float64), uuid
        finally:
            eccodes.codes_release(msgid)


# -- Data classes --

@dataclass
class Trace:
    run_id: str
    model: str
    init_time: datetime | None  # None for analysis
    member_type: str
    member: int
    valid_times: list[str]
    values: list[float]


@dataclass
class ParamData:
    param: str
    unit: str
    wmo_short: str
    leveltype: str
    level: int
    lat: float
    lon: float
    traces: list[Trace]


@dataclass
class StepResult:
    run_id: str
    model: str
    valid_time: str
    member_type: str
    param: str
    values: list[float | None]  # 0-indexed, None for NaN


@dataclass
class RunExpected:
    model: str
    init_time: str | None
    valid_times: list[str]
    member_types: list[str]
    params: list[str]


class StreamResult:
    def __init__(self, lat, lon, params, expected, points, _stop_event):
        self.lat = lat
        self.lon = lon
        self.params: list[Param] = params
        self.expected = expected
        self.points = points
        self._stop_event = _stop_event

    def stop(self):
        self._stop_event.set()


class StreamFn(Protocol):
    """Native stream entry point. Reader._stream_native satisfies this;
    the derivation middleware in derivation.py takes one to wrap."""

    async def __call__(
        self,
        params: list[str],
        lat: float,
        lon: float,
        runs: list[Run],
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> "StreamResult": ...

    def stop(self):
        self._stop_event.set()


def _read_one_sync(
    file_path: Path, param: str, lat: float, lon: float,
    resolve_grid, nearest_cache: dict,
) -> list[float | None]:
    """Open one OM, read one cell across all members, return display-unit
    values. Called from worker threads via ``_READ_POOL``.

    The ``nearest_cache`` dict is shared across worker threads. Race
    semantics: two threads computing the same ``grid_id`` both produce
    the same ``cached`` tuple and both write it; CPython dict assignment
    is atomic at the bytecode level, so the last write wins with a
    value that's identical to the first -- safe without a lock.
    """
    reader = OmFileReader(str(file_path))
    try:
        grid_id, data_var = _om_grid_and_data(reader, param)
        cached = nearest_cache.get(grid_id)
        if cached is None:
            cached = resolve_grid(grid_id).nearest(lat, lon)
            nearest_cache[grid_id] = cached
        point_slices = cached[0]
        data = np.array(data_var[(*point_slices, slice(None))]).flatten()
        return [None if math.isnan(float(v)) else float(v) for v in data]
    finally:
        reader.close()


def _om_grid_and_data(reader: OmFileReader, param: str) -> tuple[str, OmFileReader]:
    """Extract grid ID and data variable from an OM file.

    OM files have a root group with 'grid' and 'unit' scalars and a 'data'
    array child. The param's display unit must agree with what
    :mod:`ecmwf_charts.param` declares — strict-by-design so that
    ingester/reader unit drift is loud rather than silent.
    """
    grid_id = reader.get_child_by_name("grid").read_scalar()
    data_var = reader.get_child_by_name("data")
    om_unit = reader.get_child_by_name("unit").read_scalar()
    expected_unit = Param.from_code(param).display_unit
    if om_unit != expected_unit:
        raise ValueError(
            f"Unit mismatch for {param}: OM file has {om_unit!r}, "
            f"expected {expected_unit!r}"
        )
    return grid_id, data_var


# -- Reader --

class Reader:
    def __init__(self, store: Store):
        self._store = store
        # Unified grid cache: grid_id → grid object (.nearest method).
        # Regular grids are pre-populated; unstructured grids loaded lazily.
        self._grids: dict[str, RegularGrid | UnstructuredGrid] = dict(GRID_REGISTRY)

    def _resolve_grid(self, grid_id: str) -> RegularGrid | UnstructuredGrid:
        """Look up or lazily load a grid by ID."""
        if grid_id not in self._grids:
            if grid_id not in _UNSTRUCTURED_GRIDS:
                raise ValueError(f"Unknown grid: {grid_id}")
            model_dir = _UNSTRUCTURED_GRIDS[grid_id]
            grid_dir = _GRIDS_DIR / model_dir
            self._grids[grid_id] = UnstructuredGrid.from_files(
                grid_dir / "clat.grib2",
                grid_dir / "clon.grib2",
            )
        return self._grids[grid_id]

    async def read(
        self, param: str, lat: float, lon: float, runs: list[Run] | None = None,
        *, since: datetime | None = None, until: datetime | None = None,
    ) -> ParamData:
        """Read all traces for a param at a location across the given runs."""
        if runs is None:
            runs = self._store.list_runs()

        result = await self.stream([param], lat, lon, runs, since=since, until=until)
        result.stop()  # read what's on disk now, don't poll

        # Collect step results and reshape into per-member traces
        run_by_id = {r.id: r for r in runs}
        member_data: dict[tuple[str, int, str], dict[str, float]] = {}  # (run_id, member, mt) → {valid_time: val}
        async for sr in result.points:
            for m, val in enumerate(sr.values):
                if val is None:
                    continue
                key = (sr.run_id, m, sr.member_type)
                if key not in member_data:
                    member_data[key] = {}
                member_data[key][sr.valid_time] = val

        all_traces = []
        for (run_id, member_num, mt), time_vals in sorted(member_data.items()):
            sorted_times = sorted(time_vals.keys())
            run = run_by_id[run_id]
            all_traces.append(Trace(
                run_id=run_id,
                model=run.model,
                init_time=run.init_time,
                member_type=mt,
                member=member_num,
                valid_times=sorted_times,
                values=[time_vals[t] for t in sorted_times],
            ))

        [p_meta] = result.params  # read() passes one param; one is what we get back
        return ParamData(
            param=param,
            unit=p_meta.display_unit,
            wmo_short=p_meta.wmo_short,
            leveltype=p_meta.leveltype,
            level=p_meta.level,
            lat=result.lat,
            lon=result.lon,
            traces=all_traces,
        )

    async def stream(
        self,
        params: list[str],
        lat: float,
        lon: float,
        runs: list[Run],
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> StreamResult:
        """Stream point data incrementally with derivation applied.

        Derivation is the default at this boundary: callers receive
        StepResults for any requested param the model serves natively OR
        can be derived from natives via a recipe (e.g. AROME's 2d from
        2t+2r). The native primitive is ``_stream_native``.
        """
        # Lazy import to break the static cycle (derivation imports
        # reader's data classes; reader holds the public stream entry).
        from ecmwf_charts.derivation import derived_stream
        return await derived_stream(
            self._stream_native, params, lat, lon, runs,
            since=since, until=until,
        )

    async def _stream_native(
        self,
        params: list[str],
        lat: float,
        lon: float,
        runs: list[Run],
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> StreamResult:
        """Native point data stream — fetches only registered OM files for
        the given params, no derivation. The public ``stream`` wraps this
        with the derivation middleware."""
        # Precompute expected set and grid for initial metadata
        nearest_cache: dict[str, tuple[tuple[slice, ...], float, float]] = {}
        actual_lat, actual_lon = lat, lon
        expected: dict[str, RunExpected] = {}

        for run in runs:
            if run.model not in _MODEL_DEFAULT_GRID:
                log.warning("[stream] Unknown grid for model %s, skipping", run.model)
                continue
            default_grid = _MODEL_DEFAULT_GRID[run.model]
            if default_grid not in nearest_cache:
                try:
                    nearest_cache[default_grid] = self._resolve_grid(default_grid).nearest(lat, lon)
                except OutOfDomainError as e:
                    log.info("[stream] %s outside %s domain, skipping: %s",
                             run.id, default_grid, e)
                    nearest_cache[default_grid] = None
            if nearest_cache[default_grid] is None:
                continue
            _, actual_lat, actual_lon = nearest_cache[default_grid]
            if run.init_time is None and since is None:
                raise ValueError(f"Analysis run {run.id} requires since parameter")
            run_since = since or run.init_time
            valid_times, member_types = expected_for_run(
                run, since=run_since, until=until,
            )
            # Union of per-mt natives so a param is kept if any of the
            # run's buckets serves it (per-mt expected pruning is handled
            # upstream in the derivation middleware).
            run_native: set[str] = set()
            for mt in member_types:
                run_native |= stored_params(run.model, mt)
            expected[run.id] = RunExpected(
                model=run.model,
                init_time=run.init_time.isoformat() if run.init_time else None,
                valid_times=valid_times, member_types=member_types,
                params=[p for p in params if p in run_native],
            )

        # Filter runs to only those with known grids
        runs = [r for r in runs if r.id in expected]

        params_meta = [Param.from_code(p) for p in params]
        expected_keys = {
            (run.id, vt, mt, param)
            for run in runs
            for vt in expected[run.id].valid_times
            for mt in expected[run.id].member_types
            for param in expected[run.id].params
        }

        stop_event = asyncio.Event()

        runs_str = ",".join(r.id for r in runs)
        params_str = ",".join(params)
        log.info("[stream] started %s params=%s — %d expected",
                 runs_str, params_str, len(expected_keys))

        async def _points():
            sent: set[tuple[str, str, str, str]] = set()
            inflight: dict[tuple[str, str, str, str], asyncio.Future] = {}
            run_by_id = {r.id: r for r in runs}
            loop = asyncio.get_running_loop()
            n_files = 0
            t0 = time.perf_counter()
            iteration = 0
            first_yield_logged = False
            log.info("[stream-instr] entered _points, expected=%d", len(expected_keys))
            try:
                while True:
                    iteration += 1
                    submit_t0 = time.perf_counter()
                    submitted_this_iter = 0
                    log.info("[stream-instr] iter %d submit phase start, sent=%d, inflight=%d",
                             iteration, len(sent), len(inflight))
                    # Submit any newly-pending forecasts to the worker pool.
                    # Tasks already in flight or already sent are skipped.
                    for run in runs:
                        for param in params:
                            # Count futures we've already submitted that
                            # haven't completed yet. Workers are processing
                            # at most _READ_POOL._max_workers of these at
                            # once; the rest are queued. Either way, that's
                            # the concurrent pressure the SQLite call sees.
                            in_flight_before_sql = sum(
                                1 for f in inflight.values() if not f.done()
                            )
                            running = min(in_flight_before_sql, _READ_POOL._max_workers)
                            sql_t0 = time.perf_counter()
                            forecasts = list(self._store.get_forecasts(run, param))
                            sql_ms = (time.perf_counter() - sql_t0) * 1000
                            log.info("[stream-instr] get_forecasts(%s, %s) -> %d rows in %.1fms "
                                     "(workers running~%d, queued+running=%d)",
                                     run.id, param, len(forecasts), sql_ms,
                                     running, in_flight_before_sql)
                            for fc in forecasts:
                                key = (run.id, fc.valid_time, fc.member_type.value, param)
                                if key in sent or key in inflight or key not in expected_keys:
                                    continue
                                inflight[key] = loop.run_in_executor(
                                    _READ_POOL, _read_one_sync,
                                    fc.file_path, param, lat, lon,
                                    self._resolve_grid, nearest_cache,
                                )
                                submitted_this_iter += 1
                    submit_elapsed = time.perf_counter() - submit_t0
                    log.info("[stream-instr] iter %d submit phase end: submitted=%d, "
                             "inflight=%d, took %.3fs",
                             iteration, submitted_this_iter, len(inflight), submit_elapsed)

                    # Drain the whole batch we just submitted before
                    # re-polling the store. Workers run in parallel; we
                    # yield results as they complete (out-of-order vs
                    # valid_time is fine -- consumers re-sort).
                    drain_t0 = time.perf_counter()
                    wait_calls = 0
                    while inflight:
                        wait_t0 = time.perf_counter()
                        wait_calls += 1
                        done, _ = await asyncio.wait(
                            list(inflight.values()),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        wait_elapsed = time.perf_counter() - wait_t0
                        if wait_calls <= 3 or wait_calls % 50 == 0:
                            log.info("[stream-instr] wait #%d: %d done out of %d in flight, "
                                     "took %.3fs",
                                     wait_calls, len(done), len(inflight), wait_elapsed)
                        key_for = {f: k for k, f in inflight.items()}
                        for fut in done:
                            key = key_for[fut]
                            del inflight[key]
                            try:
                                values = fut.result()
                            except Exception:
                                log.exception("[stream] read failed for %s", key)
                                sent.add(key)
                                continue
                            sent.add(key)
                            n_files += 1
                            if not first_yield_logged:
                                log.info("[stream-instr] FIRST YIELD at t+%.3fs (key=%s)",
                                         time.perf_counter() - t0, key)
                                first_yield_logged = True
                            elif n_files % 200 == 0:
                                log.info("[stream-instr] yielded %d at t+%.3fs",
                                         n_files, time.perf_counter() - t0)
                            run_id, vt, mt, param = key
                            yield StepResult(
                                run_id=run_id,
                                model=run_by_id[run_id].model,
                                valid_time=vt,
                                member_type=mt,
                                param=param,
                                values=values,
                            )
                    log.info("[stream-instr] iter %d drain done: %d wait calls, took %.3fs, "
                             "total yielded=%d",
                             iteration, wait_calls,
                             time.perf_counter() - drain_t0, n_files)

                    if sent == expected_keys or stop_event.is_set():
                        log.info("[stream-instr] terminating: sent==expected=%s, stop=%s",
                                 sent == expected_keys, stop_event.is_set())
                        break
                    log.info("[stream-instr] iter %d sleeping 1s (sent=%d/%d)",
                             iteration, len(sent), len(expected_keys))
                    await asyncio.sleep(1)
            finally:
                # Cancel any inflight reads so an early break (stop_event
                # set, consumer disconnects) doesn't leave the pool churning
                # on work no one is listening for. cancel() succeeds for
                # queued-but-not-started reads; at most max_workers stragglers
                # finish naturally because Python can't preempt a thread.
                for fut in inflight.values():
                    fut.cancel()
                elapsed = time.perf_counter() - t0
                status = "done" if sent == expected_keys else "stopped"
                log.info("[stream] %s params=%s: %s in %.3fs (%d/%d files)",
                         runs_str, params_str, status, elapsed,
                         n_files, len(expected_keys))

        return StreamResult(
            lat=actual_lat,
            lon=actual_lon,
            params=params_meta,
            expected=expected,
            points=_points(),
            _stop_event=stop_event,
        )


