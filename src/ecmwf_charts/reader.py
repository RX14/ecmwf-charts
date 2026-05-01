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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import eccodes
import numpy as np
from omfiles import OmFileReader
from scipy.spatial import cKDTree

from ecmwf_charts.products import expected_for_run
from ecmwf_charts.store import ForecastFile, Run, Store

_GRIDS_DIR = Path(__file__).parent / "grids"

log = logging.getLogger(__name__)


# -- Regular lat-lon grid spec (0.25°, shared by all ECMWF models) --

@dataclass(frozen=True)
class RegularGrid:
    ni: int     # points per parallel (longitude)
    nj: int     # points per meridian (latitude)
    lat0: float # latitude of first grid point (north)
    lon0: float # longitude of first grid point
    dlat: float # latitude increment (positive, north→south)
    dlon: float # longitude increment

    def nearest(self, lat: float, lon: float) -> tuple[tuple[slice, ...], float, float]:
        """Return (point_slices, actual_lat, actual_lon).

        point_slices can index a [ny, nx, ...] array directly.
        """
        row = round((self.lat0 - lat) / self.dlat)
        row = max(0, min(self.nj - 1, row))
        col = round((lon - self.lon0) / self.dlon) % self.ni
        actual_lat = self.lat0 - row * self.dlat
        actual_lon = (self.lon0 + col * self.dlon) % 360
        if actual_lon > 180:
            actual_lon -= 360
        return (slice(row, row + 1), slice(col, col + 1)), actual_lat, actual_lon


GRID_REGISTRY: dict[str, RegularGrid] = {
    "ecmwf_0.25_180":         RegularGrid(ni=1440, nj=721, lat0=90.0, lon0=180.0, dlat=0.25, dlon=0.25),
    "ecmwf_0.25_0":           RegularGrid(ni=1440, nj=721, lat0=90.0, lon0=0.0,   dlat=0.25, dlon=0.25),
    "meteofrance_eurw1s100":  RegularGrid(ni=2801, nj=1791, lat0=55.4, lon0=348.0, dlat=0.01, dlon=0.01),
}

# Grid ID for shipped unstructured grids (uuid → model directory name).
# The grid files live at grids/{model}/clat.grib2 and clon.grib2.
_UNSTRUCTURED_GRIDS: dict[str, str] = {
    "c6b12daa91ad64045b26c1b6452a2a20": "icon-d2",
}

# Fallback for old OM files without a grid scalar
_MODEL_DEFAULT_GRID: dict[str, str] = {
    "ifs":          "ecmwf_0.25_180",
    "aifs":         "ecmwf_0.25_180",
    "icon-d2":      "c6b12daa91ad64045b26c1b6452a2a20",
    "icon-d2-ruc":  "c6b12daa91ad64045b26c1b6452a2a20",
    "arome-france": "meteofrance_eurw1s100",
}


# OM files store meteorological display units — the reader is pass-through.
PARAM_UNITS = {
    "2t": "°C", "2d": "°C", "skt": "°C",
    "10u": "m/s", "10v": "m/s",
    "tp": "mm", "tcc": "%",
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
        self._tree = cKDTree(_to_unit_sphere(clat, clon))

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

        point_slices can index a [n_cells, ...] array directly.
        """
        query = _to_unit_sphere(np.array([lat]), np.array([lon]))
        _, idx = self._tree.query(query)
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


class StreamResult:
    def __init__(self, lat, lon, units, expected, points, _stop_event):
        self.lat = lat
        self.lon = lon
        self.units = units
        self.expected = expected
        self.points = points
        self._stop_event = _stop_event

    def stop(self):
        self._stop_event.set()


def _om_grid_and_data(reader: OmFileReader, model: str, param: str = "") -> tuple[str, OmFileReader]:
    """Extract grid ID and data variable from an OM file.

    New files have a root group with 'grid' scalar and 'data' array children.
    Old files have the data array as root — fall back to model default grid.
    """
    try:
        grid_id = reader.get_child_by_name("grid").read_scalar()
        data_var = reader.get_child_by_name("data")
        om_unit = reader.get_child_by_name("unit").read_scalar()
        expected_unit = PARAM_UNITS.get(param)
        if expected_unit and om_unit != expected_unit:
            raise ValueError(
                f"Unit mismatch for {param}: OM file has {om_unit!r}, expected {expected_unit!r}"
            )
    except ValueError:
        if model not in _MODEL_DEFAULT_GRID:
            raise ValueError(f"No grid metadata and no default for model {model}")
        grid_id = _MODEL_DEFAULT_GRID[model]
        data_var = reader  # root is the data array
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

        return ParamData(
            param=param,
            unit=result.units.get(param, ""),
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
        """Stream point data incrementally, polling for new steps until done."""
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
                nearest_cache[default_grid] = self._resolve_grid(default_grid).nearest(lat, lon)
            _, actual_lat, actual_lon = nearest_cache[default_grid]
            if run.init_time is None and since is None:
                raise ValueError(f"Analysis run {run.id} requires since parameter")
            run_since = since or run.init_time
            valid_times, member_types = expected_for_run(
                run, since=run_since, until=until,
            )
            expected[run.id] = RunExpected(
                model=run.model,
                init_time=run.init_time.isoformat() if run.init_time else None,
                valid_times=valid_times, member_types=member_types,
            )

        # Filter runs to only those with known grids
        runs = [r for r in runs if r.id in expected]

        units = {p: PARAM_UNITS.get(p, "") for p in params}
        expected_keys = {
            (run.id, vt, mt, param)
            for run in runs
            for vt in expected[run.id].valid_times
            for mt in expected[run.id].member_types
            for param in params
        }

        stop_event = asyncio.Event()

        runs_str = ",".join(r.id for r in runs)
        params_str = ",".join(params)
        log.info("[stream] started %s params=%s — %d expected",
                 runs_str, params_str, len(expected_keys))

        async def _points():
            sent: set[tuple[str, str, str, str]] = set()
            n_files = 0
            t0 = time.perf_counter()
            try:
                while True:
                    pending: list[tuple[str, Run, str, ForecastFile]] = []
                    for run in runs:
                        for param in params:
                            for fc in self._store.get_forecasts(run, param):
                                key = (run.id, fc.valid_time, fc.member_type.value, param)
                                if key in sent or key not in expected_keys:
                                    continue
                                pending.append((fc.valid_time, run, param, fc))
                    pending.sort(key=lambda t: t[0])

                    found_new = False
                    for _, run, param, fc in pending:
                        key = (run.id, fc.valid_time, fc.member_type.value, param)
                        if not fc.file_path.exists():
                            log.warning("[stream] %s: missing %s, skipping",
                                        run.id, fc.file_path.name)
                            sent.add(key)
                            found_new = True
                            continue
                        reader = OmFileReader(str(fc.file_path))
                        grid_id, data_var = _om_grid_and_data(reader, run.model, param)
                        if grid_id not in nearest_cache:
                            nearest_cache[grid_id] = self._resolve_grid(grid_id).nearest(lat, lon)
                        point_slices = nearest_cache[grid_id][0]
                        data = np.array(data_var[(*point_slices, slice(None))]).flatten()
                        reader.close()
                        n_files += 1
                        values = [None if math.isnan(float(v)) else float(v) for v in data]
                        yield StepResult(
                            run_id=run.id,
                            model=run.model,
                            valid_time=fc.valid_time,
                            member_type=fc.member_type.value,
                            param=param,
                            values=values,
                        )
                        sent.add(key)
                        found_new = True
                        await asyncio.sleep(0)  # yield to event loop between reads
                    if sent == expected_keys or stop_event.is_set():
                        break
                    if not found_new:
                        await asyncio.sleep(1)
            finally:
                elapsed = time.perf_counter() - t0
                status = "done" if sent == expected_keys else "stopped"
                log.info("[stream] %s params=%s: %s in %.3fs (%d/%d files)",
                         runs_str, params_str, status, elapsed,
                         n_files, len(expected_keys))

        return StreamResult(
            lat=actual_lat,
            lon=actual_lon,
            units=units,
            expected=expected,
            points=_points(),
            _stop_event=stop_event,
        )


