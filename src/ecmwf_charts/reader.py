"""Read point data from GRIB files in the store.

The reader extracts forecast traces for a given param and location.
A trace is a time series of values from one ensemble member of one run.
The reader doesn't know about charts or styling — it returns structured
data that the API layer converts for web consumers.

Expects GRIB files with grid_simple packing for fast point extraction
(~0.2ms/message vs ~5ms for CCSDS). The ingester is responsible for
re-encoding at download time.

Grid-type dispatch: for regular grids (regular_ll, regular_gg, etc.)
eccodes.codes_grib_find_nearest computes the cell index from the GRIB
metadata directly. For unstructured grids (DWD ICON's icosahedral mesh)
the GRIB carries no coordinates — we load the clat/clon description
shipped in the repo under ``grids/{model}/`` and build a KDTree.
"""

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import math
from dataclasses import dataclass

import eccodes
import numpy as np
from omfiles import OmFileReader
from scipy.spatial import cKDTree

from ecmwf_charts.store import ForecastFile, GribMessage, Run, Store

_GRIDS_DIR = Path(__file__).parent / "grids"

# Expected uuidOfHGrid for each model's shipped grid files. Refresh these
# alongside the clat/clon GRIBs if DWD ever publishes a new mesh (once
# every few years). A mismatch against a forecast's uuidOfHGrid raises.
_EXPECTED_GRID_UUID = {
    "icon-d2": "c6b12daa91ad64045b26c1b6452a2a20",
}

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


GRID_0_25 = RegularGrid(ni=1440, nj=721, lat0=90.0, lon0=180.0, dlat=0.25, dlon=0.25)

_MODEL_GRID: dict[str, RegularGrid] = {
    "ifs": GRID_0_25,
    "aifs-ens": GRID_0_25,
    "aifs-single": GRID_0_25,
}

# Models not in _MODEL_GRID use unstructured grids (shipped clat/clon + KDTree).


# (offset, scale, unit) — result = (raw + offset) * scale
CONVERSIONS = {
    "2t":  (-273.15, 1.0,    "°C"),
    "2d":  (-273.15, 1.0,    "°C"),
    "skt": (-273.15, 1.0,    "°C"),
    "10u": (0.0,     1.0,    "m/s"),
    "10v": (0.0,     1.0,    "m/s"),
    "tp":  (0.0,     1000.0, "mm"),
    "tcc": (0.0,     100.0,  "%"),
}

# DWD unstructured-grid halo cells (outside the forecast domain) carry
# this sentinel in their values array. We convert to NaN at read time.
MISSING_VALUE = 9999.0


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


# -- Point extraction --

def _extract_at_offsets(
    file_path: str, messages: list[GribMessage], grid_index: int,
) -> dict[int, float]:
    """Extract one value per member by seeking to known byte offsets.

    Halo cells (DWD unstructured grids) carry MISSING_VALUE — convert to NaN.
    """
    values = {}
    with open(file_path, "rb") as f:
        for msg in messages:
            f.seek(msg.offset)
            msgid = eccodes.codes_grib_new_from_file(f)
            if msgid is None:
                continue
            try:
                v = eccodes.codes_get_double_element(msgid, "values", grid_index)
                values[msg.member] = float("nan") if v == MISSING_VALUE else v
            finally:
                eccodes.codes_release(msgid)
    return values


# -- Data classes --

@dataclass
class Trace:
    model: str
    init_time: str  # ISO format
    member_type: str  # "cf" or "pf"
    member: int
    steps: list[int]
    values: list[float]


@dataclass
class ParamData:
    param: str
    unit: str
    lat: float
    lon: float
    traces: list[Trace]


# -- Reader --

class Reader:
    def __init__(self, store: Store):
        self._store = store
        self._grids: dict[str, UnstructuredGrid] = {}  # by uuidOfHGrid

    def _get_unstructured(self, model: str, forecast_uuid: str) -> UnstructuredGrid:
        expected = _EXPECTED_GRID_UUID[model]
        if forecast_uuid != expected:
            raise RuntimeError(
                f"Grid UUID mismatch for model {model}: forecast says "
                f"{forecast_uuid}, expected {expected}. The shipped "
                f"grids/{model}/ files need refreshing.",
            )
        if model not in self._grids:
            grid_dir = _GRIDS_DIR / model
            self._grids[model] = UnstructuredGrid.from_files(
                grid_dir / "clat.grib2",
                grid_dir / "clon.grib2",
            )
        return self._grids[model]

    def _nearest(
        self, model: str, lat: float, lon: float,
    ) -> tuple[tuple[slice, ...], float, float]:
        """Point slices from hardcoded grid specs (OM path). No file I/O."""
        if model in _MODEL_GRID:
            return _MODEL_GRID[model].nearest(lat, lon)

        if model in _EXPECTED_GRID_UUID:
            grid = self._get_unstructured(model, _EXPECTED_GRID_UUID[model])
            return grid.nearest(lat, lon)

        raise ValueError(f"Unknown grid for model {model}")

    def read(self, param: str, lat: float, lon: float, runs: list[Run] | None = None) -> ParamData:
        """Read all traces for a param at a location across the given runs."""
        if runs is None:
            runs = self._store.list_runs()

        _, _, unit = CONVERSIONS.get(param, (0.0, 1.0, ""))

        grid_cache: dict[str, tuple[tuple[slice, ...], float, float]] = {}
        all_traces = []
        actual_lat, actual_lon = lat, lon

        for run in runs:
            member_data, actual_lat, actual_lon = self._read_run(
                run, param, lat, lon, grid_cache,
            )
            if member_data is None:
                continue

            for (mt, member_num), step_vals in sorted(member_data.items()):
                sorted_steps = sorted(step_vals.keys())
                all_traces.append(Trace(
                    model=run.model,
                    init_time=run.init_time.isoformat(),
                    member_type=mt,
                    member=member_num,
                    steps=sorted_steps,
                    values=[step_vals[s] for s in sorted_steps],
                ))

        return ParamData(
            param=param,
            unit=unit,
            lat=actual_lat,
            lon=actual_lon,
            traces=all_traces,
        )

    def _read_run(
        self,
        run: Run,
        param: str,
        lat: float,
        lon: float,
        grid_cache: dict[str, tuple[tuple[slice, ...], float, float]],
    ) -> tuple[dict[tuple[str, int], dict[int, float]] | None, float, float]:
        """Read one run. Tries OM path first, falls back to GRIB."""
        # Try OM path
        forecasts = self._store.get_forecasts(run, param)
        if forecasts:
            return self._read_run_om(run, forecasts, lat, lon, grid_cache)

        # Fall back to GRIB path
        return self._read_run_grib(run, param, lat, lon)

    def _read_run_om(
        self,
        run: Run,
        forecasts: list[ForecastFile],
        lat: float,
        lon: float,
        grid_cache: dict[str, tuple[tuple[slice, ...], float, float]],
    ) -> tuple[dict[tuple[str, int], dict[int, float]] | None, float, float]:
        if run.model not in grid_cache:
            grid_cache[run.model] = self._nearest(run.model, lat, lon)
        point_slices, actual_lat, actual_lon = grid_cache[run.model]

        member_data: dict[tuple[str, int], dict[int, float]] = {}
        t0 = time.perf_counter()
        for fc in forecasts:
            if not fc.file_path.exists():
                log.warning("[read] %s %s: missing %s, skipping",
                            run.model, run.init_time.strftime("%Hz"), fc.file_path.name)
                continue
            reader = OmFileReader(str(fc.file_path))
            data = np.array(reader[(*point_slices, slice(None))]).flatten()
            reader.close()
            for m in range(len(data)):
                val = float(data[m])
                if not math.isnan(val):
                    key = (fc.member_type.value, m)
                    if key not in member_data:
                        member_data[key] = {}
                    member_data[key][fc.step] = val
        t_read = time.perf_counter() - t0

        log.info(
            "[read] %s %s param=%s: %.0fms (%d om files)",
            run.model, run.init_time.strftime("%Hz"), forecasts[0].param,
            t_read * 1000, len(forecasts),
        )
        return member_data, actual_lat, actual_lon

    def _read_run_grib(
        self,
        run: Run,
        param: str,
        lat: float,
        lon: float,
    ) -> tuple[dict[tuple[str, int], dict[int, float]] | None, float, float]:
        t0 = time.perf_counter()
        file_msgs = self._store.get_files_with_messages(run, param)
        t_db = time.perf_counter() - t0

        if not file_msgs:
            return None, lat, lon

        offset, scale, _ = CONVERSIONS.get(param, (0.0, 1.0, ""))
        n_files = len(file_msgs)
        n_messages = sum(len(fm.messages) for fm in file_msgs)

        # GRIB path always uses eccodes for grid indexing — the file carries
        # its own grid metadata, which may differ from the hardcoded spec
        # (e.g. test fixtures with toy grids).
        grib_grid_index: tuple[int, float, float] | None = None

        member_data: dict[tuple[str, int], dict[int, float]] = {}
        t1 = time.perf_counter()
        for fm in file_msgs:
            if grib_grid_index is None:
                grib_grid_index = self._nearest_index_from_grib(
                    str(fm.file_path), run.model, lat, lon,
                )
            grid_idx, actual_lat, actual_lon = grib_grid_index
            values = _extract_at_offsets(str(fm.file_path), fm.messages, grid_idx)

            for member_num, val in values.items():
                key = (fm.member_type.value, member_num)
                if key not in member_data:
                    member_data[key] = {}
                member_data[key][fm.step] = (val + offset) * scale
        t_read = time.perf_counter() - t1

        log.info(
            "[read] %s %s param=%s: db=%.0fms read=%.0fms "
            "(%d files, %d messages, %.2fms/msg)",
            run.model, run.init_time.strftime("%Hz"), param,
            t_db * 1000, t_read * 1000,
            n_files, n_messages, t_read * 1000 / n_messages if n_messages else 0,
        )
        return member_data, actual_lat, actual_lon

    def _nearest_index_from_grib(
        self, file_path: str, model: str, lat: float, lon: float,
    ) -> tuple[int, float, float]:
        """Grid index from GRIB file metadata via eccodes."""
        with open(file_path, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            if msgid is None:
                raise ValueError(f"No GRIB messages in {file_path}")
            try:
                grid_type = eccodes.codes_get(msgid, "gridType")
                if grid_type == "unstructured_grid":
                    uuid = eccodes.codes_get(msgid, "uuidOfHGrid")
                    grid = self._get_unstructured(model, uuid)
                    slices, actual_lat, actual_lon = grid.nearest(lat, lon)
                    return slices[0].start, actual_lat, actual_lon
                n = eccodes.codes_grib_find_nearest(msgid, lat, lon)[0]
                return n["index"], n["lat"], n["lon"]
            finally:
                eccodes.codes_release(msgid)
