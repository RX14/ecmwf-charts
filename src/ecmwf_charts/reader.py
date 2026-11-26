"""Read point data from OM files in the store.

The reader extracts forecast traces for a given param and location.
It returns structured data that the API layer converts for web consumers.

Grid-type dispatch: for regular grids the cell index is computed from
hardcoded grid specs. For unstructured grids (DWD ICON's icosahedral
mesh) we load the clat/clon description shipped in the repo under
``grids/{model}/`` and build a KDTree.
"""

import asyncio
import functools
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
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree

from ecmwf_charts.param import Param

from ecmwf_charts.offices import expected_for_run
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


# -- Grid specs --
#
# Three grid kinds, one ``Grid`` protocol so they're uniformly typed
# (``dict[str, Grid]``, ``_resolve_grid -> Grid``):
#
#   * lat/lon grid  (``LatLonGrid``)      -- regular in lon/lat degrees
#   * LAEA grid     (``LAEAGrid``)        -- regular in Lambert Azimuthal
#                                            Equal Area x/y metres
#   * unstructured grid (``UnstructuredGrid``) -- a flat cell-index mesh
#
# The first two are "regular" (a rectangular ni×nj array addressed by
# row/col); the third is a flat list of cells addressed by one index. That
# topological split is the only thing consumers dispatch on -- the OM
# storage layout in the ingester -- and it's an ``isinstance`` there, not a
# method here, because chunk sizes/compression are storage concerns, not
# geometry.

class OutOfDomainError(ValueError):
    """A query point lies outside a grid's covered domain."""


class Grid(Protocol):
    """A grid maps a (lat, lon) query to a stored cell.

    ``nearest`` returns ``(point_slices, actual_lat, actual_lon)``: the
    slices index the OM ``data`` array's spatial axes (2D ``(row, col)`` for
    regular grids, 1D ``(cell,)`` for unstructured), and the actual lat/lon
    are the chosen cell's centre. Raises ``OutOfDomainError`` off-domain.
    """

    def nearest(self, lat: float, lon: float) -> tuple[tuple[slice, ...], float, float]:
        ...


@dataclass(frozen=True)
class LatLonGrid:
    """Regular grid in lon/lat degrees (ECMWF, CMC, Met Office global)."""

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


# -- LAEA grid spec --

@functools.lru_cache(maxsize=None)
def _laea_transformers(
    lat0: float, lon0: float, semi_major: float, semi_minor: float,
) -> tuple[Transformer, Transformer]:
    """(forward, inverse) transformers for a LAEA grid, cached per
    projection so the ~ms CRS build happens once per distinct grid.
    Forward maps (lon, lat) → (x, y) metres; inverse the reverse. Both
    are ``always_xy`` so coordinate order is (x/lon, y/lat) throughout."""
    crs = CRS.from_proj4(
        f"+proj=laea +lat_0={lat0} +lon_0={lon0} +x_0=0 +y_0=0 "
        f"+a={semi_major} +b={semi_minor} +units=m +no_defs"
    )
    return (
        Transformer.from_crs("EPSG:4326", crs, always_xy=True),
        Transformer.from_crs(crs, "EPSG:4326", always_xy=True),
    )


@dataclass(frozen=True)
class LAEAGrid:
    """Regular grid on a Lambert Azimuthal Equal Area projection — the Met
    Office UK models (UKV, MOGREPS-UK).

    Regular in (x, y) metre space, so nearest-cell is a forward projection
    of the query point followed by the same round-to-index math as
    LatLonGrid; the returned actual lat/lon comes from inverse-projecting
    the chosen cell centre. ``ni``/``nj`` mirror LatLonGrid (x → ni,
    y → nj) so the ``[nj, ni, members]`` OM layout in ``_write_om`` applies
    unchanged, and the data variable's ``(projection_y, projection_x)`` dim
    order maps straight onto ``(row, col)``. Named for the one projection we
    carry today; a second projection would get its own class (or motivate a
    generic one) rather than being pre-generalised here.
    """

    ni: int          # points along x (projection_x_coordinate)
    nj: int          # points along y (projection_y_coordinate)
    x0: float        # first cell centre, x (metres)
    y0: float        # first cell centre, y (metres)
    dx: float        # x spacing (metres, positive: x increases with index)
    dy: float        # y spacing (metres, positive: y increases with index)
    lat0: float      # projection origin latitude
    lon0: float      # projection origin longitude
    semi_major: float
    semi_minor: float

    def nearest(self, lat: float, lon: float) -> tuple[tuple[slice, ...], float, float]:
        """Return (point_slices, actual_lat, actual_lon).

        Raises OutOfDomainError if the point projects outside the grid's
        x/y extent — i.e. outside the UK domain, so a continental-European
        query is correctly rejected. The reader handles that per-run the
        same way it handles the unstructured mesh's off-mesh rejection.
        """
        fwd, inv = _laea_transformers(
            self.lat0, self.lon0, self.semi_major, self.semi_minor,
        )
        x, y = fwd.transform(lon, lat)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise OutOfDomainError(f"({lat}, {lon}) does not project onto the grid")
        col = round((x - self.x0) / self.dx)
        row = round((y - self.y0) / self.dy)
        if not (0 <= row < self.nj and 0 <= col < self.ni):
            raise OutOfDomainError(
                f"({lat}, {lon}) is outside grid (ni={self.ni}, nj={self.nj})"
            )
        actual_lon, actual_lat = inv.transform(
            self.x0 + col * self.dx, self.y0 + row * self.dy,
        )
        return (slice(row, row + 1), slice(col, col + 1)), actual_lat, actual_lon


# -- Unstructured (cell-index mesh) grid spec --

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


class UnstructuredGrid:
    """Nearest-cell lookup over an icosahedral / unstructured mesh (DWD ICON).

    Lazy: construction is cheap (it just records the shipped grid directory),
    and the ~500k-cell KDTree is built on the first ``nearest`` call and
    cached (tens of ms). That laziness is what lets an unstructured grid sit
    in GRID_REGISTRY alongside the regular grids without paying the mesh load
    at import; registry instances are process-singletons, so the tree builds
    once. ``from_files`` is the eager path (used by tests), preloading the
    clat/clon arrays directly.
    """

    def __init__(
        self, uuid: str, grid_dir: Path | None = None,
        *, clat: np.ndarray | None = None, clon: np.ndarray | None = None,
    ):
        self.uuid = uuid
        self._grid_dir = grid_dir     # lazy source: {dir}/clat.grib2, clon.grib2
        self._clat = clat             # preloaded (from_files) or filled lazily
        self._clon = clon
        self._tree: cKDTree | None = None
        self._max_query_distance = 0.0

    @classmethod
    def from_files(cls, clat_path: Path, clon_path: Path) -> "UnstructuredGrid":
        clat, clat_uuid = _read_grid_values(clat_path)
        clon, clon_uuid = _read_grid_values(clon_path)
        if clat_uuid != clon_uuid:
            raise ValueError(
                f"uuidOfHGrid mismatch between {clat_path.name} ({clat_uuid}) "
                f"and {clon_path.name} ({clon_uuid})",
            )
        return cls(clat_uuid, clat=clat, clon=clon)

    def _ensure_tree(self) -> None:
        """Build (once) the KDTree and out-of-domain threshold, loading the
        clat/clon meshes from ``grid_dir`` if they weren't preloaded."""
        if self._tree is not None:
            return
        if self._clat is None or self._clon is None:
            clat, clat_uuid = _read_grid_values(self._grid_dir / "clat.grib2")
            clon, clon_uuid = _read_grid_values(self._grid_dir / "clon.grib2")
            if clat_uuid != clon_uuid:
                raise ValueError(
                    f"uuidOfHGrid mismatch in {self._grid_dir} "
                    f"({clat_uuid} vs {clon_uuid})",
                )
            self._clat, self._clon = clat, clon
        if self._clat.shape != self._clon.shape:
            raise ValueError(
                f"clat/clon shape mismatch: {self._clat.shape} vs {self._clon.shape}",
            )
        points = _to_unit_sphere(self._clat, self._clon)
        tree = cKDTree(points)
        # Out-of-domain threshold: 1.5× max nearest-neighbour distance over a
        # sample of cells. Any in-mesh query is at most NN/2 from its cell
        # centre, so 1.5× NN_max is comfortably above all in-mesh distances
        # while still rejecting off-mesh points (which observed ≥ 80× higher).
        # Sphere-chord distance — same metric cKDTree.query returns.
        rng = np.random.default_rng(0)
        sample = rng.choice(len(points), min(2000, len(points)), replace=False)
        sample_dists, _ = tree.query(points[sample], k=2)
        self._max_query_distance = float(sample_dists[:, 1].max() * 1.5)
        self._tree = tree

    def nearest(self, lat: float, lon: float) -> tuple[tuple[slice, ...], float, float]:
        """Return (point_slices, actual_lat, actual_lon).

        Raises OutOfDomainError if the kdtree's nearest cell is farther than
        the mesh's max cell-to-cell spacing — i.e. the query lies outside
        the mesh and we'd otherwise project onto a meaningless edge cell.
        """
        self._ensure_tree()
        query = _to_unit_sphere(np.array([lat]), np.array([lon]))
        dist, idx = self._tree.query(query)
        if dist[0] > self._max_query_distance:
            raise OutOfDomainError(
                f"({lat}, {lon}) is outside mesh "
                f"(distance {dist[0]:.4f} > {self._max_query_distance:.4f})"
            )
        i = int(idx[0])
        return (slice(i, i + 1),), float(self._clat[i]), float(self._clon[i])


# Every grid the app can serve, keyed by grid id, uniformly ``Grid``-typed.
# Three kinds live side by side: lat/lon (LatLonGrid), LAEA (LAEAGrid), and
# unstructured meshes (UnstructuredGrid, keyed by uuidOfHGrid). The meshes are
# lazy, so listing them here costs nothing until their KDTree is first needed.
GRID_REGISTRY: dict[str, Grid] = {
    "ecmwf_0.25_180":         LatLonGrid(ni=1440, nj=721, lat0=90.0, lon0=180.0, dlat=0.25, dlon=0.25),
    "ecmwf_0.25_0":           LatLonGrid(ni=1440, nj=721, lat0=90.0, lon0=0.0,   dlat=0.25, dlon=0.25),
    # CMC GDPS 0.15° global lat-lon. South-first scan (lat0=-90, dlat
    # negative). lon0=180 (anti-meridian), so the grid wraps the date
    # line -- nearest() handles wrap via mod-360.
    "cmc_gem_0.15":           LatLonGrid(ni=2400, nj=1201, lat0=-90.0, lon0=180.0, dlat=-0.15, dlon=0.15),
    # CMC GDPS 0.15° global lat-lon, 0..360 orientation. South-first scan;
    # lon0=0 (prime meridian).
    "cmc_gem_0.15_0":         LatLonGrid(ni=2400, nj=1201, lat0=-90.0, lon0=0.0, dlat=-0.15, dlon=0.15),
    # CMC GEPS 0.5° global lat-lon ensemble grid. South-first scan;
    # lon0=0 (prime meridian). Per-message _identify_grid in the
    # ingester routes each ensemble GRIB to this entry; the model
    # default points at the 0.15° GDPS grid for both deterministic and
    # ensemble queries since both are global and the initial bounds
    # check passes either way.
    "cmc_geps_0.5":           LatLonGrid(ni=720, nj=361, lat0=-90.0, lon0=0.0, dlat=-0.5, dlon=0.5),
    # Met Office UM global deterministic, 10 km. Equirectangular,
    # cell-centred (lat0/lon0 are the south-west cell centres, not edges),
    # lon in -180..180. South-first scan → negative dlat.
    "metoffice_global_10km":  LatLonGrid(ni=2560, nj=1920, lat0=-89.953125, lon0=-179.9296875, dlat=-0.09375, dlon=0.140625),
    # Met Office MOGREPS-G ensemble, 20 km. Same equirectangular
    # cell-centred layout as the 10 km grid, half the resolution.
    "metoffice_global_20km":  LatLonGrid(ni=1280, nj=960, lat0=-89.90625, lon0=-179.859375, dlat=-0.1875, dlon=0.28125),
    # Met Office UK models (UKV deterministic + MOGREPS-UK ensemble) share
    # one Lambert Azimuthal Equal Area grid: 2 km cells over the UK,
    # projection origin 54.9°N 2.5°W on the GRS80 ellipsoid. x/y are cell
    # centres.
    "metoffice_uk_2km":       LAEAGrid(ni=1042, nj=970, x0=-1158000.0, y0=-1036000.0, dx=2000.0, dy=2000.0, lat0=54.9, lon0=-2.5, semi_major=6378137.0, semi_minor=6356752.314140356),
    # DWD ICON unstructured meshes, keyed by uuidOfHGrid. Lazy: the clat/clon
    # KDTree loads from grids/{dir}/ on first query, not at import.
    "c6b12daa91ad64045b26c1b6452a2a20": UnstructuredGrid("c6b12daa91ad64045b26c1b6452a2a20", _GRIDS_DIR / "icon-d2"),
    "a27b8de618c411e4820ab5b098c6a5c0": UnstructuredGrid("a27b8de618c411e4820ab5b098c6a5c0", _GRIDS_DIR / "icon"),
    "49c340e2248d11e58105c12d5e3b00a4": UnstructuredGrid("49c340e2248d11e58105c12d5e3b00a4", _GRIDS_DIR / "icon-eps"),
    # ICON-ART-EU (deterministic + ensemble share the same European
    # icosahedral mesh, ~1.01M cells).
    "7fe5661c7b47abbc0766699947a72c40": UnstructuredGrid("7fe5661c7b47abbc0766699947a72c40", _GRIDS_DIR / "icon-art-eu"),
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
    "icon-eps":     "49c340e2248d11e58105c12d5e3b00a4",
    "icon-art-eu":      "7fe5661c7b47abbc0766699947a72c40",
    "icon-art-eu-eps":  "7fe5661c7b47abbc0766699947a72c40",
    "gem":          "cmc_gem_0.15",
    # UM-det (10 km) + MOGREPS-G (20 km) share the model; both grids are
    # global so the 10 km default passes the bounds-check for either, and
    # each OM's own grid id is read at serve time (the gem pattern).
    "ukmo-global":  "metoffice_global_10km",
    # UKV + MOGREPS-UK share the one LAEA grid; regional, so an out-of-UK
    # query is rejected by nearest() and the reader skips the model.
    "ukmo-uk":      "metoffice_uk_2km",
}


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

    def _resolve_grid(self, grid_id: str) -> Grid:
        """Look up a grid by ID. Every grid lives in GRID_REGISTRY as a
        process-singleton; unstructured meshes build their KDTree lazily on
        first ``nearest``, so the lookup itself is always cheap."""
        try:
            return GRID_REGISTRY[grid_id]
        except KeyError:
            raise ValueError(f"Unknown grid: {grid_id}")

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
        can be derived from natives via a recipe (e.g. CMC GEPS's 2d from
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
        run_slots: dict[str, frozenset[tuple[str, str, str]]] = {}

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
            run_slots[run.id] = expected_for_run(
                run, since=run_since, until=until,
            )
            published = {param for _, param, _ in run_slots[run.id]}
            expected[run.id] = RunExpected(
                model=run.model,
                init_time=run.init_time.isoformat() if run.init_time else None,
                valid_times=sorted({vt for _, _, vt in run_slots[run.id]}),
                member_types=sorted({mt for mt, _, _ in run_slots[run.id]}),
                params=[p for p in params if p in published],
            )

        # Filter runs to only those with known grids
        runs = [r for r in runs if r.id in expected]

        params_meta = [Param.from_code(p) for p in params]
        # Only slots the products publish, narrowed to what was asked for.
        requested = set(params)
        expected_keys = {
            (run.id, vt, mt, param)
            for run in runs
            for mt, param, vt in run_slots[run.id]
            if param in requested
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
            try:
                while True:
                    # One SQL across every (run, param) combo: the
                    # per-(run, param) loop used to interleave SQL with
                    # already-running workers and stall seconds per
                    # call when reads were cold.
                    forecasts = self._store.get_forecasts(runs, list(params))
                    for fc in forecasts:
                        key = (fc.run.id, fc.valid_time, fc.member_type.value, fc.param)
                        if key in sent or key in inflight or key not in expected_keys:
                            continue
                        inflight[key] = loop.run_in_executor(
                            _READ_POOL, _read_one_sync,
                            fc.file_path, fc.param, lat, lon,
                            self._resolve_grid, nearest_cache,
                        )

                    # Workers run in parallel; we yield results as they
                    # complete (out-of-order vs valid_time is fine --
                    # consumers re-sort).
                    while inflight:
                        done, _ = await asyncio.wait(
                            list(inflight.values()),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        key_for = {f: k for k, f in inflight.items()}
                        for fut in done:
                            key = key_for[fut]
                            del inflight[key]
                            try:
                                values = fut.result()
                            except FileNotFoundError:
                                log.warning("[stream] %s: missing %s, skipping", key[0], key)
                                sent.add(key)
                                continue
                            except Exception:
                                log.exception("[stream] read failed for %s", key)
                                sent.add(key)
                                continue
                            sent.add(key)
                            n_files += 1
                            run_id, vt, mt, param = key
                            yield StepResult(
                                run_id=run_id,
                                model=run_by_id[run_id].model,
                                valid_time=vt,
                                member_type=mt,
                                param=param,
                                values=values,
                            )

                    if sent == expected_keys or stop_event.is_set():
                        break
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


