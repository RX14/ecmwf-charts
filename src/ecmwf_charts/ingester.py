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
import math
import queue
import re
import shutil
import threading
import time
from datetime import timedelta
import dataclasses
from dataclasses import dataclass
from typing import Iterator
from pathlib import Path

import eccodes
import httpx
import netCDF4
import numpy as np
from omfiles import OmFileWriter

from ecmwf_charts.param import Param, resolve_unknown_triplet
from ecmwf_charts.reader import GRID_REGISTRY, LatLonGrid, LAEAGrid, UnstructuredGrid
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

# (Source unit, target display unit) → (add, mul) to convert to meteorological
# units. Both eccodes-style (``m s**-1``) and CF/NetCDF-style (``m s-1``,
# ``1``, ``degrees``) unit strings appear: GRIB messages report the former,
# Met Office NetCDF the latter, so the same physical unit has two spellings.
# Keying by the target as well lets one source unit map per parameter: raw
# ``m`` is water-equivalent for tp and geometric height for z.
_UNIT_CONVERSIONS: dict[tuple[str, str], tuple[float, float]] = {
    ("K", "°C"):                    (-273.15, 1.0),
    ("m", "mm"):                    (0.0,     1000.0),
    ("m", "m"):                     (0.0,     1.0),
    ("(0 - 1)", "%"):               (0.0,     100.0),
    ("1", "%"):                     (0.0,     100.0),
    ("m s**-1", "m/s"):             (0.0,     1.0),
    ("m s-1", "m/s"):               (0.0,     1.0),
    ("kg m**-2", "mm"):             (0.0,     1.0),
    ("m of water equivalent", "mm"): (0.0,    1000.0),
    ("kg m-2", "mm"):               (0.0,     1.0),
    # eccodes units string for ptype (WMO code table 4.201).
    ("(Code table 4.201)", ""):     (0.0,     1.0),
    ("kg kg**-1", "g/kg"):          (0.0,     1000.0),
    ("%", "%"):                     (0.0,     1.0),
    ("Pa", "hPa"):                  (0.0,     0.01),
    ("m**2 s**-2", "J/kg"):         (0.0,     1.0),
    ("degrees", "degrees"):         (0.0,     1.0),
    ("W m-2", "W/m²"):              (0.0,     1.0),
    ("J m**-2", "J/m²"):            (0.0,     1.0),
    ("kg m**-3", "kg/m³"):          (0.0,     1.0),
    ("m", "cm"):                    (0.0,     100.0),
}

# Display unit → OM scale_factor (quantization precision in display units).
_OM_SCALE_FACTOR: dict[str, float] = {
    "°C":    20.0,    # 0.05°C
    "mm":    100.0,   # 0.01 mm
    "cm":    100.0,   # 0.01 cm
    "%":     1.0,     # 1%
    "m/s":   10.0,    # 0.1 m/s
    "hPa":   10.0,    # 0.1 hPa
    "m":     1.0,      # 1 m (geopotential height)
    "J/kg":  1.0,     # 1 J/kg
    "g/kg":  100.0,   # 0.01 g/kg
    "kg/m³": 10.0,    # 0.1 kg/m³
    "degrees": 1.0,   # 1° (wind direction)
    "W/m²":  1.0,     # 1 W/m² (MRT is insensitive well below this)
    "":      1.0,     # ptype category codes
    # Accumulated radiation energy: quantum 1e4 J/m², which deaccumulates to
    # <1 W/m² over the shortest (3 h) step -- matching the W/m² flux precision
    # while keeping the large since-init values compactly packed (~30% of raw
    # vs ~72% at scale 1).
    "J/m²":  1e-4,
}


def _netcdf_unit_conversion(param: Param, units: str, nc_path: Path) -> tuple[str, float, float]:
    display_unit = param.display_unit
    try:
        add, mul = _UNIT_CONVERSIONS[units, display_unit]
    except KeyError:
        raise ValueError(f"Unknown NetCDF unit {units!r} in {nc_path}") from None
    return display_unit, add, mul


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


@dataclass
class TargetFile:
    """One output OM file being assembled from a stream of Fields.

    Keyed by (target_mt, param, step) — the identity of the OM file
    on disk. ``members`` accumulates per-member arrays as Fields arrive;
    the writer stacks them into the final 3-D layout.
    """
    param: str
    step: int
    target_mt: str
    grid_id: str
    display_unit: str
    scale_factor: float
    members: dict[int, np.ndarray] = dataclasses.field(default_factory=dict)


def route_fields(
    fields,
    member_type: str,
    expected_outputs: frozenset[tuple[str, str, int]],
) -> dict[tuple[str, str, int], TargetFile]:
    """Route an iterable of Fields into preallocated TargetFiles.

    One empty TargetFile is preallocated per slot in ``expected_outputs``;
    each Field is placed into its (target_mt, param, step) slot via the
    ef split rule (member 0 → cf, others → pf). A Field whose slot isn't
    in ``expected_outputs`` is dropped silently -- that's a deliberate
    member-type drop, e.g. IFS ef where the control (member 0) routes to
    a cf slot we don't keep because oper provides the control. Genuinely
    unexpected params can't arrive here: ``read_grib_fields`` already
    filters to ``expected_params`` upstream.

    A slot that receives no Fields is warned at the end -- that surfaces
    real missing data (a GEPS file missing its control, a package short
    of a param).
    """
    result: dict[tuple[str, str, int], TargetFile] = {
        (mt, param, step): TargetFile(
            param=param, step=step, target_mt=mt,
            grid_id="", display_unit="", scale_factor=0.0,
        )
        for mt, param, step in expected_outputs
    }

    for field in fields:
        target_mt = member_type
        if member_type == "ef":
            target_mt = "cf" if field.member == 0 else "pf"

        tf = result.get((target_mt, field.param, field.step))
        if tf is None:
            continue  # deliberate member-type drop

        if not tf.members:
            tf.grid_id = field.grid_id
            tf.display_unit = field.display_unit
            tf.scale_factor = field.scale_factor
        tf.members[field.member] = field.vals

    for (mt, param, step), tf in result.items():
        if not tf.members:
            log.warning(
                "Missing data for expected output (%s, %s, step=%d)",
                mt, param, step,
            )

    return result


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
            accumulated=_grib_accumulated(msgid),
        )
    except ValueError:
        return None
    return p.code, units


def _grib_accumulated(msgid) -> bool:
    """Whether the message is a time accumulation (typeOfStatisticalProcessing
    == 1) rather than an instantaneous field. Routes the accumulated radiation
    fluxes to their *_acc codes in ``from_grib``. Instantaneous fields don't
    carry the key; eccodes signals that by raising."""
    try:
        return eccodes.codes_get(msgid, "typeOfStatisticalProcessing") == 1
    except eccodes.KeyValueNotFoundError:
        return False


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
                display_unit = Param.from_code(param).display_unit
                try:
                    add, mul = _UNIT_CONVERSIONS[units, display_unit]
                except KeyError:
                    raise ValueError(
                        f"Unknown GRIB unit '{units}' for param {param} in {grib_path}"
                    ) from None

                if grid_id is None:
                    grid_id = _identify_grid(msgid)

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


# NetCDF lat/lon are stored float32, so the grid geometry read back from a
# file differs from the registry's float64 values by ~1e-5 at magnitude 180.
# Match within ~0.001° (~110 m) -- far below any real grid spacing, far above
# the float32 rounding.
_GRID_MATCH_ATOL_DEG = 0.001


# Projected x/y coords are metres; 2 km spacing, so a 1 m tolerance is far
# below any real spacing and far above the float32 rounding.
_GRID_MATCH_ATOL_M = 1.0


def _identify_grid_netcdf(ds: "netCDF4.Dataset") -> str:
    """Identify the grid of a Met Office NetCDF file and return its registry
    ID — the NetCDF counterpart to ``_identify_grid`` for GRIB, covering every
    grid kind a NetCDF file can carry. Dispatches on the coordinate variables
    present: lon/lat degrees (LatLonGrid) or projected x/y metres (LAEAGrid).
    """
    v = ds.variables
    if "latitude" in v and "longitude" in v:
        return _match_latlon_grid(v["latitude"][:], v["longitude"][:])
    if "projection_x_coordinate" in v and "projection_y_coordinate" in v:
        return _match_laea_grid(
            v["projection_x_coordinate"][:], v["projection_y_coordinate"][:],
        )
    raise ValueError(
        f"NetCDF has no recognised grid coordinates (vars: {list(v)})"
    )


def _match_latlon_grid(lat: np.ndarray, lon: np.ndarray) -> str:
    """Match latitude/longitude coordinate arrays to a LatLonGrid registry
    entry. Derives ni/nj/lat0/lon0/dlat/dlon from the actual arrays and
    matches within ``_GRID_MATCH_ATOL_DEG`` (the file's float32 coords won't
    equal the registry's float64 values exactly). The grid's ``dlat`` is the
    registry sign convention: positive for a north-first scan, so it equals
    the negation of the array's south-to-north step."""
    nj, ni = len(lat), len(lon)
    lat0, lon0 = float(lat[0]), float(lon[0])
    dlat = -float(lat[1] - lat[0])
    dlon = float(lon[1] - lon[0])
    for grid_id, g in GRID_REGISTRY.items():
        if (isinstance(g, LatLonGrid)
                and g.ni == ni and g.nj == nj
                and math.isclose(g.lat0, lat0, abs_tol=_GRID_MATCH_ATOL_DEG)
                and math.isclose(g.lon0, lon0, abs_tol=_GRID_MATCH_ATOL_DEG)
                and math.isclose(g.dlat, dlat, abs_tol=_GRID_MATCH_ATOL_DEG)
                and math.isclose(g.dlon, dlon, abs_tol=_GRID_MATCH_ATOL_DEG)):
            return grid_id
    raise ValueError(
        f"Unknown lat/lon NetCDF grid: ni={ni}, nj={nj}, lat0={lat0}, "
        f"lon0={lon0}, dlat={dlat}, dlon={dlon}"
    )


def _match_laea_grid(x: np.ndarray, y: np.ndarray) -> str:
    """Match projected x/y (metre) coordinate arrays to an LAEAGrid registry
    entry, by grid geometry (ni/nj/x0/y0/dx/dy). The projection itself is
    implied by the grid_mapping the file carries; the one LAEA grid we hold is
    uniquely fixed by its extent."""
    ni, nj = len(x), len(y)
    x0, y0 = float(x[0]), float(y[0])
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    for grid_id, g in GRID_REGISTRY.items():
        if (isinstance(g, LAEAGrid)
                and g.ni == ni and g.nj == nj
                and math.isclose(g.x0, x0, abs_tol=_GRID_MATCH_ATOL_M)
                and math.isclose(g.y0, y0, abs_tol=_GRID_MATCH_ATOL_M)
                and math.isclose(g.dx, dx, abs_tol=_GRID_MATCH_ATOL_M)
                and math.isclose(g.dy, dy, abs_tol=_GRID_MATCH_ATOL_M)):
            return grid_id
    raise ValueError(
        f"Unknown projected NetCDF grid: ni={ni}, nj={nj}, x0={x0}, y0={y0}, "
        f"dx={dx}, dy={dy}"
    )


# HDF5 (netCDF4's backend) is NOT built thread-safe in the published wheel:
# its process-global free-lists (H5FL) corrupt when two threads decompress
# chunks concurrently, which aborts the process with a glibc double-free.
# Observed in prod when several ingester workers read Met Office NetCDF at
# once (coredump: two threads in H5FL_blk_free + H5Z__filter_deflate). The
# only safe options are a thread-safe libhdf5 (we don't control the wheel)
# or serializing every HDF5 call -- so all NetCDF reads pass through this one
# lock, leaving exactly one thread inside HDF5 at a time. The parallelism
# that matters (downloads, OM writes) is untouched; the serialized part is a
# sub-second decompress.
_HDF5_LOCK = threading.Lock()


def read_netcdf_fields(
    nc_path: Path, member_type: str, expected_params: set[str],
) -> Iterator[Field]:
    """Read a Met Office NetCDF file and yield one Field per realization.

    Self-describing like ``read_grib_fields``: the param identity is derived
    from the file's CF metadata, not supplied by the caller. The data
    variable's ``standard_name`` plus its scalar or dimensioned ``height`` or
    ``pressure`` coordinate and -- for accumulations -- the
    ``forecast_period_bnds`` window resolve to a canonical code via
    ``Param.from_netcdf``. A field we don't ingest (an unwanted variable)
    resolves to no known param and is skipped silently, exactly as
    ``read_grib_fields`` skips unrecognised messages. The display unit +
    conversion come from the variable's ``units`` via the shared
    ``_UNIT_CONVERSIONS`` table, with semantic overrides for ambiguous units
    such as geopotential height.

    A Met Office file holds one diagnostic or a multi-level diagnostic at one
    step. The data variable uses the grid's spatial dims -- ``(latitude,
    longitude)`` for global (lat/lon) products or
    ``(projection_y_coordinate, projection_x_coordinate)`` for UK (LAEA)
    products -- optionally with ``realization`` and ``height`` dimensions.
    Each emitted Field is still one 2D spatial slice; deterministic files use
    member 0 and ensemble files yield one per realization and level.
    ``member_type`` is the
    file-declared mt the caller passes; the router rewrites it (the ef ->
    cf/pf split) downstream.

    All HDF5 access is serialized under ``_HDF5_LOCK`` (the wheel's libhdf5
    isn't thread-safe). Fields are fully materialised inside the lock and
    yielded after it releases, so the lock is never held across consumer code.
    """
    fields: list[Field] = []
    with _HDF5_LOCK:
        ds = netCDF4.Dataset(str(nc_path))
        try:
            data_var = next(
                v for v in ds.variables.values()
                if ("latitude" in v.dimensions and "longitude" in v.dimensions)
                or ("projection_x_coordinate" in v.dimensions
                    and "projection_y_coordinate" in v.dimensions)
            )
            standard_name = getattr(
                data_var, "standard_name",
                getattr(data_var, "long_name", data_var.name),
            )
            units = data_var.units
            grid_id = _identify_grid_netcdf(ds)
            step = int(ds["forecast_period"][:]) // 3600
            period = None
            if "forecast_period_bnds" in ds.variables:
                lo, hi = (int(x) for x in ds["forecast_period_bnds"][:])
                period = (hi - lo) // 3600

            height_var = ds.variables.get("height")
            pressure_var = ds.variables.get("pressure")
            if height_var is not None:
                if getattr(height_var, "units", None) != "m":
                    raise ValueError(f"height coordinate must use metres in {nc_path}")
                if getattr(height_var, "positive", None) != "up":
                    raise ValueError(f"height coordinate must be positive up in {nc_path}")
            uses_height = "height" in data_var.dimensions
            uses_pressure = "pressure" in data_var.dimensions
            if uses_height and uses_pressure:
                raise ValueError(f"multiple vertical dimensions in {nc_path}")
            if uses_height:
                if height_var is None or height_var.dimensions != ("height",):
                    raise ValueError(f"height level coordinate is malformed in {nc_path}")
                levels = [
                    (index, value, None)
                    for index, value in enumerate(
                        np.asarray(height_var[:], dtype=np.float64)
                    )
                ]
            elif uses_pressure:
                if pressure_var is None or pressure_var.dimensions != ("pressure",):
                    raise ValueError(f"pressure level coordinate is malformed in {nc_path}")
                if getattr(pressure_var, "units", None) != "Pa":
                    raise ValueError(f"pressure coordinate must use pascals in {nc_path}")
                levels = [
                    (index, None, value)
                    for index, value in enumerate(
                        np.asarray(pressure_var[:], dtype=np.float64)
                    )
                ]
            else:
                scalar_height = (
                    float(height_var[...])
                    if height_var is not None and not height_var.dimensions
                    else None
                )
                levels = [(None, scalar_height, None)]

            member_axis = data_var.dimensions.index("realization") if "realization" in data_var.dimensions else None
            members = [int(r) for r in ds["realization"][:]] if member_axis is not None else [0]

            for level_index, height_level, pressure_level in levels:
                try:
                    param = Param.from_netcdf(
                        standard_name,
                        height=height_level,
                        pressure=pressure_level,
                        period=period,
                    )
                except ValueError:
                    continue
                if param.code not in expected_params:
                    continue
                display_unit, add, mul = _netcdf_unit_conversion(
                    param, units, nc_path,
                )
                for member_index, member in enumerate(members):
                    selectors = [slice(None)] * len(data_var.dimensions)
                    if level_index is not None:
                        if uses_height:
                            selectors[data_var.dimensions.index("height")] = level_index
                        elif uses_pressure:
                            selectors[data_var.dimensions.index("pressure")] = level_index
                    if member_axis is not None:
                        selectors[member_axis] = member_index
                    raw = np.ma.filled(data_var[tuple(selectors)], np.nan).astype(np.float32)
                    vals = (raw + add) * mul
                    fields.append(Field(
                        param=param.code, step=step, member=member,
                        member_type=member_type, vals=vals, grid_id=grid_id,
                        display_unit=display_unit,
                        scale_factor=_OM_SCALE_FACTOR[display_unit],
                    ))

        finally:
            ds.close()
    yield from fields


def _write_om(tf: "TargetFile", out_dir: Path) -> Path:
    """Stack a TargetFile's per-member arrays into the OM layout and write
    it atomically. Regular grids land as [nj, ni, n_members]; unstructured
    grids as [n_cells, n_members]. Returns the written path."""
    sorted_members = sorted(tf.members)
    n_members = len(sorted_members)

    grid = GRID_REGISTRY[tf.grid_id]
    if isinstance(grid, UnstructuredGrid):
        # Flat cell-index mesh: [n_cells, members]. Cell count comes from the
        # member array, so this never touches the (lazy) KDTree.
        n_grid = next(iter(tf.members.values())).shape[0]
        arr = np.full((n_grid, n_members), np.nan, dtype=np.float32)
        for i, m in enumerate(sorted_members):
            arr[:, i] = tf.members[m]
        chunks = [min(128, n_grid), n_members]
    else:
        # Regular grid (lat/lon or LAEA): [nj, ni, members].
        arr = np.full((grid.nj, grid.ni, n_members), np.nan, dtype=np.float32)
        for i, m in enumerate(sorted_members):
            arr[:, :, i] = tf.members[m].reshape(grid.nj, grid.ni)
        chunks = [8, 8, n_members]

    om_path = out_dir / f"{tf.param}_{tf.step:03d}_{tf.target_mt}.om"
    om_tmp = om_path.with_suffix(f".{threading.get_ident()}.tmp")
    writer = OmFileWriter(str(om_tmp))
    data_var = writer.write_array(
        arr, chunks=chunks,
        scale_factor=tf.scale_factor, add_offset=0.0,
        compression="pfor_delta_2d",
        name="data",
    )
    grid_var = writer.write_scalar(tf.grid_id, name="grid")
    unit_var = writer.write_scalar(tf.display_unit, name="unit")
    root = writer.write_group("root", children=[data_var, grid_var, unit_var])
    writer.close(root)
    om_tmp.rename(om_path)
    return om_path


def _convert_to_om(
    src_path: Path, out_dir: Path, member_type: str,
    *,
    expected_outputs: frozenset[tuple[str, str, int]],
) -> dict[str, list[tuple[str, int, Path]]]:
    """Read a forecast file and write one OM per forecast slot in display
    units. Dispatches on the ``.nc`` suffix to the NetCDF reader; everything
    else goes through the GRIB reader. Both yield Fields with the same shape,
    so the route → write pipeline below is format-agnostic.

    Returns ``{target_mt: [(param, step, om_path), ...]}``. The pipeline is
    read → route → write: the reader yields one Field per message/realization
    (filtered to the params named in ``expected_outputs``), ``route_fields``
    places each into its preallocated (target_mt, param, step) slot, and each
    non-empty slot is written to disk.

    Only the forecast slots of ``expected_outputs`` drive conversion; the
    ``"an"`` slots are a copy-time concern handled by the caller (the same
    field's OM is copied into the analysis dir), so they're filtered out
    before routing.

    Step is read from each field rather than taken as an argument: a
    multi-step package emits one OM per (param, step) slot; a single-step
    file collapses naturally to one OM per param.
    """
    forecast_slots = frozenset(s for s in expected_outputs if s[0] != "an")
    expected_params = {param for _, param, _ in forecast_slots}
    read_fields = read_netcdf_fields if src_path.suffix == ".nc" else read_grib_fields
    target_files = route_fields(
        read_fields(src_path, member_type, expected_params),
        member_type,
        forecast_slots,
    )

    result: dict[str, list[tuple[str, int, Path]]] = {}
    for tf in target_files.values():
        if not tf.members:
            continue  # route_fields already warned the slot is empty
        om_path = _write_om(tf, out_dir)
        result.setdefault(tf.target_mt, []).append((tf.param, tf.step, om_path))
    return result


def _convert_ensemble_member(
    member_grib: Path, file: RemoteFile,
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
            concat_tmp, run_dir, file.member_type,
            expected_outputs=file.expected_outputs,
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
        if isinstance(GRID_REGISTRY.get(uuid), UnstructuredGrid):
            return uuid
        raise ValueError(f"Unknown unstructured grid UUID: {uuid}")

    ni = eccodes.codes_get(msgid, "Ni")
    nj = eccodes.codes_get(msgid, "Nj")
    lat0 = eccodes.codes_get(msgid, "latitudeOfFirstGridPointInDegrees")
    lon0 = eccodes.codes_get(msgid, "longitudeOfFirstGridPointInDegrees")
    dlat = eccodes.codes_get(msgid, "jDirectionIncrementInDegrees")
    dlon = eccodes.codes_get(msgid, "iDirectionIncrementInDegrees")
    # GRIB2 scanningMode bit 0x40 means j scans positively (S→N). In
    # LatLonGrid we encode that as negative dlat (lat0 = south edge,
    # subtract per row → row 0 is south). Default north-first scan
    # keeps positive dlat.
    scanning_mode = eccodes.codes_get(msgid, "scanningMode")
    if scanning_mode & 0x40:
        dlat = -dlat
    for grid_id, grid in GRID_REGISTRY.items():
        if (isinstance(grid, LatLonGrid)
                and ni == grid.ni and nj == grid.nj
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

        # The per-file expected_params (bulk files declare the source's full
        # set, per-param sources just their one) feeds the mismatch warning
        # below; the conversion itself routes off expected_outputs.
        expected_params = set(job.file.expected_params)
        if job.file.n_members:
            # Ensemble member — accumulate with siblings and reconvert
            mt_to_files = _convert_ensemble_member(target, job.file)
        else:
            mt_to_files = _convert_to_om(
                target, target.parent, job.file.member_type,
                expected_outputs=job.file.expected_outputs,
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

        # (param, step) pairs to also copy into the analysis dir, read off
        # the file's manifest -- the "an" slots the product layer added.
        analysis_pairs = {
            (param, step) for mt, param, step in job.file.expected_outputs
            if mt == "an"
        }

        analysis_run = None
        analysis_dir: Path | None = None
        total_analysis = 0
        total_files = 0

        # Group by step so a multi-step file produces one register_forecasts
        # call per (step, member_type) bucket. The OM filename + valid_time
        # are step-dependent, and analysis-dir routing is decided per
        # (param, step) against the file's "an" slots.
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
                for param, om_path in step_files:
                    if (param, step) not in analysis_pairs:
                        continue
                    if analysis_dir is None:
                        analysis_dir = self.store.data_dir / job.run.model / "analysis"
                        analysis_dir.mkdir(parents=True, exist_ok=True)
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
