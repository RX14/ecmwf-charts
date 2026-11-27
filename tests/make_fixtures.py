"""Generate synthetic GRIB and OM fixtures for testing.

Creates cf and pf files on the real ECMWF 0.25° grid (1440×721),
grid_simple packing, 2 params (2d, 2t). Values are deterministic
so tests can assert exact numbers. OM fixtures mirror the GRIB data
in meteorological display units.

Run this once: uv run python tests/make_fixtures.py
"""

from pathlib import Path

import eccodes
import netCDF4
import numpy as np

FIXTURE_DIR = Path(__file__).parent / "fixtures"

# Met Office grid geometry, matching GRID_REGISTRY's metoffice_global_* entries.
# Equirectangular, cell-centred (first centre half a cell in from the edge),
# south-first (latitude increases with index), lon in -180..180.
_MO_10KM = dict(nj=1920, ni=2560, lat0=-89.953125, lon0=-179.9296875, dlat=0.09375, dlon=0.140625)
_MO_20KM = dict(nj=960, ni=1280, lat0=-89.90625, lon0=-179.859375, dlat=0.1875, dlon=0.28125)
# Met Office UK Lambert Azimuthal Equal Area 2 km grid, matching
# GRID_REGISTRY's metoffice_uk_2km. x/y are cell centres in metres; the
# projection origin + ellipsoid populate the grid_mapping variable.
_MO_UK_2KM = dict(
    ni=1042, nj=970, x0=-1158000.0, y0=-1036000.0, dx=2000.0, dy=2000.0,
    lat0=54.9, lon0=-2.5, semi_major=6378137.0, semi_minor=6356752.314140356,
)


def write_netcdf(path, var_name, units, value, grid, *, forecast_period,
                 realizations=None, height=None, period=None):
    """Write a Met Office-shaped NetCDF: one data variable over
    (latitude, longitude) or (realization, latitude, longitude), with the
    coordinate arrays at the given grid geometry and a forecast_period
    scalar (seconds). ``value`` fills the field; for ensemble files each
    realization gets value+r so members are distinguishable. Constant
    fields + zlib keep the file tiny despite the full MO grid size.

    ``height`` (metres) writes a scalar ``height`` coordinate the way the
    real files carry the screen/10 m level (1.5, 10). ``period`` (hours)
    writes ``forecast_period_bnds`` = [fp - period*3600, fp], how Met
    Office encodes an accumulation window -- the reader derives the ``~Nh``
    window from the bounds, not the filename."""
    nj, ni = grid["nj"], grid["ni"]
    lat = grid["lat0"] + np.arange(nj) * grid["dlat"]
    lon = grid["lon0"] + np.arange(ni) * grid["dlon"]
    ds = netCDF4.Dataset(path, "w")
    try:
        ds.createDimension("latitude", nj)
        ds.createDimension("longitude", ni)
        ds.createVariable("latitude", "f4", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f4", ("longitude",))[:] = lon
        fp = ds.createVariable("forecast_period", "i4", ())
        fp.units = "seconds"
        fp[...] = forecast_period
        if period is not None:
            ds.createDimension("bnds", 2)
            fpb = ds.createVariable("forecast_period_bnds", "i4", ("bnds",))
            fpb[:] = [forecast_period - period * 3600, forecast_period]
            fp.bounds = "forecast_period_bnds"
        if height is not None:
            h = ds.createVariable("height", "f4", ())
            h.units = "m"
            h.standard_name = "height"
            h.positive = "up"
            h[...] = height
        if realizations is None:
            v = ds.createVariable(var_name, "f4", ("latitude", "longitude"), zlib=True)
            v[:] = np.full((nj, ni), value, dtype=np.float32)
        else:
            ds.createDimension("realization", len(realizations))
            ds.createVariable("realization", "i4", ("realization",))[:] = realizations
            v = ds.createVariable(var_name, "f4", ("realization", "latitude", "longitude"), zlib=True)
            for i, r in enumerate(realizations):
                v[i] = np.full((nj, ni), value + r, dtype=np.float32)
        v.units = units
        v.standard_name = var_name
    finally:
        ds.close()


def write_netcdf_cloud_cover(
    path, grid, *, forecast_period, realizations,
    dimension_order=("realization", "height", "latitude", "longitude"),
    period=None,
):
    """Write a small MOGREPS-shaped multi-height cloud fraction file."""
    nj, ni = grid["nj"], grid["ni"]
    lat = grid["lat0"] + np.arange(nj) * grid["dlat"]
    lon = grid["lon0"] + np.arange(ni) * grid["dlon"]
    heights = np.array([100, 500], dtype=np.float32)
    ds = netCDF4.Dataset(path, "w")
    try:
        ds.createDimension("latitude", nj)
        ds.createDimension("longitude", ni)
        ds.createDimension("height", len(heights))
        ds.createDimension("realization", len(realizations))
        if period is not None:
            ds.createDimension("bnds", 2)
        ds.createVariable("latitude", "f4", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f4", ("longitude",))[:] = lon
        height = ds.createVariable("height", "f4", ("height",))
        height[:] = heights
        height.units = "m"
        height.positive = "up"
        ds.createVariable("realization", "i4", ("realization",))[:] = realizations
        fp = ds.createVariable("forecast_period", "i4", ())
        fp.units = "seconds"
        fp[...] = forecast_period
        if period is not None:
            fpb = ds.createVariable("forecast_period_bnds", "i4", ("bnds",))
            fpb[:] = [forecast_period - period * 3600, forecast_period]
            fp.bounds = "forecast_period_bnds"
        v = ds.createVariable(
            "cloud_volume_fraction_in_atmosphere_layer", "f4",
            dimension_order, zlib=True,
        )
        v.units = "1"
        v.long_name = "cloud_volume_fraction_in_atmosphere_layer"
        canonical = np.empty(
            (len(realizations), len(heights), nj, ni), dtype=np.float32,
        )
        for i, member in enumerate(realizations):
            offset = 0.05 * member
            canonical[i, 0] = 0.25 + offset
            canonical[i, 1] = 0.75 + offset
        axes = [
            ("realization", "height", "latitude", "longitude").index(dim)
            for dim in dimension_order
        ]
        v[:] = np.transpose(canonical, axes)
    finally:
        ds.close()


def write_netcdf_pressure_levels(
    path, grid, *, forecast_period, realizations,
    var_name, units, values, dimension_order=("realization", "pressure", "latitude", "longitude"),
    period=None,
):
    """Write a Met Office-shaped multi-pressure-level NetCDF file."""
    nj, ni = grid["nj"], grid["ni"]
    pressures = np.array([50000, 85000], dtype=np.float32)
    ds = netCDF4.Dataset(path, "w")
    try:
        ds.createDimension("latitude", nj)
        ds.createDimension("longitude", ni)
        ds.createDimension("pressure", len(pressures))
        ds.createDimension("realization", len(realizations))
        if period is not None:
            ds.createDimension("bnds", 2)
        ds.createVariable("latitude", "f4", ("latitude",))[:] = (
            grid["lat0"] + np.arange(nj) * grid["dlat"]
        )
        ds.createVariable("longitude", "f4", ("longitude",))[:] = (
            grid["lon0"] + np.arange(ni) * grid["dlon"]
        )
        pressure = ds.createVariable("pressure", "f4", ("pressure",))
        pressure[:] = pressures
        pressure.units = "Pa"
        ds.createVariable("realization", "i4", ("realization",))[:] = realizations
        fp = ds.createVariable("forecast_period", "i4", ())
        fp.units = "seconds"
        fp[...] = forecast_period
        if period is not None:
            fpb = ds.createVariable("forecast_period_bnds", "i4", ("bnds",))
            fpb[:] = [forecast_period - period * 3600, forecast_period]
            fp.bounds = "forecast_period_bnds"
        v = ds.createVariable(var_name, "f4", dimension_order, zlib=True)
        v.units = units
        v.long_name = var_name
        canonical = np.empty((len(realizations), len(pressures), nj, ni), dtype=np.float32)
        for i, member in enumerate(realizations):
            for j, value in enumerate(values):
                canonical[i, j] = value + (0.05 * member if units == "1" else member)
        axes = [("realization", "pressure", "latitude", "longitude").index(dim)
                for dim in dimension_order]
        v[:] = np.transpose(canonical, axes)
    finally:
        ds.close()


def write_netcdf_laea(path, var_name, units, value, grid, *, forecast_period,
                      realizations=None, height=None, period=None):
    """Write a Met Office UK-shaped NetCDF on a Lambert Azimuthal Equal Area
    grid: a data variable over (projection_y_coordinate,
    projection_x_coordinate) -- optionally with a leading realization -- plus
    the projected x/y coordinate arrays (metres) and a
    ``lambert_azimuthal_equal_area`` grid_mapping variable carrying the CF
    projection attrs. Mirrors ``write_netcdf`` otherwise (forecast_period,
    height, accumulation bnds, per-realization value+r)."""
    ni, nj = grid["ni"], grid["nj"]
    x = grid["x0"] + np.arange(ni) * grid["dx"]
    y = grid["y0"] + np.arange(nj) * grid["dy"]
    ds = netCDF4.Dataset(path, "w")
    try:
        ds.createDimension("projection_x_coordinate", ni)
        ds.createDimension("projection_y_coordinate", nj)
        xv = ds.createVariable("projection_x_coordinate", "f4", ("projection_x_coordinate",))
        xv[:] = x
        xv.units = "m"
        yv = ds.createVariable("projection_y_coordinate", "f4", ("projection_y_coordinate",))
        yv[:] = y
        yv.units = "m"
        gm = ds.createVariable("lambert_azimuthal_equal_area", "i4", ())
        gm.grid_mapping_name = "lambert_azimuthal_equal_area"
        gm.latitude_of_projection_origin = grid["lat0"]
        gm.longitude_of_projection_origin = grid["lon0"]
        gm.semi_major_axis = grid["semi_major"]
        gm.semi_minor_axis = grid["semi_minor"]
        gm.false_easting = 0.0
        gm.false_northing = 0.0
        fp = ds.createVariable("forecast_period", "i4", ())
        fp.units = "seconds"
        fp[...] = forecast_period
        if period is not None:
            ds.createDimension("bnds", 2)
            fpb = ds.createVariable("forecast_period_bnds", "i4", ("bnds",))
            fpb[:] = [forecast_period - period * 3600, forecast_period]
            fp.bounds = "forecast_period_bnds"
        if height is not None:
            h = ds.createVariable("height", "f4", ())
            h.units = "m"
            h.standard_name = "height"
            h.positive = "up"
            h[...] = height
        dims = ("projection_y_coordinate", "projection_x_coordinate")
        if realizations is None:
            v = ds.createVariable(var_name, "f4", dims, zlib=True)
            v[:] = np.full((nj, ni), value, dtype=np.float32)
        else:
            ds.createDimension("realization", len(realizations))
            ds.createVariable("realization", "i4", ("realization",))[:] = realizations
            v = ds.createVariable(var_name, "f4", ("realization", *dims), zlib=True)
            for i, r in enumerate(realizations):
                v[i] = np.full((nj, ni), value + r, dtype=np.float32)
        v.units = units
        v.standard_name = var_name
        v.grid_mapping = "lambert_azimuthal_equal_area"
    finally:
        ds.close()


STEPS = [0, 6, 12, 24]
PF_MEMBERS = [1, 2, 3]
EF_MEMBERS = [0, 1, 2, 3]  # member 0 = control (duplicate of FC)
PARAMS = {"2d": 273.15, "2t": 283.15}  # base values in Kelvin

# Real ECMWF 0.25° grid — matches GRID_0_25 in reader.py
NI, NJ = 1440, 721
N_GRID = NI * NJ  # 1,038,240

GRID = {
    "Ni": NI, "Nj": NJ,
    "latitudeOfFirstGridPointInDegrees": 90.0,
    "latitudeOfLastGridPointInDegrees": -90.0,
    "longitudeOfFirstGridPointInDegrees": 180.0,
    "longitudeOfLastGridPointInDegrees": 179.75,
    "iDirectionIncrementInDegrees": 0.25,
    "jDirectionIncrementInDegrees": 0.25,
}


def make_values(base: float, step: int, member: int, n: int = N_GRID) -> np.ndarray:
    """Random ±1 around base, reproducible per (base, step, member).

    Adjacent cells differ by >> 0.05 (OM encoding precision at sf=20),
    so cross-format tests detect off-by-one and transposition errors.
    The ±1 range preserves existing test assertions (2d near 0°C,
    2t - 2d > 5°C).
    """
    seed = hash((base, step, member)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    return base + rng.uniform(-1, 1, n)


def write_message(
    f, param: str, base: float, step: int, member: int | None = None,
    centre: str | None = None, grid: dict = GRID,
):
    msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    for k, v in grid.items():
        eccodes.codes_set(msgid, k, v)
    if centre is not None:
        eccodes.codes_set(msgid, "centre", centre)
    eccodes.codes_set(msgid, "packingType", "grid_simple")
    eccodes.codes_set(msgid, "bitsPerValue", 16)
    eccodes.codes_set(msgid, "shortName", param)
    eccodes.codes_set(msgid, "dataDate", 20260410)
    eccodes.codes_set(msgid, "dataTime", 1200)
    eccodes.codes_set(msgid, "stepRange", str(step))
    if member is not None:
        eccodes.codes_set(msgid, "productDefinitionTemplateNumber", 1)
        eccodes.codes_set(msgid, "number", member)
    eccodes.codes_set_values(msgid, make_values(base, step, member or 0, n=grid["Ni"] * grid["Nj"]))
    eccodes.codes_write(msgid, f)
    eccodes.codes_release(msgid)


def write_pressure_level_message(
    f, param: str, level_hpa: int, base: float, step: int = 0,
    grid: dict = GRID,
):
    """Write a pressure-level GRIB message (e.g. T at 850 hPa). Unlike
    ``write_message`` which targets WMO flat shortNames (``2t``, ``10u``),
    this sets typeOfFirstFixedSurface=100 (isobaric) explicitly so
    eccodes reports ``typeOfLevel=isobaricInhPa`` and ``level=level_hpa``."""
    msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    for k, v in grid.items():
        eccodes.codes_set(msgid, k, v)
    eccodes.codes_set(msgid, "packingType", "grid_simple")
    eccodes.codes_set(msgid, "bitsPerValue", 16)
    eccodes.codes_set(msgid, "shortName", param)
    eccodes.codes_set(msgid, "typeOfFirstFixedSurface", 100)
    eccodes.codes_set(msgid, "scaleFactorOfFirstFixedSurface", 0)
    eccodes.codes_set(msgid, "scaledValueOfFirstFixedSurface", level_hpa * 100)
    eccodes.codes_set(msgid, "dataDate", 20260410)
    eccodes.codes_set(msgid, "dataTime", 1200)
    eccodes.codes_set(msgid, "stepRange", str(step))
    eccodes.codes_set_values(msgid, make_values(base, step, 0, n=grid["Ni"] * grid["Nj"]))
    eccodes.codes_write(msgid, f)
    eccodes.codes_release(msgid)


def write_wmo_triplet_message(
    f, discipline: int, category: int, parameter: int,
    base: float, step: int = 0, grid: dict = GRID,
):
    """Write a GRIB message identified only by its (discipline, category,
    parameter) triplet, with no shortName override. Used to simulate
    CMC's encoding of total precipitation as the WMO triplet (0, 1, 8)
    which eccodes' bundled tables don't map -- the ingester's triplet
    fallback in ``Param.from_grib`` is what catches these."""
    msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    for k, v in grid.items():
        eccodes.codes_set(msgid, k, v)
    eccodes.codes_set(msgid, "packingType", "grid_simple")
    eccodes.codes_set(msgid, "bitsPerValue", 16)
    eccodes.codes_set(msgid, "discipline", discipline)
    eccodes.codes_set(msgid, "parameterCategory", category)
    eccodes.codes_set(msgid, "parameterNumber", parameter)
    eccodes.codes_set(msgid, "dataDate", 20260410)
    eccodes.codes_set(msgid, "dataTime", 1200)
    eccodes.codes_set(msgid, "stepRange", str(step))
    eccodes.codes_set_values(msgid, make_values(base, step, 0, n=grid["Ni"] * grid["Nj"]))
    eccodes.codes_write(msgid, f)
    eccodes.codes_release(msgid)


def write_accumulated_message(
    f, param: str, base: float, end_step: int, grid: dict = GRID,
):
    """Write a GRIB2 accumulation message (productDefinitionTemplateNumber=8,
    typeOfStatisticalProcessing=1) -- how ECMWF encodes its since-init surface
    radiation. The shortName sets the accumulated unit (ssrd/ssr/strd/str ->
    J m**-2) and eccodes reports stepType=accum, which the ingester detects to
    route the flux to its *_acc code. ``base`` is the accumulated energy (J/m²)
    filling the field; ``end_step`` is the hours-since-init the sum runs to."""
    msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    for k, v in grid.items():
        eccodes.codes_set(msgid, k, v)
    eccodes.codes_set(msgid, "packingType", "grid_simple")
    eccodes.codes_set(msgid, "bitsPerValue", 16)
    eccodes.codes_set(msgid, "productDefinitionTemplateNumber", 8)
    eccodes.codes_set(msgid, "shortName", param)
    eccodes.codes_set(msgid, "typeOfStatisticalProcessing", 1)
    eccodes.codes_set(msgid, "dataDate", 20260410)
    eccodes.codes_set(msgid, "dataTime", 0)
    eccodes.codes_set(msgid, "stepRange", f"0-{end_step}")
    eccodes.codes_set_values(msgid, np.full(grid["Ni"] * grid["Nj"], base))
    eccodes.codes_write(msgid, f)
    eccodes.codes_release(msgid)


def write_accumulated_triplet_message(
    f, discipline: int, category: int, number: int, base: float, end_step: int,
    *,
    centre: str | None = None,
    local_tables_version: int | None = None,
):
    """Write a GRIB2 accumulation identified by its WMO triplet, optionally
    under a centre-local table. Reproduces encodings like DWD's HAIL_GSP,
    which eccodes resolves through the edzw local table and cannot be set
    by shortName."""
    msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    for k, v in GRID.items():
        eccodes.codes_set(msgid, k, v)
    eccodes.codes_set(msgid, "packingType", "grid_simple")
    eccodes.codes_set(msgid, "bitsPerValue", 16)
    if centre is not None:
        eccodes.codes_set(msgid, "centre", centre)
    if local_tables_version is not None:
        eccodes.codes_set(msgid, "localTablesVersion", local_tables_version)
    eccodes.codes_set(msgid, "discipline", discipline)
    eccodes.codes_set(msgid, "parameterCategory", category)
    eccodes.codes_set(msgid, "parameterNumber", number)
    eccodes.codes_set(msgid, "productDefinitionTemplateNumber", 8)
    eccodes.codes_set(msgid, "typeOfStatisticalProcessing", 1)
    eccodes.codes_set(msgid, "dataDate", 20260410)
    eccodes.codes_set(msgid, "dataTime", 0)
    eccodes.codes_set(msgid, "stepRange", f"0-{end_step}")
    eccodes.codes_set_values(msgid, np.full(GRID["Ni"] * GRID["Nj"], base))
    eccodes.codes_write(msgid, f)
    eccodes.codes_release(msgid)


def reencode_to_ccsds(src: Path, dst: Path):
    """Re-encode a grid_simple file to CCSDS packing for testing the reverse."""
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while True:
            msgid = eccodes.codes_grib_new_from_file(fin)
            if msgid is None:
                break
            try:
                vals = eccodes.codes_get_values(msgid)
                eccodes.codes_set(msgid, "packingType", "grid_ccsds")
                eccodes.codes_set_values(msgid, vals)
                eccodes.codes_write(msgid, fout)
            finally:
                eccodes.codes_release(msgid)


def main():
    FIXTURE_DIR.mkdir(exist_ok=True)

    for step in STEPS:
        # CF file: one message per param
        cf_path = FIXTURE_DIR / f"cf_{step:03d}.grib2"
        with open(cf_path, "wb") as f:
            for param, base in PARAMS.items():
                write_message(f, param, base, step)
        print(f"wrote {cf_path} ({cf_path.stat().st_size} bytes)")

        # FC file: content-identical to CF (one message per param, no member
        # tag); the filename mt is what differentiates the URL convention
        # for deterministic-only sources (IFS oper, GDPS, AROME).
        fc_path = FIXTURE_DIR / f"fc_{step:03d}.grib2"
        with open(fc_path, "wb") as f:
            for param, base in PARAMS.items():
                write_message(f, param, base, step)
        print(f"wrote {fc_path} ({fc_path.stat().st_size} bytes)")

        # PF file: one message per param per member
        pf_path = FIXTURE_DIR / f"pf_{step:03d}.grib2"
        with open(pf_path, "wb") as f:
            for param, base in PARAMS.items():
                for member in PF_MEMBERS:
                    write_message(f, param, base, step, member)
        print(f"wrote {pf_path} ({pf_path.stat().st_size} bytes)")

        # EF file: like PF but includes member 0 (control)
        ef_path = FIXTURE_DIR / f"ef_{step:03d}.grib2"
        with open(ef_path, "wb") as f:
            for param, base in PARAMS.items():
                for member in EF_MEMBERS:
                    write_message(f, param, base, step, member)
        print(f"wrote {ef_path} ({ef_path.stat().st_size} bytes)")

    # CCSDS-encoded variant of cf_000 for re-encoding tests
    ccsds_path = FIXTURE_DIR / "cf_000_ccsds.grib2"
    reencode_to_ccsds(FIXTURE_DIR / "cf_000.grib2", ccsds_path)
    print(f"wrote {ccsds_path} ({ccsds_path.stat().st_size} bytes)")

    # Multi-step bundle: one file holding messages for every (step, param) so
    # the ingester's bin-by-step path is exercised end-to-end. Matches the
    # shape Météo-France's deterministic ARPEGE step-range packages emit:
    # one .grib2 file covering a contiguous step range, one message per step
    # per param. Pinned to its own step list (not STEPS) because the filename
    # encodes the range and tests assert against those specific steps.
    multistep_steps = [0, 6, 12]
    multistep_path = FIXTURE_DIR / "cf_multistep_000H012H.grib2"
    with open(multistep_path, "wb") as f:
        for step in multistep_steps:
            for param, base in PARAMS.items():
                write_message(f, param, base, step)
    print(f"wrote {multistep_path} ({multistep_path.stat().st_size} bytes)")

    # Pressure-level fixture: t and r at 850 hPa, plus t at 500 hPa so the
    # ingester's @-code construction is exercised across multiple levels.
    # eccodes reports these as shortName=t/r with typeOfLevel=isobaricInhPa.
    pl_path = FIXTURE_DIR / "cf_pl_t_r_q_850_t_500.grib2"
    with open(pl_path, "wb") as f:
        write_pressure_level_message(f, "t", 850, base=263.15, step=0)
        write_pressure_level_message(f, "r", 850, base=70.0,   step=0)
        write_pressure_level_message(f, "q", 850, base=0.008,  step=0)
        write_pressure_level_message(f, "t", 500, base=243.15, step=0)
    print(f"wrote {pl_path} ({pl_path.stat().st_size} bytes)")

    # ECMWF accumulated-radiation fixture: since-init surface radiation as
    # GRIB2 accumulations (J/m², typeOfStatisticalProcessing=1). The ingester
    # must route each to its *_acc code (ssrd -> ssrd_acc, ...) and store J/m².
    accum_path = FIXTURE_DIR / "ifs_radiation_accum_006.grib2"
    with open(accum_path, "wb") as f:
        write_accumulated_message(f, "ssrd", base=3_240_000.0, end_step=6)
        write_accumulated_message(f, "ssr",  base=2_700_000.0, end_step=6)
        write_accumulated_message(f, "strd", base=8_200_000.0, end_step=6)
        write_accumulated_message(f, "str",  base=-1_080_000.0, end_step=6)
    print(f"wrote {accum_path} ({accum_path.stat().st_size} bytes)")

    # CMC-style fixture: total precipitation and total cloud cover encoded
    # as their WMO triplets (0,1,8) and (0,6,1). eccodes returns
    # shortName='unknown' for both; the ingester's triplet fallback in
    # _convert_to_om recovers the canonical param. The third message uses
    # a triplet that's not in the fallback table -- it must be skipped.
    cmc_path = FIXTURE_DIR / "cmc_wmo_triplet.grib2"
    with open(cmc_path, "wb") as f:
        write_wmo_triplet_message(f, 0, 1, 8, base=2.5, step=3)   # tp (kg/m**-2)
        write_wmo_triplet_message(f, 0, 6, 1, base=40.0, step=3)  # tcc (%)
        write_wmo_triplet_message(f, 0, 16, 193, base=0.0, step=3)  # genuinely unknown
    print(f"wrote {cmc_path} ({cmc_path.stat().st_size} bytes)")

    # IFS precip-family fixture: since-init snowfall and convective
    # precipitation in ECMWF's published units (m of water equivalent and m),
    # plus the instantaneous ptype category field.
    ifs_precip_path = FIXTURE_DIR / "ifs_precip_006.grib2"
    with open(ifs_precip_path, "wb") as f:
        write_accumulated_message(f, "sf", base=0.0025, end_step=6)
        write_accumulated_message(f, "cp", base=0.0018, end_step=6)
        write_message(f, "ptype", 5.0, 6)
    print(f"wrote {ifs_precip_path} ({ifs_precip_path.stat().st_size} bytes)")

    # DWD precip-family fixture: rain cells publish under rate names and rate
    # units (lsrr, crr) as accumulations; snow, graupel and hail under amount
    # names (lsfwe, csfwe, tgrp, HAIL_GSP). HAIL_GSP resolves through the
    # edzw local table and cannot be set by shortName.
    dwd_precip_path = FIXTURE_DIR / "dwd_precip_006.grib2"
    with open(dwd_precip_path, "wb") as f:
        write_accumulated_message(f, "lsrr", base=5.0, end_step=6)
        write_accumulated_message(f, "crr", base=2.5, end_step=6)
        write_accumulated_message(f, "lsfwe", base=1.25, end_step=6)
        write_accumulated_message(f, "csfwe", base=0.75, end_step=6)
        write_accumulated_message(f, "tgrp", base=0.5, end_step=6)
        write_accumulated_triplet_message(
            f, 0, 1, 73, base=0.25, end_step=6,
            centre="edzw", local_tables_version=1,
        )
    print(f"wrote {dwd_precip_path} ({dwd_precip_path.stat().st_size} bytes)")

    # Snowpack family under the identities real messages carry: W_SNOW
    # publishes as the SDWE triplet (0, 1, 60), RHO_SNOW as rsn, and DWD's
    # geometric snow depth H_SNOW as the SNOD triplet (0, 1, 11).
    dwd_snow_path = FIXTURE_DIR / "dwd_snowpack_006.grib2"
    with open(dwd_snow_path, "wb") as f:
        write_wmo_triplet_message(f, 0, 1, 60, base=12.5, step=6)
        write_message(f, "rsn", 150.0, 6)
        write_wmo_triplet_message(f, 0, 1, 11, base=0.083, step=6)
    print(f"wrote {dwd_snow_path} ({dwd_snow_path.stat().st_size} bytes)")

    # ECMWF's sd under its local identity (m of water equivalent) + rsn.
    ifs_snow_path = FIXTURE_DIR / "ifs_snowpack_006.grib2"
    with open(ifs_snow_path, "wb") as f:
        write_message(f, "sd", 0.0125, 6)
        write_message(f, "rsn", 150.0, 6)
    print(f"wrote {ifs_snow_path} ({ifs_snow_path.stat().st_size} bytes)")

    # GEM family under the identities real messages carry: the phase
    # accumulations resolve to integral shortNames (tirf, tsnowp, fzrawe),
    # and ice pellets keep their rate name under accumulation metadata
    # (iprate).
    gem_family_path = FIXTURE_DIR / "gem_family_006.grib2"
    with open(gem_family_path, "wb") as f:
        write_accumulated_message(f, "acpcp", base=0.9, end_step=6)   # cp
        write_accumulated_message(f, "tirf", base=1.6, end_step=6)    # arain
        write_accumulated_message(f, "tsnowp", base=0.8, end_step=6)  # sfwe
        write_accumulated_message(f, "fzrawe", base=0.3, end_step=6)  # fp
        write_accumulated_message(f, "iprate", base=0.2, end_step=6)  # ip
        write_message(f, "sde", 0.083, 6)                            # sd
        write_message(f, "rsn", 150.0, 6)                            # sden
        write_message(f, "sdwe", 12.5, 6)                            # sdwe
        write_message(f, "ptype", 5.0, 6)                            # ptype
    print(f"wrote {gem_family_path} ({gem_family_path.stat().st_size} bytes)")

    # eccodes indexes for steps 0 and 6 only — step 12 left without
    # so tests exercise both the index path and the scan path
    for step in [0, 6]:
        for typ in ["cf", "pf"]:
            grib = FIXTURE_DIR / f"{typ}_{step:03d}.grib2"
            gidx = grib.with_suffix(".gidx")
            idx = eccodes.codes_index_new_from_file(str(grib), ["shortName"])
            eccodes.codes_index_write(idx, str(gidx))
            eccodes.codes_index_release(idx)
            print(f"wrote {gidx} ({gidx.stat().st_size} bytes)")

    # -- OM fixtures (meteorological display units) --
    from omfiles import OmFileWriter

    # Conversion: K → °C for 2t/2d
    OM_CONVERSIONS = {"2d": -273.15, "2t": -273.15}
    OM_SF = 20.0  # 0.05°C precision, matching the encoding table

    om_dir = FIXTURE_DIR / "om"
    om_dir.mkdir(exist_ok=True)

    for step in STEPS:
        for mt, members in [("cf", [0]), ("pf", PF_MEMBERS)]:
            n_members = len(members)
            for param, base in PARAMS.items():
                # 3D layout: [ny, nx, n_members]
                arr = np.full((NJ, NI, n_members), np.nan, dtype=np.float32)
                offset = OM_CONVERSIONS.get(param, 0.0)
                for i, m in enumerate(members):
                    flat = (make_values(base, step, m) + offset).astype(np.float32)
                    arr[:, :, i] = flat.reshape(NJ, NI)

                om_path = om_dir / f"{mt}_{param}_{step:03d}.om"
                writer = OmFileWriter(str(om_path))
                data_var = writer.write_array(
                    arr, chunks=[8, 8, n_members],
                    scale_factor=OM_SF, add_offset=0.0,
                    compression="pfor_delta_2d",
                    name="data",
                )
                grid_var = writer.write_scalar("ecmwf_0.25_180", name="grid")
                unit_var = writer.write_scalar("°C", name="unit")
                root = writer.write_group("root", children=[data_var, grid_var, unit_var])
                writer.close(root)
            print(f"wrote {mt}_{step:03d} om files ({om_path.stat().st_size} bytes each)")


def main_netcdf():
    """Met Office-shaped NetCDF fixtures for the read_netcdf_fields tests."""
    FIXTURE_DIR.mkdir(exist_ok=True)
    # Deterministic UM, 10 km grid: screen temperature, step 0, 283.15 K = 10°C.
    # height=1.5 is the screen-level coordinate the reader maps to 2t.
    p = FIXTURE_DIR / "mo_det_2t.nc"
    write_netcdf(p, "air_temperature", "K", 283.15, _MO_10KM,
                 forecast_period=0, height=1.5)
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    # MOGREPS-G ensemble, 20 km grid: 3 realizations, step 1 (3600s).
    p = FIXTURE_DIR / "mo_ens_2t.nc"
    write_netcdf(p, "air_temperature", "K", 283.15, _MO_20KM,
                 forecast_period=3600, realizations=[0, 1, 2], height=1.5)
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    # MOGREPS-G-shaped multi-height cloud fraction, step 1.
    p = FIXTURE_DIR / "mo_ens_cloud_cover.nc"
    write_netcdf_cloud_cover(
        p, _MO_20KM, forecast_period=3600, realizations=[0, 1],
    )
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    p = FIXTURE_DIR / "mo_ens_cloud_cover_reordered.nc"
    write_netcdf_cloud_cover(
        p, _MO_20KM, forecast_period=3600, realizations=[0, 1],
        dimension_order=("height", "realization", "latitude", "longitude"),
    )
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    p = FIXTURE_DIR / "mo_ens_cloud_cover_accum.nc"
    write_netcdf_cloud_cover(
        p, _MO_20KM, forecast_period=3600, realizations=[0, 1], period=1,
    )
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    p = FIXTURE_DIR / "mo_ens_pressure_cloud.nc"
    write_netcdf_pressure_levels(
        p, _MO_20KM, forecast_period=3600, realizations=[0, 1],
        var_name="cloud_volume_fraction_in_atmosphere_layer", units="1",
        values=[0.25, 0.75],
    )
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    p = FIXTURE_DIR / "mo_ens_pressure_z.nc"
    write_netcdf_pressure_levels(
        p, _MO_20KM, forecast_period=3600, realizations=[0],
        var_name="geopotential_height", units="m", values=[5500.0, 1500.0],
    )
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    # Deterministic UM precip accumulation, 10 km, PT01H window (step 1):
    # 0.0005 m lwe = 0.5 mm. period=1 writes forecast_period_bnds=[0,3600]
    # so the reader derives the 1 h window (-> tp~1h) from the file.
    p = FIXTURE_DIR / "mo_det_tp1h.nc"
    write_netcdf(p, "lwe_thickness_of_precipitation_amount", "m", 0.0005,
                 _MO_10KM, forecast_period=3600, period=1)
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    # UKV deterministic on the LAEA 2 km grid: screen temperature, step 0.
    p = FIXTURE_DIR / "mo_uk_det_2t.nc"
    write_netcdf_laea(p, "air_temperature", "K", 283.15, _MO_UK_2KM,
                      forecast_period=0, height=1.5)
    print(f"wrote {p} ({p.stat().st_size} bytes)")
    # MOGREPS-UK ensemble on the LAEA grid: 3 realizations, step 1 (3600s).
    # Realization 0 is the control (drives the ef -> cf/pf split downstream).
    p = FIXTURE_DIR / "mo_uk_ens_2t.nc"
    write_netcdf_laea(p, "air_temperature", "K", 283.15, _MO_UK_2KM,
                      forecast_period=3600, realizations=[0, 1, 2], height=1.5)
    print(f"wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
    main_netcdf()
