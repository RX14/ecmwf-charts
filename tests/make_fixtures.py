"""Generate synthetic GRIB and OM fixtures for testing.

Creates cf and pf files on the real ECMWF 0.25° grid (1440×721),
grid_simple packing, 2 params (2d, 2t). Values are deterministic
so tests can assert exact numbers. OM fixtures mirror the GRIB data
in meteorological display units.

Run this once: uv run python tests/make_fixtures.py
"""

from pathlib import Path

import eccodes
import numpy as np

FIXTURE_DIR = Path(__file__).parent / "fixtures"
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

# Météo-France AROME 0.01° EURW1S100 — regional, lon0 in 0-360 convention.
AROME_GRID = {
    "Ni": 2801, "Nj": 1791,
    "latitudeOfFirstGridPointInDegrees": 55.4,
    "latitudeOfLastGridPointInDegrees": 37.5,
    "longitudeOfFirstGridPointInDegrees": 348.0,
    "longitudeOfLastGridPointInDegrees": 16.0,
    "iDirectionIncrementInDegrees": 0.01,
    "jDirectionIncrementInDegrees": 0.01,
}
AROME_N_GRID = AROME_GRID["Ni"] * AROME_GRID["Nj"]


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


def write_unknown_message(f, base: float, grid: dict = GRID):
    """A message whose discipline/category/paramNumber falls outside any loaded
    eccodes table — read back as shortName='unknown'. Mirrors Météo-France
    local-table products that the ingester must skip."""
    msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    for k, v in grid.items():
        eccodes.codes_set(msgid, k, v)
    eccodes.codes_set(msgid, "packingType", "grid_simple")
    eccodes.codes_set(msgid, "bitsPerValue", 16)
    eccodes.codes_set(msgid, "discipline", 0)
    eccodes.codes_set(msgid, "parameterCategory", 16)
    eccodes.codes_set(msgid, "parameterNumber", 193)
    eccodes.codes_set(msgid, "dataDate", 20260410)
    eccodes.codes_set(msgid, "dataTime", 1200)
    eccodes.codes_set(msgid, "stepRange", "0")
    eccodes.codes_set_values(msgid, make_values(base, 0, 0, n=grid["Ni"] * grid["Nj"]))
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

    # AROME-style fixture: sp (Pa) and CAPE_INS (m**2 s**-2) for unit-table tests.
    # CAPE_INS is a Météo-France local shortName, only resolvable under centre=lfpw.
    arome_path = FIXTURE_DIR / "arome_units.grib2"
    with open(arome_path, "wb") as f:
        write_message(f, "sp", 101325.0, 0, grid=AROME_GRID)
        write_message(f, "CAPE_INS", 1500.0, 0, centre="lfpw", grid=AROME_GRID)
        write_unknown_message(f, 0.0, grid=AROME_GRID)
    print(f"wrote {arome_path} ({arome_path.stat().st_size} bytes)")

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


if __name__ == "__main__":
    main()
