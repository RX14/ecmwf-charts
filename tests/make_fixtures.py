"""Generate small synthetic GRIB fixtures for testing.

Creates cf and pf files with a 4x4 grid, grid_simple packing, 2 params (2d, 2t).
Values are deterministic so tests can assert exact numbers.

Run this once: uv run python tests/make_fixtures.py
"""

from pathlib import Path

import eccodes
import numpy as np

FIXTURE_DIR = Path(__file__).parent / "fixtures"
STEPS = [0, 6, 12]
PF_MEMBERS = [1, 2, 3]
PARAMS = {"2d": 273.15, "2t": 283.15}  # base values in Kelvin

# 4x4 grid centred on ~52.5N, 13.5E
GRID = {
    "Ni": 4, "Nj": 4,
    "latitudeOfFirstGridPointInDegrees": 53.0,
    "latitudeOfLastGridPointInDegrees": 52.0,
    "longitudeOfFirstGridPointInDegrees": 13.0,
    "longitudeOfLastGridPointInDegrees": 14.0,
    "iDirectionIncrementInDegrees": 0.333,
    "jDirectionIncrementInDegrees": 0.333,
}


def make_values(base: float, step: int, member: int) -> np.ndarray:
    """Deterministic values: base + step/10 + member/100 + grid_index/1000."""
    return np.array([base + step / 10 + member / 100 + i / 1000 for i in range(16)])


def write_message(f, param: str, base: float, step: int, member: int | None = None):
    msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    for k, v in GRID.items():
        eccodes.codes_set(msgid, k, v)
    eccodes.codes_set(msgid, "packingType", "grid_simple")
    eccodes.codes_set(msgid, "bitsPerValue", 16)
    eccodes.codes_set(msgid, "shortName", param)
    eccodes.codes_set(msgid, "dataDate", 20260410)
    eccodes.codes_set(msgid, "dataTime", 1200)
    eccodes.codes_set(msgid, "stepRange", str(step))
    if member is not None:
        eccodes.codes_set(msgid, "productDefinitionTemplateNumber", 1)
        eccodes.codes_set(msgid, "number", member)
    eccodes.codes_set_values(msgid, make_values(base, step, member or 0))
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

        # PF file: one message per param per member
        pf_path = FIXTURE_DIR / f"pf_{step:03d}.grib2"
        with open(pf_path, "wb") as f:
            for param, base in PARAMS.items():
                for member in PF_MEMBERS:
                    write_message(f, param, base, step, member)
        print(f"wrote {pf_path} ({pf_path.stat().st_size} bytes)")

    # CCSDS-encoded variant of cf_000 for re-encoding tests
    ccsds_path = FIXTURE_DIR / "cf_000_ccsds.grib2"
    reencode_to_ccsds(FIXTURE_DIR / "cf_000.grib2", ccsds_path)
    print(f"wrote {ccsds_path} ({ccsds_path.stat().st_size} bytes)")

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


if __name__ == "__main__":
    main()
