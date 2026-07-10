"""Regenerate the surface-albedo climatology asset (assets/albedo_climatology.om).

Full (sun-exposed) UTCI needs net shortwave, ssr = ssrd*(1 - albedo). Models that
publish neither ssr nor an albedo (AIFS) take the albedo from this static
climatology -- surface albedo is a persistent geographic property, not a weather
field (interannual July std ~0.002 over land, ~0 in heat-stress regions), so a
fixed monthly map is the physically correct estimator.

End to end (needs Copernicus CDS credentials in ~/.cdsapirc or CDSAPI_URL/
CDSAPI_KEY):

    uv run --with cdsapi python scripts/build_albedo_climatology.py

It fetches ERA5 monthly-mean forecast albedo (the CDS request below is the
asset's provenance), averages the per-year monthly means into a 12-month
climatology, and writes one OM file (pfor_delta_2d packs the smooth field to
~7% of raw -- no downsampling). ``--nc FILE`` reuses an already-downloaded
NetCDF (skips CDS); ``--out PATH`` writes elsewhere than the committed asset.
"""
import argparse
import tempfile
from pathlib import Path

import netCDF4
import numpy as np
from omfiles import OmFileWriter

_ASSET = Path(__file__).resolve().parent.parent / "src/ecmwf_charts/assets/albedo_climatology.om"

# The CDS request that defines the asset. Multi-year so a single anomalous year
# can't skew it (interannual variation is negligible regardless).
_DATASET = "reanalysis-era5-single-levels-monthly-means"
_REQUEST = {
    "product_type": "monthly_averaged_reanalysis",
    "variable": "forecast_albedo",
    "year": [str(y) for y in range(2020, 2025)],
    "month": [f"{m:02d}" for m in range(1, 13)],
    "time": "00:00",
    "data_format": "netcdf",
}

# 0.001 albedo precision -> ~0.005 C UTCI, far below the field's own accuracy;
# stored ints stay in [0, ~900] so pfor_delta packs the smooth field tightly.
_SCALE = 1000.0


def fetch(nc_path: Path) -> None:
    """Download the ERA5 monthly forecast albedo defined by _REQUEST to nc_path."""
    import cdsapi

    cdsapi.Client().retrieve(_DATASET, _REQUEST, str(nc_path))


def build(nc_path: Path, om_path: Path) -> None:
    """Average the per-year monthly means into a [lat, lon, month] climatology
    and write it as a single OM file with its coordinate arrays."""
    ds = netCDF4.Dataset(nc_path)
    try:
        lat = np.asarray(ds["latitude"][:], dtype=np.float64)
        lon = np.asarray(ds["longitude"][:], dtype=np.float64)
        fal = np.asarray(ds["fal"][:], dtype=np.float64)          # (time, lat, lon)
        vt = ds["valid_time"]
        months = np.array([d.month for d in netCDF4.num2date(
            vt[:], vt.units, only_use_cftime_datetimes=False)])
    finally:
        ds.close()

    # order-independent: for each calendar month, mean over all its years
    clim = np.stack([fal[months == m].mean(0) for m in range(1, 13)], axis=-1)
    clim = clim.astype(np.float32)                                # (lat, lon, 12)
    print(f"climatology {clim.shape}  albedo range "
          f"{clim.min():.3f}..{clim.max():.3f}  mean {clim.mean():.3f}")

    writer = OmFileWriter(str(om_path))
    data = writer.write_array(clim, chunks=[16, 16, 12], scale_factor=_SCALE,
                              add_offset=0.0, compression="pfor_delta_2d", name="data")
    lat_v = writer.write_array(lat.astype(np.float32), chunks=[len(lat)],
                               scale_factor=100.0, add_offset=0.0,
                               compression="pfor_delta_2d", name="latitude")
    lon_v = writer.write_array(lon.astype(np.float32), chunks=[len(lon)],
                               scale_factor=100.0, add_offset=0.0,
                               compression="pfor_delta_2d", name="longitude")
    writer.close(writer.write_group("root", children=[data, lat_v, lon_v]))
    raw = clim.nbytes
    print(f"wrote {om_path} ({om_path.stat().st_size} bytes, "
          f"{100 * om_path.stat().st_size / raw:.1f}% of {raw} raw)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebuild the albedo climatology asset.")
    ap.add_argument("--out", type=Path, default=_ASSET, help="output OM path")
    ap.add_argument("--nc", type=Path, help="reuse this ERA5 NetCDF (skip CDS fetch)")
    args = ap.parse_args()

    if args.nc is not None:
        build(args.nc, args.out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        nc = Path(tmp) / "era5_fal.nc"
        fetch(nc)
        build(nc, args.out)


if __name__ == "__main__":
    main()
