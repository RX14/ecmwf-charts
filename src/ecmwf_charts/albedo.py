"""Surface-albedo climatology lookup.

Full (sun-exposed) UTCI needs net shortwave, ``ssr = ssrd*(1 - albedo)``. Models
that publish neither ssr nor an albedo (AIFS) take the albedo from here instead.
Surface albedo is a persistent geographic property, not a weather field
(interannual July std ~0.002 over land, ~0 in heat-stress regions), so a fixed
monthly climatology is the physically correct estimator -- no live field needed.

The asset (``assets/albedo_climatology.om``, ERA5 monthly forecast albedo, 0.25
deg, 12 months) is a static ``[lat, lon, month]`` grid; see
``scripts/build_albedo_climatology.py`` for provenance. Lookup is nearest cell;
the OM reader is opened once, lazily, and mmap'd for the process lifetime.
"""
from pathlib import Path

import numpy as np
from omfiles import OmFileReader

_ASSET = Path(__file__).parent / "assets" / "albedo_climatology.om"

# (data_var, latitudes, longitudes), opened on first lookup. The asset is
# static, so one open serves the process; mmap keeps resident cost near zero.
_GRID: tuple | None = None


def _open() -> tuple:
    global _GRID
    if _GRID is None:
        reader = OmFileReader(str(_ASSET))
        lats = np.asarray(reader.get_child_by_name("latitude")[:])
        lons = np.asarray(reader.get_child_by_name("longitude")[:])
        _GRID = (reader.get_child_by_name("data"), lats, lons)
    return _GRID


def surface_albedo(lat: float, lon: float, month: int) -> float:
    """Climatological surface albedo (0-1) at ``(lat, lon)`` for calendar
    ``month`` (1-12), from the nearest grid cell. Longitude is taken modulo 360
    so request points in -180..180 resolve against the asset's 0..360 grid."""
    data, lats, lons = _open()
    j = int(np.argmin(np.abs(lats - lat)))
    i = int(np.argmin(np.abs(lons - (lon % 360.0))))
    return float(np.asarray(data[j:j + 1, i:i + 1, month - 1:month]).ravel()[0])
