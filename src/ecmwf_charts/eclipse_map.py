"""Small proof-of-concept helpers for the eclipse cloud-risk map."""

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EclipsePathRow:
    utc: str
    northern_limit: tuple[float, float] | None
    southern_limit: tuple[float, float] | None
    centreline: tuple[float, float]
    diameter_ratio: float
    sun_altitude: float
    sun_azimuth: float | None
    path_width_km: int
    central_duration: str


@dataclass(frozen=True)
class EclipsePath:
    source_url: str
    rows: tuple[EclipsePathRow, ...]


def _point(value, name: str) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"invalid {name}")
    return float(value[0]), float(value[1])


def read_eclipse_path(path: str | Path) -> EclipsePath:
    with Path(path).open() as f:
        data = json.load(f)
    if not isinstance(data.get("source_url"), str):
        raise ValueError("source_url missing")
    raw_rows = data.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("rows missing or empty")
    rows = []
    for raw in raw_rows:
        try:
            centreline = _point(raw["centreline"], "centreline")
            if centreline is None:
                raise ValueError("centreline cannot be null")
            rows.append(EclipsePathRow(
                utc=str(raw["utc"]),
                northern_limit=_point(raw.get("northern_limit"), "northern_limit"),
                southern_limit=_point(raw.get("southern_limit"), "southern_limit"),
                centreline=centreline,
                diameter_ratio=float(raw["diameter_ratio"]),
                sun_altitude=float(raw["sun_altitude"]),
                sun_azimuth=None if raw.get("sun_azimuth") is None else float(raw["sun_azimuth"]),
                path_width_km=int(raw["path_width_km"]),
                central_duration=str(raw["central_duration"]),
            ))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid eclipse path row") from exc
    return EclipsePath(source_url=data["source_url"], rows=tuple(rows))


def solar_position(lat: float, lon: float, when):
    import pandas as pd
    import pvlib

    result = pvlib.solarposition.get_solarposition(
        pd.DatetimeIndex([when]), lat, lon,
    ).iloc[0]
    return float(result["apparent_elevation"]), float(result["azimuth"])


def solar_position_batch(times, lats, lons):
    """Vectorised solar position for many points at once.

    Returns an (N, 2) array of ``[apparent_elevation, azimuth]``.
    """
    import pvlib

    result = pvlib.solarposition.get_solarposition(times, lats, lons)
    return np.column_stack([result["apparent_elevation"].values,
                            result["azimuth"].values])


def closest_centreline_time(path: EclipsePath, lat: float, lon: float):
    """Return the time of the nearest point on the centreline track."""
    from datetime import datetime, timedelta, timezone

    point = (lon, lat)
    best = None
    for first, second in zip(path.rows, path.rows[1:]):
        start = (first.centreline[1], first.centreline[0])
        end = (second.centreline[1], second.centreline[0])
        direction = (end[0] - start[0], end[1] - start[1])
        length_squared = direction[0] ** 2 + direction[1] ** 2
        if length_squared == 0:
            continue
        fraction = max(0.0, min(1.0, (
            (point[0] - start[0]) * direction[0] +
            (point[1] - start[1]) * direction[1]
        ) / length_squared))
        nearest = (
            start[0] + fraction * direction[0],
            start[1] + fraction * direction[1],
        )
        distance_squared = (
            point[0] - nearest[0]
        ) ** 2 + (point[1] - nearest[1]) ** 2
        if best is None or distance_squared < best[0]:
            start_time = datetime.strptime(first.utc, "%H:%M").replace(
                year=2026, month=8, day=12, tzinfo=timezone.utc,
            )
            best = (distance_squared, start_time + timedelta(seconds=120 * fraction))
    return None if best is None else best[1]



from contextlib import contextmanager

from omfiles import OmFileReader


# Store resolution belongs to the job boundary; this helper remains here for
# callers that need to select complete PF records before opening OM data.



@contextmanager
def open_pf_data(forecasts, pressure_levels: list[str]):
    """Open ordered PF ``z`` and ``cc`` data children from forecast records."""
    readers = {}
    try:
        def data_for(param):
            path = forecasts[param].file_path
            if path not in readers:
                readers[path] = OmFileReader(str(path))
            return readers[path].get_child_by_name("data")

        z_data = [data_for(f"z@{level}") for level in pressure_levels]
        cc_data = [data_for(f"cc@{level}") for level in pressure_levels]
        yield z_data, cc_data
    finally:
        for reader in readers.values():
            reader.close()


@contextmanager
def open_cloud_layer_data(forecasts):
    """Open cloud layer data (lcc, mcc, hcc) from forecast records."""
    readers = {}
    try:
        def data_for(param):
            path = forecasts[param].file_path
            if path not in readers:
                readers[path] = OmFileReader(str(path))
            return readers[path].get_child_by_name("data")

        cc_data = [data_for(param) for param in ("lcc", "mcc", "hcc")]
        yield cc_data
    finally:
        for reader in readers.values():
            reader.close()


@contextmanager
def open_dem_data(bounds, data_dir):
    """Open all DEM90 latitude bands covering *bounds*."""
    min_lat, max_lat, _, _ = bounds
    root = Path(data_dir) if data_dir is not None else Path(os.environ["ECMWF_DATA_DIR"]) / "copernicus_dem90"
    readers: dict[int, OmFileReader] = {}
    try:
        for lati in range(int(min_lat), int(max_lat) + 1):
            path = root / f"lat_{lati}.om"
            if not path.exists():
                raise FileNotFoundError(path)
            readers[lati] = OmFileReader(str(path))
        yield readers
    finally:
        for reader in readers.values():
            reader.close()


def resolve_ensemble_forecasts(
    store, run, valid_time: str, params: list[str],
    member_types: set[str] = {"pf", "cf"},
):
    """Return forecast records for the requested member types.

    For pressure-level ray-tracing (MOGREPS-G), pass ``{"pf", "cf"}``.
    For cloud-layer ray-tracing (ICON-ART-EU), pass ``{"pf", "fc"}``
    — the deterministic run has the same lcc/mcc/hcc fields as the
    ensemble and can be weighted as the control.

    Returns a dict of ``{member_type: {param: ForecastFile}}`` for every
    member type that is complete.  Returns ``None`` when any member type
    that has started ingesting is still incomplete.
    """
    if not params or len(set(params)) != len(params):
        raise ValueError("params must contain unique logical parameters")

    forecasts = store.get_forecasts(run, params)
    wanted = member_types
    by_mt: dict[str, dict] = {}
    for forecast in forecasts:
        if forecast.valid_time != valid_time:
            continue
        mt = forecast.member_type.value
        if mt not in wanted:
            continue
        by_mt.setdefault(mt, {})[forecast.param] = forecast

    result = {}
    for mt in ("pf", "cf", "fc"):
        selected = by_mt.get(mt, {})
        if not selected:
            continue
        if set(selected) != set(params):
            missing = set(params) - set(selected)
            log.info("%s forecasts incomplete for %s: missing %d params (%s…)",
                     mt, valid_time, len(missing), ", ".join(sorted(missing)[:3]))
            return None
        if any(not forecast.file_path.exists() for forecast in selected.values()):
            missing_files = [f.param for f in selected.values() if not f.file_path.exists()]
            log.info("%s forecast files not on disk for %s: %s",
                     mt, valid_time, ", ".join(missing_files[:3]))
            return None
        result[mt] = {param: selected[param] for param in params}
    return result


def ensemble_risk_map(
    forecasts_by_mt: dict[str, dict],
    pressure_levels: list[str],
    eclipse_path: EclipsePath,
    *,
    bounds: tuple[float, float, float, float],
    dlat: float,
    dlon: float,
    dem_data_dir: str | Path,
    mode: str = "pressure_levels",
):
    """Calculate ensemble ray risk on a regular sampling grid.

    ``forecasts_by_mt`` is a dict of ``{member_type: {param: ForecastFile}}``
    from ``resolve_ensemble_forecasts``.  The cf member is weighted 2× in
    the aggregation.  Each member type may use a different forecast grid;
    the sampling grid is defined by *bounds*, *dlat*, and *dlon*.

    ``mode`` selects the ray-tracing kernel:
    - ``"pressure_levels"``: cc at 33 pressure levels with per-level z (MOGREPS-G).
    - ``"cloud_layers"``: three bulk cloud layers (lcc/mcc/hcc) with
      fixed height bands (ICON-ART, any model providing layer cloud cover).

    Returns ``(mean, p90)`` arrays on the sampling grid.
    """
    min_lat, max_lat, min_lon, max_lon = bounds

    if min_lat > max_lat or min_lon > max_lon:
        raise ValueError("bounds must be (min_lat, max_lat, min_lon, max_lon)")
    if not forecasts_by_mt:
        raise ValueError("forecasts must not be empty")

    nj = round((max_lat - min_lat) / dlat) + 1
    ni = round((max_lon - min_lon) / dlon) + 1

    # Phase 1a: compute per-cell event times + DEM
    cell_lats, cell_lons, cell_events, cell_elevations = [], [], [], []
    cell_rows, cell_cols = [], []
    with open_dem_data(bounds, dem_data_dir) as dem_data:
        for row in range(nj):
            lat = max_lat - row * dlat
            for col in range(ni):
                lon = min_lon + col * dlon
                event = closest_centreline_time(eclipse_path, lat, lon)
                if event is None:
                    raise ValueError("eclipse centreline has no segments")
                elevation = dem90_elevation(lat, lon, dem_data)
                if np.isnan(elevation):
                    raise ValueError("DEM data is incomplete")
                cell_rows.append(row)
                cell_cols.append(col)
                cell_lats.append(lat)
                cell_lons.append(lon)
                cell_events.append(event)
                cell_elevations.append(elevation)

    # Phase 1b: batch solar position for all cells at once
    import pandas as pd
    sol = solar_position_batch(
        pd.DatetimeIndex(cell_events),
        np.array(cell_lats), np.array(cell_lons),
    )
    cells = []
    for i in range(len(cell_lats)):
        if sol[i, 0] < 1.0:
            continue
        cells.append((cell_rows[i], cell_cols[i], cell_lats[i], cell_lons[i],
                      cell_elevations[i], sol[i, 0], sol[i, 1]))

    # Phase 2: ray-trace each member type with its own forecast grid.
    # cf is appended twice to give it 2× weight in the plain
    # mean/p90 aggregation below.
    all_risks = []
    for mt, forecasts in forecasts_by_mt.items():
        path = next(iter(forecasts.values())).file_path
        with OmFileReader(str(path)) as reader:
            forecast_grid = GRID_REGISTRY[reader.get_child_by_name("grid").read_scalar()]
        if mode == "cloud_layers":
            with open_cloud_layer_data(forecasts) as cc_data:
                members = cc_data[0].shape[-1]
                result = np.full((nj, ni, members), np.nan, dtype=np.float32)
                for row, col, lat, lon, elev, sol_el, sol_az in cells:
                    result[row, col] = layer_ray_cloud_risk(
                        cc_data, forecast_grid,
                        observer_lat=lat, observer_lon=lon,
                        observer_altitude_m=elev,
                        solar_elevation=sol_el, solar_azimuth=sol_az,
                    )
        else:
            with open_pf_data(forecasts, pressure_levels) as (z_data, cc_data):
                members = z_data[0].shape[-1]
                result = np.full((nj, ni, members), np.nan, dtype=np.float32)
                for row, col, lat, lon, elev, sol_el, sol_az in cells:
                    result[row, col] = ray_cloud_risk(
                        z_data, cc_data, forecast_grid,
                        observer_lat=lat, observer_lon=lon,
                        observer_altitude_m=elev,
                        solar_elevation=sol_el, solar_azimuth=sol_az,
                    )
        copies = 2 if mt in ("cf", "fc") else 1
        all_risks.extend([result] * copies)
        log.info("%s: %d members ×%d, %d valid cells", mt, members, copies,
                 np.count_nonzero(~np.isnan(result[:, :, 0])))

    combined = np.concatenate(all_risks, axis=2)
    return np.nanmean(combined, axis=2), np.nanpercentile(combined, 90, axis=2)


def cloud_risk(cc: np.ndarray) -> np.ndarray:

    """Calculate one direct cloud-area risk value per ensemble member."""
    values = np.asarray(cc, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("cloud cover must be a 2-D pressure-by-member array")
    clear = np.prod(1.0 - np.nan_to_num(values, nan=0.0) / 100.0, axis=0)
    return 1.0 - clear


def ray_cloud_risk(
    z_data: list,
    cc_data: list,
    grid,
    *,
    observer_lat: float,
    observer_lon: float,
    observer_altitude_m: float,
    solar_elevation: float,
    solar_azimuth: float,
) -> np.ndarray:
    """Calculate one ray-cloud risk score per member from OM data arrays."""
    if len(z_data) != len(cc_data) or not z_data:
        raise ValueError("z_data and cc_data must have matching non-empty levels")
    if solar_elevation <= 0:
        raise ValueError("solar elevation must be positive")

    observer_slices, _, _ = grid.nearest(observer_lat, observer_lon)
    observer_row = observer_slices[0].start
    observer_col = observer_slices[1].start
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    pressure_cloud = []

    for z_field, cc_field in zip(z_data, cc_data):
        heights = np.asarray(
            z_field[observer_row:observer_row + 1, observer_col:observer_col + 1, :]
        ).reshape(-1)
        clouds = []
        for member, height in enumerate(heights):
            if np.isnan(height):
                clouds.append(np.nan)
                continue
            distance_m = max(0.0, float(height) - observer_altitude_m)
            distance_m /= math.tan(math.radians(solar_elevation))
            destination_lon, destination_lat, _ = geod.fwd(
                observer_lon, observer_lat, solar_azimuth, distance_m,
            )
            destination_slices, _, _ = grid.nearest(destination_lat, destination_lon)
            destination_row = destination_slices[0].start
            destination_col = destination_slices[1].start
            value = np.asarray(
                cc_field[destination_row:destination_row + 1,
                         destination_col:destination_col + 1,
                         member:member + 1]
            ).reshape(-1)
            clouds.append(float(value[0]))
        pressure_cloud.append(clouds)

    return cloud_risk(np.asarray(pressure_cloud, dtype=np.float32))


# ICON-ART cloud layer boundaries in metres (bottom, top).
_CLOUD_LAYERS = [
    (0, 2000),      # lcc: low clouds
    (2000, 7000),   # mcc: mid clouds
    (7000, 12000),  # hcc: high clouds
]

# Height stepping resolution in metres.  Derived from the worst-case
# solar elevation (5°) and the forecast grid cell size (~5 km):
# step < cell_size × tan(5°) ≈ 5000 × 0.0875 ≈ 437 m → 400 m.
_CLOUD_LAYER_HEIGHT_STEP_M = 400.0


def layer_ray_cloud_risk(
    cc_data: list,
    grid,
    *,
    observer_lat: float,
    observer_lon: float,
    observer_altitude_m: float,
    solar_elevation: float,
    solar_azimuth: float,
) -> np.ndarray:
    """Calculate one ray-cloud risk score per member from cloud-layer data.

    Instead of pressure-level cc profiles, models like ICON-ART provide
    three bulk cloud layers (lcc/mcc/hcc).  The ray is traced from the
    observer through each layer at ``_CLOUD_LAYER_HEIGHT_STEP_M``
    intervals.  At each step the layer's cc is sampled at the ray's
    horizontal position; the maximum cc per layer becomes that layer's
    risk contribution.

    Risk = 1 − ∏(1 − max_cc_layer / 100) across the three layers.
    """
    if len(cc_data) != 3:
        raise ValueError("cc_data must have exactly 3 layers (lcc, mcc, hcc)")
    if solar_elevation <= 0:
        raise ValueError("solar elevation must be positive")

    observer_slices, _, _ = grid.nearest(observer_lat, observer_lon)
    from pyproj import Geod
    geod = Geod(ellps="WGS84")

    # Determine member count from the first layer at the observer.
    # (*slices, :) works for both regular (row, col) and unstructured
    # (cell_idx) grids.
    members = np.asarray(cc_data[0][(*observer_slices, slice(None))]).flatten().shape[0]

    # Max cc observed per layer × member.
    max_cc = np.zeros((3, members), dtype=np.float32)

    tan_elev = math.tan(math.radians(solar_elevation))

    for layer_idx, (z_bot, z_top) in enumerate(_CLOUD_LAYERS):
        # Step through this layer from bottom to top.
        h = max(z_bot, observer_altitude_m)
        while h <= z_top:
            distance_m = max(0.0, h - observer_altitude_m) / tan_elev
            dest_lon, dest_lat, _ = geod.fwd(
                observer_lon, observer_lat, solar_azimuth, distance_m,
            )
            try:
                dest_slices, _, _ = grid.nearest(dest_lat, dest_lon)
            except Exception:
                h += _CLOUD_LAYER_HEIGHT_STEP_M
                continue
            cc_vals = np.asarray(cc_data[layer_idx][(*dest_slices, slice(None))]).flatten()
            max_cc[layer_idx] = np.maximum(max_cc[layer_idx], cc_vals)
            h += _CLOUD_LAYER_HEIGHT_STEP_M

    # Risk = 1 - product of clear fractions across layers.
    clear = np.prod(1.0 - max_cc / 100.0, axis=0)
    return 1.0 - clear


def _dem_pixels_per_degree(lat: float) -> int:
    if lat < -85:
        return 120
    if lat < -80:
        return 240
    if lat < -70:
        return 400
    if lat < -60:
        return 600
    if lat < -50:
        return 800
    if lat < 50:
        return 1200
    if lat < 60:
        return 800
    if lat < 70:
        return 600
    if lat < 80:
        return 400
    if lat < 85:
        return 240
    return 120


def dem90_elevation(
    lat: float,
    lon: float,
    dem_data: dict[int, OmFileReader],
) -> float:
    """Read one Copernicus DEM90 value using the producer's indexing scheme."""
    if lat <= -90 or lat >= 90 or lon < -180 or lon >= 180:
        return math.nan

    lati = int(lat) - 1 if lat < 0 else int(lat)
    latrow = int(lat * 1200 + 90 * 1200) % 1200
    px = _dem_pixels_per_degree(lat)
    lonrow = int((lon + 180) * px)
    reader = dem_data[lati]
    return float(np.asarray(reader[latrow:latrow + 1, lonrow:lonrow + 1]).item())

from ecmwf_charts.eclipse_render import render_risk_map
from ecmwf_charts.offices import expected_for_run
from ecmwf_charts.reader import GRID_REGISTRY


_PRESSURES = [
    1000, 975, 950, 925, 900, 850, 800, 750, 700, 650,
    600, 550, 500, 450, 400, 375, 350, 325, 300, 275,
    250, 225, 200, 175, 150, 125, 100, 70, 50, 40, 30, 20, 10,
]
_LEVELS = [f"{pressure}hPa" for pressure in _PRESSURES]
_BOUNDS = (35.0, 45.0, -11.0, 5.0)
_DLAT = 0.05
_DLON = 0.05
_CALCULATION_PARAMS = [
    f"{prefix}@{pressure}hPa"
    for prefix in ("z", "cc")
    for pressure in _PRESSURES
]

# ICON-ART-EU cloud layer params for the cloud_layers mode.
_ICON_CLOUD_PARAMS = ["lcc", "mcc", "hcc"]


def _run_directory(data_dir: Path, run) -> Path:
    if run.init_time is None:
        return data_dir / run.model / "analysis"
    return data_dir / run.model / f"{run.init_time:%Y-%m-%d-%Hz}"


def _dem_ready(data_dir: Path, bounds: tuple[float, float, float, float]) -> bool:
    min_lat, max_lat, _, _ = bounds
    bands = range(int(min_lat), int(max_lat) + 1)
    return all((data_dir / "copernicus_dem90" / f"lat_{band}.om").exists() for band in bands)


_ECLIPSE_PATH = Path(__file__).parent / "assets" / "eclipse_path_2026-08-12.json"
_NATURAL_EARTH = Path(__file__).parent / "assets" / "natural_earth"


def _target(step: int) -> tuple[str, str]:
    valid_time = f"2026-08-12T{step:02d}:00:00"
    label = f"{step:02d}z"
    return valid_time, label


def _atomic_render(risk, bounds, dlat, dlon, path, output_path):
    temporary = output_path.with_suffix(".tmp.png")
    try:
        render_risk_map(
            risk, path, temporary,
            bounds=bounds, dlat=dlat, dlon=dlon,
            coastline_path=_NATURAL_EARTH / "coastline_10m.geojson",
            boundaries_path=_NATURAL_EARTH / "admin_0_boundary_lines_land_10m.geojson",
            places_path=_NATURAL_EARTH / "populated_places_10m.geojson",
        )
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)


def _generate_for_run(store, data_dir, eclipse_path, run, *, params, mode) -> list[Path]:
    generated = []
    run_dir = _run_directory(data_dir, run)
    if not run_dir.is_dir():
        return generated

    # Intersect what we want with what the run actually publishes, so
    # we only wait for member types and valid times that exist.
    targets = [_target(step) for step in (18, 19)]
    desired = {
        (mt, param, vt)
        for mt in ("fc", "cf", "pf")
        for param in params
        for vt, _ in targets
    }
    expected = expected_for_run(run, since=run.init_time, until=None)
    available = desired & expected
    if not available:
        return generated

    expected_mts = {mt for mt, _, _ in available}
    expected_vts = {vt for _, _, vt in available}

    for valid_time, label in targets:
        if valid_time not in expected_vts:
            continue
        outputs = {
            aggregation: run_dir / f"eclipse-risk-2026-08-12-{label}-{aggregation}.png"
            for aggregation in ("mean", "p90")
        }
        if all(output.exists() for output in outputs.values()):
            continue
        forecasts = resolve_ensemble_forecasts(
            store, run, valid_time, params, member_types=expected_mts,
        )
        if forecasts is None:
            log.info("%s step %s: forecasts not ready", run.id, label)
            continue
        try:
            mean, p90 = ensemble_risk_map(
                forecasts, _LEVELS, eclipse_path,
                bounds=_BOUNDS, dlat=_DLAT, dlon=_DLON,
                dem_data_dir=data_dir / "copernicus_dem90",
                mode=mode,
            )
        except (FileNotFoundError, ValueError) as exc:
            log.warning("%s step %s: risk map failed: %r", run.id, label, exc)
            continue
        for aggregation, risk in (("mean", mean), ("p90", p90)):
            if outputs[aggregation].exists():
                continue
            log.info("rendering %s", outputs[aggregation].name)
            _atomic_render(risk, _BOUNDS, _DLAT, _DLON, eclipse_path, outputs[aggregation])
            generated.append(outputs[aggregation])
    return generated


def generate_eclipse_products(store: Store, data_dir: str | Path) -> list[Path]:
    data_dir = Path(data_dir)
    eclipse_path = read_eclipse_path(_ECLIPSE_PATH)
    generated = []

    if not _dem_ready(data_dir, _BOUNDS):
        log.info("DEM data not ready for bounds %s", _BOUNDS)
        return generated

    # MOGREPS-G: pressure-level cc/z ray-tracing.
    for run in store.list_runs(model="ukmo-global", has_data=True):
        if run.init_time is None:
            continue
        generated.extend(_generate_for_run(
            store, data_dir, eclipse_path, run,
            params=_CALCULATION_PARAMS, mode="pressure_levels",
        ))

    # ICON-ART-EU: cloud-layer (lcc/mcc/hcc) ray-tracing.
    for run in store.list_runs(model="icon-art-eu", has_data=True):
        if run.init_time is None:
            continue
        generated.extend(_generate_for_run(
            store, data_dir, eclipse_path, run,
            params=_ICON_CLOUD_PARAMS, mode="cloud_layers",
        ))

    if generated:
        log.info("generated %d eclipse products", len(generated))
    return generated
