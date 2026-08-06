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


def resolve_pf_forecasts(store, run, valid_time: str, params: list[str]):
    """Return complete PF forecast records for one run and valid time.

    The mapping retains one entry per logical parameter even when several
    records refer to the same physical OM file.  ``None`` means the requested
    input set is not ready.
    """
    if not params or len(set(params)) != len(params):
        raise ValueError("params must contain unique logical parameters")

    forecasts = store.get_forecasts(run, params)
    selected = {
        forecast.param: forecast
        for forecast in forecasts
        if forecast.valid_time == valid_time
        and forecast.member_type.value == "pf"
    }
    if set(selected) != set(params):
        missing = set(params) - set(selected)
        log.info("pf forecasts incomplete for %s: missing %d params (%s…)",
                  valid_time, len(missing), ", ".join(sorted(missing)[:3]))
        return None
    if any(not forecast.file_path.exists() for forecast in selected.values()):
        missing_files = [f.param for f in selected.values() if not f.file_path.exists()]
        log.info("pf forecast files not on disk for %s: %s",
                  valid_time, ", ".join(missing_files[:3]))
        return None
    return {param: selected[param] for param in params}


def pf_risk_map(
    forecasts,
    pressure_levels: list[str],
    grid,
    eclipse_path: EclipsePath,
    *,
    bounds: tuple[float, float, float, float] = (35.0, 45.0, -11.0, 5.0),
    dem_data_dir: str | Path | None = None,
) -> np.ndarray:
    """Calculate PF ray risk for native cells inside the eclipse path."""
    min_lat, max_lat, min_lon, max_lon = bounds

    if min_lat > max_lat or min_lon > max_lon:
        raise ValueError("bounds must be (min_lat, max_lat, min_lon, max_lon)")
    if not forecasts:
        raise ValueError("forecasts must not be empty")
    with open_pf_data(forecasts, pressure_levels) as (z_data, cc_data):
        members = z_data[0].shape[-1]
        result = np.full((grid.nj, grid.ni, members), np.nan, dtype=np.float32)
        for row in range(grid.nj):
            observer_lat = grid.lat0 - row * grid.dlat
            if not min_lat <= observer_lat <= max_lat:
                continue
            for col in range(grid.ni):
                observer_lon = grid.lon0 + col * grid.dlon
                if not min_lon <= observer_lon <= max_lon:
                    continue
                event = closest_centreline_time(
                    eclipse_path, observer_lat, observer_lon,
                )
                if event is None:
                    raise ValueError("eclipse centreline has no segments")
                elevation = dem90_elevation(
                    observer_lat, observer_lon, data_dir=dem_data_dir,
                )
                if np.isnan(elevation):
                    raise ValueError("DEM data is incomplete")
                solar_elevation, solar_azimuth = solar_position(
                    observer_lat, observer_lon, event,
                )
                if solar_elevation < 1.0:
                    continue
                result[row, col] = ray_cloud_risk(
                    z_data, cc_data, grid,
                    observer_lat=observer_lat,
                    observer_lon=observer_lon,
                    observer_altitude_m=elevation,
                    solar_elevation=solar_elevation,
                    solar_azimuth=solar_azimuth,
                )
        return np.nanmean(result, axis=2), np.nanpercentile(result, 90, axis=2)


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
    *,
    data_dir: str | Path | None = None,
) -> float:
    """Read one Copernicus DEM90 value using the producer's indexing scheme."""
    if lat <= -90 or lat >= 90 or lon < -180 or lon >= 180:
        return math.nan

    lati = int(lat) - 1 if lat < 0 else int(lat)
    latrow = int(lat * 1200 + 90 * 1200) % 1200
    px = _dem_pixels_per_degree(lat)
    lonrow = int((lon + 180) * px)
    root = Path(data_dir) if data_dir is not None else Path(os.environ["ECMWF_DATA_DIR"]) / "copernicus_dem90"

    path = root / f"lat_{lati}.om"
    if not path.exists():
        raise FileNotFoundError(path)
    with OmFileReader(str(path)) as reader:
        return float(np.asarray(reader[latrow:latrow + 1, lonrow:lonrow + 1]).ravel()[0])

from ecmwf_charts.eclipse_render import render_risk_map
from ecmwf_charts.reader import GRID_REGISTRY


_PRESSURES = [
    1000, 975, 950, 925, 900, 850, 800, 750, 700, 650,
    600, 550, 500, 450, 400, 375, 350, 325, 300, 275,
    250, 225, 200, 175, 150, 125, 100, 70, 50, 40, 30, 20, 10,
]
_LEVELS = [f"{pressure}hPa" for pressure in _PRESSURES]
_BOUNDS = (35.0, 45.0, -11.0, 5.0)
_EXTENT = _BOUNDS
_CALCULATION_PARAMS = [
    f"{prefix}@{pressure}hPa"
    for prefix in ("z", "cc")
    for pressure in _PRESSURES
]


def _run_directory(data_dir: Path, run) -> Path:
    if run.init_time is None:
        return data_dir / run.model / "analysis"
    return data_dir / run.model / f"{run.init_time:%Y-%m-%d-%Hz}"


def _grid_for_forecasts(forecasts):
    path = next(iter(forecasts.values())).file_path
    with OmFileReader(str(path)) as reader:
        return GRID_REGISTRY[reader.get_child_by_name("grid").read_scalar()]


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


def _atomic_render(risk, grid, path, output_path, *, data_dir):
    temporary = output_path.with_suffix(".tmp.png")
    try:
        render_risk_map(
            risk, grid, path, temporary,
            coastline_path=_NATURAL_EARTH / "coastline_10m.geojson",
            boundaries_path=_NATURAL_EARTH / "admin_0_boundary_lines_land_10m.geojson",
            places_path=_NATURAL_EARTH / "populated_places_10m.geojson",
            extent=_EXTENT,
        )
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)


def generate_eclipse_products(store: Store, data_dir: str | Path) -> list[Path]:
    data_dir = Path(data_dir)
    path = read_eclipse_path(_ECLIPSE_PATH)
    generated = []

    run = store.get_latest_run("ukmo-global")
    if run is None:
        log.info("no ukmo-global run available")
        return generated
    log.info("latest ukmo-global run: %s", run.id)
    if not _dem_ready(data_dir, _BOUNDS):
        log.info("DEM data not ready for bounds %s", _BOUNDS)
        return generated

    run_dir = _run_directory(data_dir, run)
    if not run_dir.is_dir():
        log.warning("run directory missing: %s", run_dir)
        return generated
    for step in (18, 19):
        valid_time, label = _target(step)
        outputs = {
            aggregation: run_dir / f"eclipse-risk-2026-08-12-{label}-{aggregation}.png"
            for aggregation in ("mean", "p90")
        }
        if all(output.exists() for output in outputs.values()):
            log.info("step %s: all outputs exist, skipping", label)
            continue
        forecasts = resolve_pf_forecasts(
            store, run, valid_time, _CALCULATION_PARAMS,
        )
        if forecasts is None:
            log.info("step %s: forecasts not ready for %s", label, valid_time)
            continue
        try:
            grid = _grid_for_forecasts(forecasts)
            mean, p90 = pf_risk_map(
                forecasts, _LEVELS, grid, path,
                bounds=_BOUNDS,
                dem_data_dir=data_dir / "copernicus_dem90",
            )
        except (FileNotFoundError, ValueError) as exc:
            log.warning("step %s: risk map failed: %r", label, exc)
            continue
        for aggregation, risk in (("mean", mean), ("p90", p90)):
            if outputs[aggregation].exists():
                continue
            log.info("rendering %s", outputs[aggregation].name)
            _atomic_render(risk, grid, path, outputs[aggregation], data_dir=data_dir)
            generated.append(outputs[aggregation])
    if generated:
        log.info("generated %d eclipse products", len(generated))
    return generated
