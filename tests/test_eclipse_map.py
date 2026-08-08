from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from ecmwf_charts.eclipse_map import (
    EclipsePath,
    EclipsePathRow,
    dem90_elevation,
    open_dem_data,
    read_eclipse_path,
)


@contextmanager
def _fake_dem(bounds, data_dir):
    yield {}


def _synthetic_path():
    return EclipsePath(
        source_url="test",
        rows=(
            EclipsePathRow(
                utc="18:00", northern_limit=(41.0, 0.0),
                southern_limit=(39.0, 0.0), centreline=(40.0, 0.0),
                diameter_ratio=1.0, sun_altitude=10, sun_azimuth=270,
                path_width_km=200, central_duration="02m00.0s",
            ),
            EclipsePathRow(
                utc="18:02", northern_limit=(41.0, 2.0),
                southern_limit=(39.0, 2.0), centreline=(40.0, 2.0),
                diameter_ratio=1.0, sun_altitude=10, sun_azimuth=270,
                path_width_km=200, central_duration="02m00.0s",
            ),
        ),
    )


def test_closest_centreline_time_interpolates_along_track():
    from ecmwf_charts.eclipse_map import closest_centreline_time

    event = closest_centreline_time(_synthetic_path(), 40.0, 1.0)

    assert event is not None
    assert event.isoformat() == "2026-08-12T18:01:00+00:00"


def test_closest_centreline_time_is_used_for_any_bounded_point():
    from ecmwf_charts.eclipse_map import closest_centreline_time

    event = closest_centreline_time(_synthetic_path(), 42.0, 1.0)
    assert event is not None


ECLIPSE_ASSET = (
    Path(__file__).parents[1]
    / "src/ecmwf_charts/assets/eclipse_path_2026-08-12.json"
)


def test_reads_checked_in_eclipse_path_asset():
    path = read_eclipse_path(ECLIPSE_ASSET)

    assert path.source_url == (
        "https://eclipse.gsfc.nasa.gov/SEpath/SEpath2001/"
        "SE2026Aug12Tpath.html"
    )
    assert len(path.rows) == 48
    assert path.rows[0].utc == "17:02"
    assert path.rows[1].utc == "17:02"
    assert path.rows[-1].utc == "18:32"
    assert path.rows[-1].centreline == pytest.approx((38.68, 5.415))
    assert path.rows[-2].northern_limit == path.rows[-1].northern_limit
    assert path.rows[-1].northern_limit == pytest.approx((39.7083333, 6.34))


def test_eclipse_path_preserves_nasa_coordinates_and_metadata():
    row = read_eclipse_path(ECLIPSE_ASSET).rows[-3]

    assert row.centreline == pytest.approx((41.8166667, -3.185))
    assert row.northern_limit == pytest.approx((40.665, 3.295))
    assert row.southern_limit == pytest.approx((42.2633333, -7.2366667))
    assert row.sun_altitude == pytest.approx(8)
    assert row.sun_azimuth == pytest.approx(283)
    assert row.path_width_km == 294
    assert row.central_duration == "01m44.6s"


def test_eclipse_path_rejects_missing_asset(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_eclipse_path(tmp_path / "missing.json")


def test_eclipse_path_rejects_invalid_asset(tmp_path):
    asset = tmp_path / "invalid.json"
    asset.write_text("{}")

    with pytest.raises(ValueError, match="source_url"):
        read_eclipse_path(asset)



def test_eclipse_path_represents_missing_limit_as_none(tmp_path):
    import json

    source = json.loads(ECLIPSE_ASSET.read_text())
    source["rows"][-1]["northern_limit"] = None
    asset = tmp_path / "path.json"
    asset.write_text(json.dumps(source))

    row = read_eclipse_path(asset).rows[-1]
    assert row.northern_limit is None


def test_real_path_finds_spanish_centreline():
    path = read_eclipse_path(ECLIPSE_ASSET)
    from ecmwf_charts.eclipse_map import closest_centreline_time

    event = closest_centreline_time(path, 41.8166667, -3.185)

    assert event is not None
    assert event.hour == 18
    assert event.minute == 29
    assert event.second == 59


def test_real_path_uses_nearest_centreline_time_outside_corridor():
    path = read_eclipse_path(ECLIPSE_ASSET)
    from ecmwf_charts.eclipse_map import closest_centreline_time

    assert closest_centreline_time(path, 44.0, -3.185) is not None
    assert closest_centreline_time(path, 37.0, -3.185) is not None




def test_solar_position_at_spanish_centreline_is_low_and_westward():
    from datetime import datetime, timezone
    from ecmwf_charts.eclipse_map import solar_position

    elevation, azimuth = solar_position(
        41.8166667, -3.185,
        datetime(2026, 8, 12, 18, 30, tzinfo=timezone.utc),
    )

    assert elevation == pytest.approx(7.68, abs=0.05)
    assert azimuth == pytest.approx(283.1, abs=0.1)


def test_cloud_risk_multiplies_clear_fraction_per_member():
    from ecmwf_charts.eclipse_map import cloud_risk

    cc = np.array([
        [20.0, 40.0],
        [50.0, 0.0],
    ], dtype=np.float32)

    assert cloud_risk(cc) == pytest.approx([0.60, 0.40])


def test_cloud_risk_treats_missing_cloud_as_clear():
    from ecmwf_charts.eclipse_map import cloud_risk

    cc = np.array([
        [np.nan, np.nan],
        [50.0, 25.0],
    ], dtype=np.float32)

    assert cloud_risk(cc) == pytest.approx([0.50, 0.25])


def test_cloud_risk_requires_pressure_by_member_array():
    from ecmwf_charts.eclipse_map import cloud_risk

    with pytest.raises(ValueError, match="2-D"):
        cloud_risk(np.array([20.0, 40.0]))


def test_resolve_ensemble_forecasts_requires_complete_existing_paths(tmp_path):
    from datetime import datetime
    from ecmwf_charts.eclipse_map import resolve_ensemble_forecasts
    from ecmwf_charts.store import MemberType, Store

    store = Store(tmp_path / "store.db", tmp_path / "data")
    try:
        run = store.create_run("ukmo-global", datetime(2026, 8, 12, 0))
        valid_time = "2026-08-12T18:00:00"
        paths = {}
        for param in ("z@1000hPa", "cc@1000hPa"):
            path = tmp_path / f"{param}.om"
            path.touch()
            paths[param] = path
        store.register_forecasts(
            run, valid_time, MemberType.PF, "pf-source", list(paths.items()),
        )

        resolved = resolve_ensemble_forecasts(
            store, run, valid_time, ["z@1000hPa", "cc@1000hPa"],
            member_types={"pf"},
        )
    finally:
        store.close()

    assert resolved is not None
    assert "pf" in resolved
    assert {param: record.file_path for param, record in resolved["pf"].items()} == paths


def test_resolve_ensemble_forecasts_returns_none_for_missing_parameter(tmp_path):
    from datetime import datetime
    from ecmwf_charts.eclipse_map import resolve_ensemble_forecasts
    from ecmwf_charts.store import MemberType, Store

    store = Store(tmp_path / "store.db", tmp_path / "data")
    try:
        run = store.create_run("ukmo-global", datetime(2026, 8, 12, 0))
        path = tmp_path / "z.om"
        path.touch()
        store.register_forecasts(
            run, "2026-08-12T18:00:00", MemberType.PF, "pf-source",
            [("z@1000hPa", path)],
        )

        resolved = resolve_ensemble_forecasts(
            store, run, "2026-08-12T18:00:00",
            ["z@1000hPa", "cc@1000hPa"],
            member_types={"pf"},
        )
    finally:
        store.close()

    assert resolved is None


def test_resolve_ensemble_forecasts_returns_none_for_missing_path(tmp_path):
    from datetime import datetime
    from ecmwf_charts.eclipse_map import resolve_ensemble_forecasts
    from ecmwf_charts.store import MemberType, Store

    store = Store(tmp_path / "store.db", tmp_path / "data")
    try:
        run = store.create_run("ukmo-global", datetime(2026, 8, 12, 0))
        store.register_forecasts(
            run, "2026-08-12T18:00:00", MemberType.PF, "pf-source",
            [("z@1000hPa", tmp_path / "missing.om")],
        )
        resolved = resolve_ensemble_forecasts(
            store, run, "2026-08-12T18:00:00", ["z@1000hPa"],
            member_types={"pf"},
        )
    finally:
        store.close()

    assert resolved is None



def test_native_cell_centres_match_latlon_grid_nearest():
    from ecmwf_charts.reader import LatLonGrid

    grid = LatLonGrid(
        ni=3, nj=3, lat0=-89.90625, lon0=0.0,
        dlat=-0.1875, dlon=1.0,
    )

    for row in range(grid.nj):
        lat = grid.lat0 - row * grid.dlat
        slices, actual_lat, _ = grid.nearest(lat, 0.0)
        assert slices[0].start == row
        assert actual_lat == pytest.approx(lat)


def test_ensemble_risk_map_limits_work_to_requested_bounds(monkeypatch, tmp_path):
    from datetime import datetime
    import ecmwf_charts.eclipse_map as eclipse_map
    from ecmwf_charts.reader import GRID_REGISTRY, LatLonGrid
    from ecmwf_charts.store import ForecastFile, MemberType, Run

    GRID_REGISTRY["eclipse_test"] = LatLonGrid(
        ni=3, nj=1, lat0=0.0, lon0=0.0, dlat=-1.0, dlon=1.0,
    )
    fixture_dir = Path(__file__).parent / "fixtures" / "eclipse"
    run = Run("ukmo-global", datetime(2026, 8, 12))
    forecasts = {
        param: ForecastFile(
            run, "2026-08-12T18:00:00", MemberType.PF, param,
            fixture_dir / filename,
        )
        for param, filename in {
            "z@1000hPa": "z.om", "cc@1000hPa": "cc.om",
        }.items()
    }
    forecasts_by_mt = {"pf": forecasts}
    monkeypatch.setattr(eclipse_map, "dem90_elevation", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(eclipse_map, "solar_position_batch",
                        lambda times, lats, lons: np.column_stack([
                            np.full(len(times), 45.0),
                            np.full(len(times), 90.0),
                        ]))
    monkeypatch.setattr(eclipse_map, "open_dem_data", _fake_dem)
    calls = []
    monkeypatch.setattr(
        eclipse_map, "ray_cloud_risk",
        lambda *args, **kwargs: calls.append(
            (kwargs["observer_lat"], kwargs["observer_lon"])
        ) or np.array([0.2, 0.4]),
    )

    mean, p90 = eclipse_map.ensemble_risk_map(
        forecasts_by_mt, ["1000hPa"],
        _synthetic_path(), bounds=(39.5, 40.5, -0.5, 0.5), dlat=0.5, dlon=0.5,
        dem_data_dir="/dev/null",
    )

    assert mean.shape == (3, 3)
    assert p90.shape == (3, 3)
    assert len(calls) == 9  # all 3×3 cells sampled
    assert mean[0, 0] == pytest.approx(0.3)
    assert p90[0, 0] == pytest.approx(0.38)
    assert np.all(~np.isnan(mean))  # all cells have values


def test_ensemble_risk_map_skips_cells_below_one_degree_solar_elevation(monkeypatch):
    from datetime import datetime
    import ecmwf_charts.eclipse_map as eclipse_map
    from ecmwf_charts.reader import GRID_REGISTRY, LatLonGrid
    from ecmwf_charts.store import ForecastFile, MemberType, Run

    GRID_REGISTRY["eclipse_test"] = LatLonGrid(
        ni=3, nj=1, lat0=0.0, lon0=0.0, dlat=-1.0, dlon=1.0,
    )
    fixture_dir = Path(__file__).parent / "fixtures" / "eclipse"
    run = Run("ukmo-global", datetime(2026, 8, 12))
    forecasts = {
        param: ForecastFile(
            run, "2026-08-12T18:00:00", MemberType.PF, param,
            fixture_dir / filename,
        )
        for param, filename in {
            "z@1000hPa": "z.om", "cc@1000hPa": "cc.om",
        }.items()
    }
    forecasts_by_mt = {"pf": forecasts}
    monkeypatch.setattr(eclipse_map, "dem90_elevation", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(eclipse_map, "solar_position_batch",
                        lambda times, lats, lons: np.column_stack([
                            np.full(len(times), 0.99),
                            np.full(len(times), 90.0),
                        ]))
    monkeypatch.setattr(eclipse_map, "open_dem_data", _fake_dem)

    mean, p90 = eclipse_map.ensemble_risk_map(
        forecasts_by_mt, ["1000hPa"],
        _synthetic_path(), bounds=(39.5, 40.5, -0.5, 0.5), dlat=1.0, dlon=1.0,
        dem_data_dir="/dev/null",
    )

    assert np.isnan(mean[0, 0])
    assert np.isnan(p90[0, 0])


def test_ensemble_risk_map_rejects_missing_observer_dem(monkeypatch):
    from datetime import datetime
    import ecmwf_charts.eclipse_map as eclipse_map
    from ecmwf_charts.reader import GRID_REGISTRY, LatLonGrid
    from ecmwf_charts.store import ForecastFile, MemberType, Run

    GRID_REGISTRY["eclipse_test"] = LatLonGrid(
        ni=3, nj=1, lat0=0.0, lon0=0.0, dlat=-1.0, dlon=1.0,
    )
    fixture_dir = Path(__file__).parent / "fixtures" / "eclipse"
    run = Run("ukmo-global", datetime(2026, 8, 12))
    forecasts = {
        param: ForecastFile(
            run, "2026-08-12T18:00:00", MemberType.PF, param,
            fixture_dir / filename,
        )
        for param, filename in {
            "z@1000hPa": "z.om", "cc@1000hPa": "cc.om",
        }.items()
    }
    forecasts_by_mt = {"pf": forecasts}
    monkeypatch.setattr(eclipse_map, "dem90_elevation", lambda *args, **kwargs: np.nan)
    monkeypatch.setattr(eclipse_map, "open_dem_data", _fake_dem)

    with pytest.raises(ValueError, match="DEM"):
        eclipse_map.ensemble_risk_map(
            forecasts_by_mt, ["1000hPa"],
            _synthetic_path(), bounds=(39.5, 40.5, -0.5, 0.5), dlat=1.0, dlon=1.0,
            dem_data_dir="/dev/null",
        )



def test_open_pf_data_returns_ordered_data_children_and_closes_readers():
    from ecmwf_charts.eclipse_map import open_pf_data
    from ecmwf_charts.store import ForecastFile, MemberType, Run

    fixture_dir = Path(__file__).parent / "fixtures" / "eclipse"
    run = Run("ukmo-global", None)
    forecasts = {
        "z@1000hPa": ForecastFile(
            run, "2026-08-12T18:00:00", MemberType.PF,
            "z@1000hPa", fixture_dir / "z.om",
        ),
        "cc@1000hPa": ForecastFile(
            run, "2026-08-12T18:00:00", MemberType.PF,
            "cc@1000hPa", fixture_dir / "cc.om",
        ),
        "z@500hPa": ForecastFile(
            run, "2026-08-12T18:00:00", MemberType.PF,
            "z@500hPa", fixture_dir / "z_500.om",
        ),
        "cc@500hPa": ForecastFile(
            run, "2026-08-12T18:00:00", MemberType.PF,
            "cc@500hPa", fixture_dir / "cc_500.om",
        ),
    }

    with open_pf_data(forecasts, ["1000hPa", "500hPa"]) as (z_data, cc_data):
        assert [data.shape for data in z_data] == [(1, 3, 2)] * 2
        assert [data.shape for data in cc_data] == [(1, 3, 2)] * 2


def test_ray_cloud_risk_multiplies_separate_pressure_arrays():
    from omfiles import OmFileReader
    from ecmwf_charts.eclipse_map import ray_cloud_risk
    from ecmwf_charts.reader import LatLonGrid

    fixture_dir = Path(__file__).parent / "fixtures" / "eclipse"
    z_readers = [
        OmFileReader(str(fixture_dir / name))
        for name in ("z.om", "z_500.om")
    ]
    cc_readers = [
        OmFileReader(str(fixture_dir / name))
        for name in ("cc.om", "cc_500.om")
    ]
    try:
        grid = LatLonGrid(
            ni=3, nj=1, lat0=0.0, lon0=0.0,
            dlat=-1.0, dlon=1.0,
        )
        risk = ray_cloud_risk(
            [reader.get_child_by_name("data") for reader in z_readers],
            [reader.get_child_by_name("data") for reader in cc_readers],
            grid, observer_lat=0.0, observer_lon=0.0,
            observer_altitude_m=0.0,
            solar_elevation=45.0, solar_azimuth=90.0,
        )
    finally:
        for reader in z_readers + cc_readers:
            reader.close()

    assert risk == pytest.approx([0.60, 0.40])


class TestLayerRayCloudRisk:
    """layer_ray_cloud_risk: max-per-layer aggregation from cloud layers."""

    def _make_grid(self):
        """Single-cell LatLonGrid at (0, 0)."""
        from ecmwf_charts.reader import LatLonGrid
        return LatLonGrid(ni=1, nj=1, lat0=0.0, lon0=0.0, dlat=-1.0, dlon=1.0)

    def _make_cc_data(self, lcc, mcc, hcc):
        """Three (1, 1, members) arrays for the cloud layers."""
        return [
            np.array([[[v]]], dtype=np.float32)
            for v in (lcc, mcc, hcc)
        ]

    def test_all_clear_gives_zero_risk(self):
        from ecmwf_charts.eclipse_map import layer_ray_cloud_risk
        grid = self._make_grid()
        cc_data = self._make_cc_data(0.0, 0.0, 0.0)
        risk = layer_ray_cloud_risk(
            cc_data, grid,
            observer_lat=0.0, observer_lon=0.0, observer_altitude_m=0.0,
            solar_elevation=45.0, solar_azimuth=90.0,
        )
        assert risk == pytest.approx([0.0])

    def test_one_layer_full_gives_hundred_percent(self):
        from ecmwf_charts.eclipse_map import layer_ray_cloud_risk
        grid = self._make_grid()
        cc_data = self._make_cc_data(100.0, 0.0, 0.0)
        risk = layer_ray_cloud_risk(
            cc_data, grid,
            observer_lat=0.0, observer_lon=0.0, observer_altitude_m=0.0,
            solar_elevation=45.0, solar_azimuth=90.0,
        )
        assert risk == pytest.approx([1.0])

    def test_all_layers_half_gives87_5_percent(self):
        from ecmwf_charts.eclipse_map import layer_ray_cloud_risk
        grid = self._make_grid()
        # Each layer at50% → risk = 1 - (0.5)³ = 0.875
        cc_data = self._make_cc_data(50.0, 50.0, 50.0)
        risk = layer_ray_cloud_risk(
            cc_data, grid,
            observer_lat=0.0, observer_lon=0.0, observer_altitude_m=0.0,
            solar_elevation=45.0, solar_azimuth=90.0,
        )
        assert risk == pytest.approx([0.875])

    def test_max_per_layer_is_used_not_mean(self):
        from ecmwf_charts.eclipse_map import layer_ray_cloud_risk
        grid = self._make_grid()
        # With a single cell, max = the value itself.
        # Two members: first has lcc=100/mcc=0/hcc=0, second has lcc=0/mcc=100/hcc=0.
        cc_data = [
            np.array([[[100.0, 0.0]]], dtype=np.float32),   # lcc
            np.array([[[0.0, 100.0]]], dtype=np.float32),   # mcc
            np.array([[[0.0, 0.0]]], dtype=np.float32),     # hcc
        ]
        risk = layer_ray_cloud_risk(
            cc_data, grid,
            observer_lat=0.0, observer_lon=0.0, observer_altitude_m=0.0,
            solar_elevation=45.0, solar_azimuth=90.0,
        )
        # Both members should have100% risk (one layer at100% each).
        assert risk == pytest.approx([1.0, 1.0])

    def test_rejects_wrong_number_of_layers(self):
        from ecmwf_charts.eclipse_map import layer_ray_cloud_risk
        grid = self._make_grid()
        with pytest.raises(ValueError, match="exactly 3 layers"):
            layer_ray_cloud_risk(
                [np.zeros((1, 1, 1))],  # only1 layer
                grid,
                observer_lat=0.0, observer_lon=0.0, observer_altitude_m=0.0,
                solar_elevation=45.0, solar_azimuth=90.0,
            )

    def test_rejects_non_positive_elevation(self):
        from ecmwf_charts.eclipse_map import layer_ray_cloud_risk
        grid = self._make_grid()
        cc_data = self._make_cc_data(0.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="solar elevation"):
            layer_ray_cloud_risk(
                cc_data, grid,
                observer_lat=0.0, observer_lon=0.0, observer_altitude_m=0.0,
                solar_elevation=0.0, solar_azimuth=90.0,
            )


@pytest.fixture
def dem_dir():
    return Path(__file__).parent / "fixtures" / "dem90"


def test_dem90_uses_swift_latitude_band_and_pixel_index(dem_dir):
    from omfiles import OmFileReader
    dem_data = {0: OmFileReader(str(dem_dir / "lat_0.om"))}
    try:
        assert dem90_elevation(0.5, -179.5, dem_data) == pytest.approx(123.5)
    finally:
        for r in dem_data.values():
            r.close()


def test_dem90_negative_latitude_uses_previous_integer_band(dem_dir):
    from omfiles import OmFileReader
    dem_data = {-1: OmFileReader(str(dem_dir / "lat_-1.om"))}
    try:
        assert dem90_elevation(-0.5, -179.5, dem_data) == pytest.approx(456.0)
    finally:
        for r in dem_data.values():
            r.close()


def test_dem90_rejects_outside_global_bounds(dem_dir):
    assert np.isnan(dem90_elevation(-90.0, 0.0, {}))
    assert np.isnan(dem90_elevation(90.0, 0.0, {}))
    assert np.isnan(dem90_elevation(0.0, 180.0, {}))


def test_dem90_requires_existing_band(dem_dir, tmp_path):
    with pytest.raises(FileNotFoundError):
        with open_dem_data((44.0, 46.0, -1.0, 1.0), tmp_path):
            pass


def test_render_risk_map_writes_full_bleed_png(tmp_path):
    import geopandas as gpd
    from PIL import Image
    from shapely.geometry import LineString, Point, Polygon

    from ecmwf_charts.eclipse_render import render_risk_map

    coastline = tmp_path / "coastline.geojson"
    boundaries = tmp_path / "boundaries.geojson"
    places = tmp_path / "places.geojson"
    for path, geometry in (
        (coastline, LineString([(-1.0, -1.0), (2.0, 2.0)])),
        (boundaries, Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])),
        (places, Point(0.5, 0.5)),
    ):
        gpd.GeoDataFrame(geometry=[geometry], crs="EPSG:4326").to_file(path)

    # 2×2 grid: bounds=(-1, 1, -1, 1), dlat=1.0, dlon=1.0
    risk = np.array([[0.25, 0.5], [0.75, np.nan]], dtype=np.float32)
    output = tmp_path / "risk.png"

    render_risk_map(
        risk, _synthetic_path(), output,
        bounds=(-1.0, 1.0, -1.0, 1.0), dlat=1.0, dlon=1.0,
        coastline_path=coastline, boundaries_path=boundaries,
        places_path=places, pixels_per_degree_lat=100,
    )

    with Image.open(output) as image:
        assert image.size == (200, 200)
        assert image.mode == "RGBA"
        assert np.asarray(image).shape == (200, 200, 4)
        assert np.any(np.asarray(image)[:, :, 3] > 0)


def test_render_risk_map_uses_fixed_zero_to_one_colours(tmp_path):
    import geopandas as gpd
    from PIL import Image
    from shapely.geometry import Point

    from ecmwf_charts.eclipse_render import render_risk_map

    places = tmp_path / "places.geojson"
    gpd.GeoDataFrame(geometry=[Point(0.5, 0.5)], crs="EPSG:4326").to_file(places)
    output = tmp_path / "risk.png"

    render_risk_map(
        np.array([[1.0]], dtype=np.float32), _synthetic_path(), output,
        bounds=(-1.0, 0.0, -1.0, 0.0), dlat=1.0, dlon=1.0,
        places_path=places, pixels_per_degree_lat=100,
    )

    with Image.open(output) as image:
        high = np.asarray(image)[:, :, :3]
    assert high.max() > 200
