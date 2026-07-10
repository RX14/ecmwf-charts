"""Surface-albedo climatology lookup.

``surface_albedo(lat, lon, month)`` reads the vendored ERA5 monthly albedo
climatology (``assets/albedo_climatology.om``) by nearest grid cell. It feeds
net shortwave (ssr = ssrd*(1 - albedo)) for models that publish neither ssr nor
an albedo. These pin the lookup -- geography, month indexing, longitude wrap --
against the real asset, not the climatology's physics."""
import pytest

from ecmwf_charts.albedo import surface_albedo


class TestSurfaceAlbedo:
    def test_bright_desert_vs_dark_forest(self):
        # Sahara is a bright, persistent high-albedo surface; Amazon rainforest
        # is dark. The lookup must separate them by tens of percent.
        sahara = surface_albedo(23.0, 13.0, 7)
        amazon = surface_albedo(-3.0, -60.0, 7)
        assert 0.30 < sahara < 0.50
        assert 0.08 < amazon < 0.18
        assert sahara > amazon + 0.15

    def test_seasonal_snow_raises_winter_albedo(self):
        # A boreal/continental point (central Siberia): snow-covered in January,
        # snow-free in July -- winter albedo must exceed summer.
        assert surface_albedo(63.0, 100.0, 1) > surface_albedo(63.0, 100.0, 7) + 0.2

    def test_longitude_wraps(self):
        # Request longitudes are -180..180; the asset grid is 0..360. A negative
        # longitude must resolve to the same cell as its +360 equivalent.
        assert surface_albedo(48.0, -60.0, 5) == surface_albedo(48.0, 300.0, 5)

    def test_all_months_in_unit_range(self):
        for m in range(1, 13):
            a = surface_albedo(40.0, -100.0, m)
            assert 0.0 <= a <= 1.0

    def test_returns_plain_float(self):
        assert isinstance(surface_albedo(0.0, 0.0, 6), float)
