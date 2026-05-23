import asyncio
import math
from unittest.mock import patch

import numpy as np
import pytest
from datetime import datetime, timedelta
from pathlib import Path

from omfiles import OmFileReader
from ecmwf_charts.store import Store, Run, MemberType
from ecmwf_charts.reader import Reader, Trace, ParamData, StepResult, StreamResult

FIXTURE_DIR = Path(__file__).parent / "fixtures"
OM_FIXTURE_DIR = FIXTURE_DIR / "om"
INIT_TIME = datetime(2026, 4, 10, 12)
RUN_ID = "aifs_2026-04-10-12z"
STEPS = [0, 6, 12]
VALID_TIMES = [(INIT_TIME + timedelta(hours=s)).isoformat() for s in STEPS]
N_PF_MEMBERS = 3
LAT, LON = 52.5, 13.5

ICON_D2_FIXTURE_DIR = FIXTURE_DIR / "icon-d2"
ICON_D2_UUID = "c6b12daa91ad64045b26c1b6452a2a20"
ICON_UUID = "a27b8de618c411e4820ab5b098c6a5c0"
ICON_EPS_UUID = "ae487d14fe2e11e4af85e50a2a56a360"
ICON_EU_EPS_UUID = "ae487d28fe2e11e4af85e50a2a56a360"


class TestUnstructuredGrid:
    """KDTree over shipped clat/clon grid files. No I/O beyond opening the
    two GRIBs at module-level path."""

    def test_from_files_exposes_expected_uuid(self):
        """The shipped grid files must match the UUID the Reader expects.
        If this fails, either the grid files were swapped or the constant
        in reader.py wasn't updated alongside."""
        from ecmwf_charts.reader import UnstructuredGrid, _GRIDS_DIR
        grid = UnstructuredGrid.from_files(
            _GRIDS_DIR / "icon-d2" / "clat.grib2",
            _GRIDS_DIR / "icon-d2" / "clon.grib2",
        )
        assert grid.uuid == ICON_D2_UUID

    def test_nearest_returns_sensible_cell_for_berlin(self):
        from ecmwf_charts.reader import UnstructuredGrid, _GRIDS_DIR
        grid = UnstructuredGrid.from_files(
            _GRIDS_DIR / "icon-d2" / "clat.grib2",
            _GRIDS_DIR / "icon-d2" / "clon.grib2",
        )
        slices, lat, lon = grid.nearest(52.52, 13.40)  # Berlin
        idx = slices[0].start
        assert 0 <= idx < 542_040
        assert abs(lat - 52.52) < 0.05
        assert abs(lon - 13.40) < 0.05

    def test_nearest_raises_for_off_mesh_point(self):
        """The icosahedral mesh has curved edges; rectangular bounding boxes
        overstate the domain. A point in the SW corner of ICON-D2's bbox
        (~Bordeaux) sits well inside the rectangle but >100 cell-widths from
        any actual mesh cell. The implementation must reject such points
        rather than silently projecting them onto a meaningless edge cell."""
        from ecmwf_charts.reader import UnstructuredGrid, _GRIDS_DIR, OutOfDomainError
        grid = UnstructuredGrid.from_files(
            _GRIDS_DIR / "icon-d2" / "clat.grib2",
            _GRIDS_DIR / "icon-d2" / "clon.grib2",
        )
        with pytest.raises(OutOfDomainError):
            grid.nearest(43.54, -3.66)  # SW bbox corner, off-mesh

    def test_icon_global_grid_loads_with_expected_uuid_and_resolves_near_paris(self):
        """ICON global (R03B07, ~2.95M cells, ~13 km spacing)."""
        from ecmwf_charts.reader import UnstructuredGrid, _GRIDS_DIR
        grid = UnstructuredGrid.from_files(
            _GRIDS_DIR / "icon" / "clat.grib2",
            _GRIDS_DIR / "icon" / "clon.grib2",
        )
        assert grid.uuid == ICON_UUID
        slices, lat, lon = grid.nearest(48.86, 2.35)  # Paris
        assert 0 <= slices[0].start < 2_949_120
        assert abs(lat - 48.86) < 0.1
        assert abs(lon - 2.35) < 0.1

    def test_icon_eps_global_grid_loads_with_expected_uuid_and_resolves_near_paris(self):
        """ICON-EPS global (R03B06, ~737k cells, coarser ~26 km spacing)."""
        from ecmwf_charts.reader import UnstructuredGrid, _GRIDS_DIR
        grid = UnstructuredGrid.from_files(
            _GRIDS_DIR / "icon-eps" / "clat.grib2",
            _GRIDS_DIR / "icon-eps" / "clon.grib2",
        )
        assert grid.uuid == ICON_EPS_UUID
        slices, lat, lon = grid.nearest(48.86, 2.35)  # Paris
        assert 0 <= slices[0].start < 737_280
        assert abs(lat - 48.86) < 0.2  # ~26 km cells → coarser tolerance
        assert abs(lon - 2.35) < 0.2

    def test_icon_eu_eps_grid_loads_with_expected_uuid_and_resolves_near_berlin(self):
        """ICON-EU-EPS regional European ensemble mesh (~165k cells, ~10 km
        spacing). Same shape as ICON-EPS but limited-area refined over EU."""
        from ecmwf_charts.reader import UnstructuredGrid, _GRIDS_DIR
        grid = UnstructuredGrid.from_files(
            _GRIDS_DIR / "icon-eu-eps" / "clat.grib2",
            _GRIDS_DIR / "icon-eu-eps" / "clon.grib2",
        )
        assert grid.uuid == ICON_EU_EPS_UUID
        slices, lat, lon = grid.nearest(52.52, 13.40)  # Berlin
        assert 0 <= slices[0].start < 164_984
        assert abs(lat - 52.52) < 0.1
        assert abs(lon - 13.40) < 0.1

    def test_icon_eu_eps_raises_for_off_mesh_point(self):
        """ICON-EU-EPS covers Europe roughly 29–71°N, -25–64°E. New York
        falls inside the bbox of those lat/lon ranges only if the bbox is
        loosely interpreted (it doesn't here), but more clearly: Boston
        is well outside the domain in both lat and lon."""
        from ecmwf_charts.reader import UnstructuredGrid, _GRIDS_DIR, OutOfDomainError
        grid = UnstructuredGrid.from_files(
            _GRIDS_DIR / "icon-eu-eps" / "clat.grib2",
            _GRIDS_DIR / "icon-eu-eps" / "clon.grib2",
        )
        with pytest.raises(OutOfDomainError):
            grid.nearest(42.36, -71.06)  # Boston

    def test_clat_clon_uuid_mismatch_raises(self, tmp_path):
        """If clat and clon disagree on uuidOfHGrid, loading is a hard
        error — the two arrays wouldn't be positionally aligned."""
        from ecmwf_charts.reader import UnstructuredGrid, _GRIDS_DIR
        import shutil
        # Good clat, and a fake "clon" that's actually another clat copy —
        # its uuidOfHGrid matches itself, which matches the real clat, so
        # we need to pick two files with *different* uuids. Simplest: fake
        # one by copying an ECMWF fixture that lacks the key entirely.
        bad_clon = tmp_path / "bad_clon.grib2"
        shutil.copy(FIXTURE_DIR / "cf_000.grib2", bad_clon)
        with pytest.raises(Exception):
            UnstructuredGrid.from_files(
                _GRIDS_DIR / "icon-d2" / "clat.grib2",
                bad_clon,
            )


class TestReaderUnstructuredDispatch:
    """Reader dispatches on model name for grid lookup. For unstructured
    grids (ICON-D2) it uses shipped clat/clon + KDTree."""

    def _store_with_icon_d2_om(self, tmp_path):
        """Build a store with an ICON-D2 OM file converted from the GRIB fixture."""
        from ecmwf_charts.ingester import _convert_to_om
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("icon-d2", datetime(2026, 4, 13, 0))
        grib = ICON_D2_FIXTURE_DIR / "fc_2t_000.grib2"
        om_dir = tmp_path / "om"
        om_dir.mkdir()
        param_step_files = _convert_to_om(
            grib, om_dir, "fc", expected_params={"2t"},
            stored_member_types=["fc"],
        )["fc"]
        # The fixture has only step 0 — flatten (param, step, path) to (param, path).
        param_files = [(p, path) for p, _, path in param_step_files]
        store.register_forecasts(run, "2026-04-13T00:00:00", MemberType.FC, "https://test/fc_000", param_files)
        return store, run

    @pytest.mark.asyncio
    async def test_reads_unstructured_grid_forecast(self, tmp_path):
        store, run = self._store_with_icon_d2_om(tmp_path)
        reader = Reader(store)
        result = await reader.read("2t", 52.52, 13.40, runs=[run])
        store.close()

        assert len(result.traces) == 1
        trace = result.traces[0]
        assert trace.valid_times == ["2026-04-13T00:00:00"]
        assert -40 < trace.values[0] < 50

    @pytest.mark.asyncio
    async def test_halo_cell_returns_no_traces(self, tmp_path):
        """Halo cells outside the domain have NaN values. With only
        one step, the all-NaN trace is filtered out — no data."""
        store, run = self._store_with_icon_d2_om(tmp_path)
        reader = Reader(store)
        result = await reader.read("2t", 62.0, 5.0, runs=[run])
        store.close()

        assert len(result.traces) == 0


# -- RegularGrid --

class TestRegularGrid:
    """Verify the hardcoded grid index math matches eccodes find_nearest."""

    def test_first_grid_point(self):
        from ecmwf_charts.reader import GRID_REGISTRY; GRID_0_25 = GRID_REGISTRY["ecmwf_0.25_180"]
        slices, lat, lon = GRID_0_25.nearest(90.0, 180.0)
        assert slices == (slice(0, 1), slice(0, 1))
        assert lat == 90.0
        assert lon == 180.0

    def test_known_location_berlin(self):
        from ecmwf_charts.reader import GRID_REGISTRY; GRID_0_25 = GRID_REGISTRY["ecmwf_0.25_180"]
        slices, lat, lon = GRID_0_25.nearest(52.52, 13.40)
        assert abs(lat - 52.5) < 0.25
        assert abs(lon - 13.5) < 0.25
        # Verify row/col are consistent
        row, col = slices[0].start, slices[1].start
        assert row == round((90.0 - lat) / 0.25)
        assert col == round((lon - 180.0) / 0.25) % 1440

    def test_matches_eccodes_find_nearest(self):
        """The hardcoded math must agree with eccodes on real GRIB data."""
        import eccodes
        from ecmwf_charts.reader import GRID_REGISTRY; GRID_0_25 = GRID_REGISTRY["ecmwf_0.25_180"]
        grib_path = FIXTURE_DIR / "cf_000.grib2"
        with open(grib_path, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            try:
                for lat, lon in [(52.5, 13.5), (0.0, 0.0), (-33.9, 151.2), (90.0, 180.0)]:
                    slices, our_lat, _ = GRID_0_25.nearest(lat, lon)
                    our_idx = slices[0].start * 1440 + slices[1].start
                    ec = eccodes.codes_grib_find_nearest(msgid, lat, lon)[0]
                    assert our_idx == ec["index"], f"Index mismatch at ({lat}, {lon})"
                    assert abs(our_lat - ec["lat"]) < 0.01, f"Lat mismatch at ({lat}, {lon})"
            finally:
                eccodes.codes_release(msgid)

    def test_resolves_at_pole_boundaries(self):
        """The ECMWF grid covers ±90° inclusively — both poles resolve."""
        from ecmwf_charts.reader import GRID_REGISTRY; GRID_0_25 = GRID_REGISTRY["ecmwf_0.25_180"]
        _, lat, _ = GRID_0_25.nearest(-90.0, 0.0)
        assert lat == -90.0
        _, lat, _ = GRID_0_25.nearest(90.0, 0.0)
        assert lat == 90.0

    def test_wraps_longitude(self):
        from ecmwf_charts.reader import GRID_REGISTRY; GRID_0_25 = GRID_REGISTRY["ecmwf_0.25_180"]
        s1, _, _ = GRID_0_25.nearest(0.0, 180.0)
        s2, _, _ = GRID_0_25.nearest(0.0, -180.0)
        assert s1 == s2  # 180° and -180° are the same column

    def test_different_lon0_gives_different_column(self):
        """lon0=180 and lon0=0 grids map the same point to different columns."""
        from ecmwf_charts.reader import GRID_REGISTRY
        grid_180 = GRID_REGISTRY["ecmwf_0.25_180"]
        grid_0 = GRID_REGISTRY["ecmwf_0.25_0"]
        s180, _, _ = grid_180.nearest(52.5, 13.5)
        s0, _, _ = grid_0.nearest(52.5, 13.5)
        # Same row (latitude), different column (longitude origin differs)
        assert s180[0] == s0[0]  # same lat → same row
        assert s180[1] != s0[1]  # different lon0 → different col

    def test_regional_grid_resolves_in_domain_point(self):
        """AROME EURW1S100 is regional, lon0 in 0-360 convention. Paris is well
        inside the domain; the nearest cell must reflect the actual location."""
        from ecmwf_charts.reader import GRID_REGISTRY
        arome = GRID_REGISTRY["meteofrance_eurw1s100"]
        _, lat, lon = arome.nearest(48.86, 2.35)
        assert abs(lat - 48.86) < 0.01
        assert abs(lon - 2.35) < 0.01

    def test_regional_grid_raises_for_out_of_lon_domain(self):
        """Boston is on the wrong side of the Atlantic — outside AROME's domain."""
        import pytest
        from ecmwf_charts.reader import GRID_REGISTRY, OutOfDomainError
        arome = GRID_REGISTRY["meteofrance_eurw1s100"]
        with pytest.raises(OutOfDomainError):
            arome.nearest(42.36, -71.06)

    def test_icon_eu_resolves_in_domain_point(self):
        """ICON-EU is a regional grid that scans south-first — encoded as
        negative dlat with lat0 at the southern edge. Berlin should map
        cleanly to a row in the middle of the grid."""
        from ecmwf_charts.reader import GRID_REGISTRY
        eu = GRID_REGISTRY["dwd_icon_eu"]
        slices, lat, lon = eu.nearest(52.52, 13.40)
        assert abs(lat - 52.52) < 0.0625
        assert abs(lon - 13.40) < 0.0625
        # Row should be in the upper half (Berlin is well north of the 29.5°
        # south edge in a 657-row grid).
        assert slices[0].start > 300

    def test_icon_eu_resolves_at_southern_boundary(self):
        """lat=29.5 is the south edge → row 0."""
        from ecmwf_charts.reader import GRID_REGISTRY
        eu = GRID_REGISTRY["dwd_icon_eu"]
        slices, lat, _ = eu.nearest(29.5, 0.0)
        assert slices[0].start == 0
        assert lat == 29.5

    def test_arpege_eurat01_resolves_in_domain_point(self):
        """ARPEGE 0.1° EURAT01: 72N-20N × 32W-42E, north-first scan (positive
        dlat). Paris is well inside the domain; the nearest cell must
        reflect the actual location."""
        from ecmwf_charts.reader import GRID_REGISTRY
        grid = GRID_REGISTRY["arpege_eurat01"]
        _, lat, lon = grid.nearest(48.86, 2.35)
        assert abs(lat - 48.86) < 0.1
        assert abs(lon - 2.35) < 0.1

    def test_arpege_eurat01_resolves_at_northern_boundary(self):
        """lat=72 is the north edge → row 0 (north-first scan)."""
        from ecmwf_charts.reader import GRID_REGISTRY
        grid = GRID_REGISTRY["arpege_eurat01"]
        slices, lat, _ = grid.nearest(72.0, 0.0)
        assert slices[0].start == 0
        assert lat == 72.0

    def test_arpege_eurat01_raises_for_out_of_lon_domain(self):
        """Boston (-71°E) is west of the 32W western boundary — outside the
        EURAT01 domain. The grid must refuse to resolve."""
        import pytest
        from ecmwf_charts.reader import GRID_REGISTRY, OutOfDomainError
        grid = GRID_REGISTRY["arpege_eurat01"]
        with pytest.raises(OutOfDomainError):
            grid.nearest(42.36, -71.06)

    def test_icon_eu_resolves_at_northern_boundary(self):
        """lat=70.5 is the north edge → row nj-1."""
        from ecmwf_charts.reader import GRID_REGISTRY
        eu = GRID_REGISTRY["dwd_icon_eu"]
        slices, lat, _ = eu.nearest(70.5, 0.0)
        assert slices[0].start == 656  # nj-1
        assert lat == 70.5

    def test_icon_eu_raises_for_far_south_point(self):
        """ICON-EU doesn't cover anywhere south of 29.5°."""
        import pytest
        from ecmwf_charts.reader import GRID_REGISTRY, OutOfDomainError
        eu = GRID_REGISTRY["dwd_icon_eu"]
        with pytest.raises(OutOfDomainError):
            eu.nearest(0.0, 0.0)   # equator

    def test_icon_eu_raises_for_far_west_point(self):
        """ICON-EU starts at lon0=336.5 (=-23.5°) and spans 86.25° east, so
        anywhere west of about -23.5° is outside the domain."""
        import pytest
        from ecmwf_charts.reader import GRID_REGISTRY, OutOfDomainError
        eu = GRID_REGISTRY["dwd_icon_eu"]
        with pytest.raises(OutOfDomainError):
            eu.nearest(50.0, -71.06)   # Boston

    def test_regional_grid_raises_for_out_of_lat_domain(self):
        """AROME covers ~37–55°N. Latitudes outside that range raise."""
        import pytest
        from ecmwf_charts.reader import GRID_REGISTRY, OutOfDomainError
        arome = GRID_REGISTRY["meteofrance_eurw1s100"]
        with pytest.raises(OutOfDomainError):
            arome.nearest(70.0, 2.0)   # too far north
        with pytest.raises(OutOfDomainError):
            arome.nearest(20.0, 2.0)   # too far south


# -- OM metadata --

class TestOmGridAndData:
    def test_reads_grid_from_new_format(self):
        from ecmwf_charts.reader import _om_grid_and_data
        reader = OmFileReader(str(OM_FIXTURE_DIR / "cf_2t_000.om"))
        grid_id, data_var = _om_grid_and_data(reader, param="2t")
        assert grid_id == "ecmwf_0.25_180"
        assert data_var.shape == (721, 1440, 1)
        reader.close()

    def test_old_format_raises(self, tmp_path):
        """OM files without grid+unit scalars are no longer accepted — the
        current ingester always writes the new group format, so a missing
        scalar means corruption rather than a legacy file to fall back on."""
        from ecmwf_charts.reader import _om_grid_and_data
        from omfiles import OmFileWriter
        arr = np.zeros((3, 3, 1), dtype=np.float32)
        om_path = tmp_path / "old.om"
        writer = OmFileWriter(str(om_path))
        child = writer.write_array(arr, chunks=[3, 3, 1], scale_factor=1.0,
                                   add_offset=0.0, name="data")
        writer.close(child)

        reader = OmFileReader(str(om_path))
        with pytest.raises(ValueError):
            _om_grid_and_data(reader, param="2t")
        reader.close()

    def test_unknown_param_raises_in_strict_validation(self):
        """A new-format OM file read with an unrecognized param must raise.
        Without strict validation, future-added params would slip through
        unchecked — silent drift between ingester and reader."""
        from ecmwf_charts.reader import _om_grid_and_data
        reader = OmFileReader(str(OM_FIXTURE_DIR / "cf_2t_000.om"))
        with pytest.raises(ValueError, match="unknown param"):
            _om_grid_and_data(reader, param="newparam")
        reader.close()

    def test_unit_mismatch_raises_for_arome_native_param(self, tmp_path):
        """If a future ingester change drifts on encoding (e.g. forgot the
        Pa→hPa conversion), reading sp data with the wrong unit must raise
        rather than silently delivering wrong-magnitude values to the client."""
        from ecmwf_charts.reader import _om_grid_and_data
        from omfiles import OmFileWriter
        arr = np.zeros((3, 3, 1), dtype=np.float32)
        om_path = tmp_path / "wrong_unit.om"
        writer = OmFileWriter(str(om_path))
        data_var = writer.write_array(arr, chunks=[3, 3, 1], scale_factor=1.0,
                                      add_offset=0.0, name="data")
        grid_var = writer.write_scalar("meteofrance_eurw1s100", name="grid")
        # Wrong unit — should be "hPa"
        unit_var = writer.write_scalar("Pa", name="unit")
        root = writer.write_group("root", children=[data_var, grid_var, unit_var])
        writer.close(root)

        reader = OmFileReader(str(om_path))
        with pytest.raises(ValueError, match="[Uu]nit"):
            _om_grid_and_data(reader, param="sp")
        reader.close()


# -- Helpers --

def _mock_expected(run, since, until):
    """Return expected (valid_times, member_types) matching the test fixtures."""
    return VALID_TIMES, ["cf", "pf"]


async def _collect(async_iter):
    """Drain an async iterator into a list."""
    return [item async for item in async_iter]


# -- OM reader path --

OM_FIXTURE_DIR = FIXTURE_DIR / "om"


class TestOmReaderPath:
    """Reader.read() via the OM path — values are pre-converted display units."""

    @pytest.fixture
    def om_store(self, tmp_path):
        """Store with OM-only data registered from on-disk fixtures."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("aifs", INIT_TIME)

        for step, vt in zip(STEPS, VALID_TIMES):
            for mt in [MemberType.CF, MemberType.PF]:
                for param in ["2d", "2t"]:
                    om_path = OM_FIXTURE_DIR / f"{mt.value}_{param}_{step:03d}.om"
                    store.register_forecasts(
                        run, vt, mt, f"https://test/{mt.value}_{step:03d}",
                        [(param, om_path)],
                    )

        yield store, run
        store.close()

    @pytest.mark.asyncio
    async def test_returns_traces(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = await reader.read("2t", LAT, LON, runs=[run])
        assert isinstance(result, ParamData)
        assert result.param == "2t"

    @pytest.mark.asyncio
    async def test_trace_count(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = await reader.read("2d", LAT, LON, runs=[run])
        cf = [t for t in result.traces if t.member_type == "cf"]
        pf = [t for t in result.traces if t.member_type == "pf"]
        assert len(cf) == 1
        assert len(pf) == N_PF_MEMBERS

    @pytest.mark.asyncio
    async def test_steps_on_each_trace(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = await reader.read("2d", LAT, LON, runs=[run])
        for trace in result.traces:
            assert trace.valid_times == VALID_TIMES

    @pytest.mark.asyncio
    async def test_no_conversion_applied(self, om_store):
        """OM values are already in display units — Reader must not re-convert."""
        from ecmwf_charts.reader import GRID_REGISTRY; GRID_0_25 = GRID_REGISTRY["ecmwf_0.25_180"]

        store, run = om_store
        reader = Reader(store)
        result = await reader.read("2t", LAT, LON, runs=[run])
        cf = next(t for t in result.traces if t.member_type == "cf")

        # Read the same cell directly from the OM file — no Reader involvement
        slices, _, _ = GRID_0_25.nearest(LAT, LON)
        om_path = OM_FIXTURE_DIR / "cf_2t_000.om"
        raw = OmFileReader(str(om_path))
        data = raw.get_child_by_name("data")
        raw_val = float(np.array(data[(*slices, slice(None))]).flatten()[0])
        raw.close()

        # Reader should return the raw value — no CONVERSIONS applied
        assert abs(cf.values[0] - raw_val) < 0.06  # within sf=20 precision

    @pytest.mark.asyncio
    async def test_unit_string(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = await reader.read("2t", LAT, LON, runs=[run])
        assert result.unit == "°C"

    @pytest.mark.asyncio
    async def test_pf_members_are_distinct(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = await reader.read("2d", LAT, LON, runs=[run])
        pf = [t for t in result.traces if t.member_type == "pf"]
        members = {t.member for t in pf}
        assert len(members) == N_PF_MEMBERS

    @pytest.mark.asyncio
    async def test_different_params_give_different_values(self, om_store):
        store, run = om_store
        reader = Reader(store)
        d2 = await reader.read("2d", LAT, LON, runs=[run])
        t2 = await reader.read("2t", LAT, LON, runs=[run])
        cf_2d = next(t for t in d2.traces if t.member_type == "cf")
        cf_2t = next(t for t in t2.traces if t.member_type == "cf")
        # 2t base is 10K higher than 2d → ~10°C difference
        assert cf_2t.values[0] > cf_2d.values[0] + 5

    @pytest.mark.asyncio
    async def test_trace_metadata(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = await reader.read("2d", LAT, LON, runs=[run])
        cf = result.traces[0]
        assert cf.run_id == RUN_ID
        assert cf.model == "aifs"
        assert cf.init_time == INIT_TIME

    @pytest.mark.asyncio
    async def test_values_length_matches_steps(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = await reader.read("2d", LAT, LON, runs=[run])
        for trace in result.traces:
            assert len(trace.values) == len(trace.valid_times)

    @pytest.mark.asyncio
    async def test_snaps_to_nearest_grid_point(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = await reader.read("2d", 52.6, 13.4, runs=[run])
        assert abs(result.lat - 52.5) < 0.25
        assert abs(result.lon - 13.5) < 0.25

    @pytest.mark.asyncio
    async def test_reads_sparse_member_layout(self, tmp_path):
        """PF files have a phantom NaN at member index 0 (the control member
        was stripped at ingest from the ef→pf remap). Reader must skip the
        NaN slot and still return the real members."""
        from omfiles import OmFileWriter
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("aifs", datetime(2026, 4, 10, 12))

        NJ, NI = 721, 1440
        arr = np.full((NJ, NI, 4), np.nan, dtype=np.float32)
        for m in [1, 2, 3]:
            arr[:, :, m] = float(m) * 1.0
        om_path = tmp_path / "2t_000_pf.om"
        writer = OmFileWriter(str(om_path))
        data_var = writer.write_array(arr, chunks=[8, 8, 4],
                                      scale_factor=20.0, add_offset=0.0,
                                      compression="pfor_delta_2d", name="data")
        grid_var = writer.write_scalar("ecmwf_0.25_180", name="grid")
        unit_var = writer.write_scalar("°C", name="unit")
        root = writer.write_group("root", children=[data_var, grid_var, unit_var])
        writer.close(root)
        store.register_forecasts(run, VALID_TIMES[0], MemberType.PF, "https://test/pf_000",
                                 [("2t", om_path)])

        reader = Reader(store)
        result = await reader.read("2t", LAT, LON, runs=[run])
        pf = [t for t in result.traces if t.member_type == "pf"]
        assert len(pf) == 3  # NaN member filtered out
        values = {t.values[0] for t in pf}
        assert values == {1.0, 2.0, 3.0}
        store.close()


class TestOmFcMemberType:
    """FC (deterministic forecast) via OM path."""

    @pytest.mark.asyncio
    async def test_fc_traces_returned(self, tmp_path):
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("aifs", INIT_TIME)
        for step, vt in zip(STEPS, VALID_TIMES):
            for param in ["2d", "2t"]:
                om_path = OM_FIXTURE_DIR / f"cf_{param}_{step:03d}.om"
                store.register_forecasts(
                    run, vt, MemberType.FC, f"https://test/fc_{step:03d}",
                    [(param, om_path)],
                )
        reader = Reader(store)
        result = await reader.read("2d", LAT, LON, runs=[run])
        assert len(result.traces) == 1
        assert result.traces[0].member_type == "fc"
        assert result.traces[0].valid_times == VALID_TIMES
        store.close()


class TestOmMultipleRuns:
    @pytest.mark.asyncio
    async def test_multiple_runs_produce_separate_traces(self, tmp_path):
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run1 = store.create_run("aifs", INIT_TIME)
        run2 = store.create_run("ifs", INIT_TIME)
        for run, mt in [(run1, MemberType.CF), (run2, MemberType.FC)]:
            for step, vt in zip(STEPS, VALID_TIMES):
                for param in ["2d", "2t"]:
                    om_path = OM_FIXTURE_DIR / f"cf_{param}_{step:03d}.om"
                    store.register_forecasts(
                        run, vt, mt, f"https://test/{run.model}/{step}",
                        [(param, om_path)],
                    )
        reader = Reader(store)
        result = await reader.read("2d", LAT, LON)
        models = set(t.model for t in result.traces)
        assert models == {"aifs", "ifs"}
        store.close()

    @pytest.mark.asyncio
    async def test_reads_incomplete_runs(self, tmp_path):
        """A run with only step 0 registered still returns that data."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("aifs", INIT_TIME)
        for param in ["2d", "2t"]:
            om_path = OM_FIXTURE_DIR / f"cf_{param}_000.om"
            store.register_forecasts(
                run, VALID_TIMES[0], MemberType.CF, "https://test/cf_000",
                [(param, om_path)],
            )
        reader = Reader(store)
        result = await reader.read("2d", LAT, LON, runs=[run])
        assert len(result.traces) == 1
        assert result.traces[0].valid_times == [VALID_TIMES[0]]
        store.close()


async def _collect(async_iter):
    """Drain an async iterator into a list."""
    return [item async for item in async_iter]


@pytest.fixture
def stream_store(tmp_path):
    """Store with CF+PF OM fixtures for 2t and 2d, valid_times from STEPS [0, 6, 12]."""
    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    run = store.create_run("aifs", INIT_TIME)
    for step, vt in zip(STEPS, VALID_TIMES):
        for mt in [MemberType.CF, MemberType.PF]:
            for param in ["2d", "2t"]:
                om_path = OM_FIXTURE_DIR / f"{mt.value}_{param}_{step:03d}.om"
                store.register_forecasts(
                    run, vt, mt, f"https://test/{mt.value}_{step:03d}",
                    [(param, om_path)],
                )
    yield store, run
    store.close()


class TestStream:
    """Reader.stream() — async iterator yielding StepResult per OM file."""

    @pytest.mark.asyncio
    @patch("ecmwf_charts.reader.expected_for_run", side_effect=_mock_expected)
    async def test_metadata(self, _mock, stream_store):
        """StreamResult carries snapped lat/lon, param metadata, and
        expected model info."""
        store, run = stream_store
        reader = Reader(store)
        result = await reader.stream(["2t"], LAT, LON, [run])
        assert isinstance(result, StreamResult)
        assert abs(result.lat - LAT) < 0.25
        assert abs(result.lon - LON) < 0.25
        assert [p.code for p in result.params] == ["2t"]
        assert result.params[0].display_unit == "°C"
        assert RUN_ID in result.expected
        assert result.expected[RUN_ID].valid_times == VALID_TIMES
        assert result.expected[RUN_ID].member_types == ["cf", "pf"]

    @pytest.mark.asyncio
    @patch("ecmwf_charts.reader.expected_for_run", side_effect=_mock_expected)
    async def test_yields_all_existing_data(self, _mock, stream_store):
        """All registered forecasts are yielded as StepResult objects."""
        store, run = stream_store
        reader = Reader(store)
        result = await reader.stream(["2t"], LAT, LON, [run])
        points = await _collect(result.points)
        # 3 steps × 2 member_types × 1 param = 6 step events
        assert len(points) == 6
        assert all(isinstance(p, StepResult) for p in points)

    @pytest.mark.asyncio
    @patch("ecmwf_charts.reader.expected_for_run", side_effect=_mock_expected)
    async def test_step_result_fields(self, _mock, stream_store):
        """Each StepResult has the correct model, step, member_type, param."""
        store, run = stream_store
        reader = Reader(store)
        result = await reader.stream(["2t"], LAT, LON, [run])
        points = await _collect(result.points)
        # Every StepResult carries the run_id
        assert all(p.run_id == RUN_ID for p in points)
        keys = {(p.run_id, p.valid_time, p.member_type, p.param) for p in points}
        for vt in VALID_TIMES:
            for mt in ["cf", "pf"]:
                assert (RUN_ID, vt, mt, "2t") in keys

    @pytest.mark.asyncio
    @patch("ecmwf_charts.reader.expected_for_run", side_effect=_mock_expected)
    async def test_multiple_params(self, _mock, stream_store):
        """Requesting multiple params yields data for all of them."""
        store, run = stream_store
        reader = Reader(store)
        result = await reader.stream(["2t", "2d"], LAT, LON, [run])
        points = await _collect(result.points)
        # 3 steps × 2 member_types × 2 params = 12 step events
        assert len(points) == 12
        params = {p.param for p in points}
        assert params == {"2t", "2d"}

    @pytest.mark.asyncio
    @patch("ecmwf_charts.reader.expected_for_run", side_effect=_mock_expected)
    async def test_values_are_floats_or_none(self, _mock, stream_store):
        """Values are list of float|None, not numpy types."""
        store, run = stream_store
        reader = Reader(store)
        result = await reader.stream(["2t"], LAT, LON, [run])
        points = await _collect(result.points)
        for p in points:
            assert isinstance(p.values, list)
            for v in p.values:
                assert v is None or isinstance(v, float)

    @pytest.mark.asyncio
    @patch("ecmwf_charts.reader.expected_for_run", side_effect=_mock_expected)
    async def test_terminates_when_complete(self, _mock, stream_store):
        """Iterator stops naturally when all expected data has been yielded."""
        store, run = stream_store
        reader = Reader(store)
        result = await reader.stream(["2t"], LAT, LON, [run])
        points = await _collect(result.points)
        # Should terminate, not hang — the fact we get here is the assertion
        assert len(points) > 0

    @pytest.mark.asyncio
    async def test_stream_excludes_unservable_param_from_run(self, tmp_path):
        """A run advertises only the params it can serve (native or
        derivable). Requesting an unservable param excludes it from the
        run's expected.params and from expected_keys, so the stream
        terminates instead of polling forever for files that will never
        arrive."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        arome_run = store.create_run("arome-france", INIT_TIME)
        reader = Reader(store)
        # skt (surface temperature) is in PARAM_UNITS but no model
        # publishes it natively and no recipe derives it.
        result = await reader.stream(["skt"], 48.86, 2.35, [arome_run])
        assert "skt" not in result.expected[arome_run.id].params
        points = await _collect(result.points)
        assert points == []
        store.close()

    @pytest.mark.asyncio
    async def test_mixed_request_yields_for_runs_that_serve_each_param(self, tmp_path):
        """Two runs, request [2t, sp]: 2t is servable by both → both runs
        yield it. sp is native to AROME only (AIFS has no surface pressure
        param) → only AROME yields sp. AIFS excluded from sp's expected;
        AROME's expected.params contains both."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        aifs_run = store.create_run("aifs", INIT_TIME)
        arome_run = store.create_run("arome-france", INIT_TIME)
        store.register_forecasts(
            aifs_run, VALID_TIMES[0], MemberType.CF, "https://test/cf_000",
            [("2t", OM_FIXTURE_DIR / "cf_2t_000.om")],
        )
        reader = Reader(store)

        def mock_expected(run, since, until):
            return [VALID_TIMES[0]], ["cf"]

        with patch("ecmwf_charts.reader.expected_for_run", side_effect=mock_expected):
            result = await reader.stream(["2t", "sp"], 48.86, 2.35, [aifs_run, arome_run])
            assert set(result.expected[arome_run.id].params) == {"2t", "sp"}
            assert "sp" not in result.expected[aifs_run.id].params
            assert "2t" in result.expected[aifs_run.id].params
        store.close()

    @pytest.mark.asyncio
    async def test_init_event_carries_units_for_arome_stored_params(self, tmp_path):
        """The stream's init event sends each requested param's display unit
        to the client. AROME native params (sp, cape, etc.) must have
        meaningful unit strings, not empty fallbacks."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("arome-france", INIT_TIME)
        reader = Reader(store)
        result = await reader.stream(
            ["sp", "cape", "max_10efg"], 48.86, 2.35, [run],
        )
        result.stop()  # don't iterate the polling loop
        units = {p.code: p.display_unit for p in result.params}
        assert units == {"sp": "hPa", "cape": "J/kg", "max_10efg": "m/s"}
        store.close()

    @pytest.mark.asyncio
    async def test_out_of_domain_run_excluded_in_domain_runs_unaffected(self, tmp_path):
        """When a query point is in-domain for one run and out-of-domain for
        another, the in-domain run still returns data — the out-of-domain
        run is silently dropped from the expected set. The whole stream must
        not crash because of one run."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        # In-domain: aifs is global, covers Boston
        aifs_run = store.create_run("aifs", INIT_TIME)
        store.register_forecasts(
            aifs_run, VALID_TIMES[0], MemberType.CF, "https://test/cf_000",
            [("2t", OM_FIXTURE_DIR / "cf_2t_000.om")],
        )
        # Out-of-domain: arome-france covers Western Europe only
        arome_run = store.create_run("arome-france", INIT_TIME)
        reader = Reader(store)

        # Constrain expected set to the single registered (cf, step 0) so the
        # poll loop terminates instead of waiting for unregistered data.
        def mock_expected(run, since, until):
            return [VALID_TIMES[0]], ["cf"]

        with patch("ecmwf_charts.reader.expected_for_run", side_effect=mock_expected):
            # Boston: inside aifs grid, outside AROME-France grid
            result = await reader.stream(["2t"], 42.36, -71.06, [aifs_run, arome_run])
            assert aifs_run.id in result.expected
            assert arome_run.id not in result.expected

            points = await _collect(result.points)
        aifs_points = [p for p in points if p.run_id == aifs_run.id]
        arome_points = [p for p in points if p.run_id == arome_run.id]
        assert len(aifs_points) == 1
        assert aifs_points[0].values[0] is not None
        assert arome_points == []
        store.close()

    @pytest.mark.asyncio
    async def test_skips_missing_files(self, tmp_path):
        """Missing OM files are skipped, not crashes."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("aifs", INIT_TIME)
        vt0, vt6 = VALID_TIMES[0], VALID_TIMES[1]
        # Register a file that doesn't exist on disk
        store.register_forecasts(
            run, vt0, MemberType.CF, "https://test/cf_000",
            [("2t", tmp_path / "nonexistent.om")],
        )
        # And one that does
        store.register_forecasts(
            run, vt6, MemberType.CF, "https://test/cf_006",
            [("2t", OM_FIXTURE_DIR / "cf_2t_006.om")],
        )

        def mock_expected(run, since, until):
            return [vt0, vt6], ["cf"]

        reader = Reader(store)
        with patch("ecmwf_charts.reader.expected_for_run", side_effect=mock_expected):
            result = await reader.stream(["2t"], LAT, LON, [run])
            points = await _collect(result.points)
        # Missing file is skipped but counted as sent; only existing file yields
        assert len(points) == 1
        assert points[0].valid_time == vt6
        store.close()

    @pytest.mark.asyncio
    async def test_polls_for_new_data(self, tmp_path):
        """Data registered after stream starts is picked up on next poll."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("aifs", INIT_TIME)
        vt0, vt6 = VALID_TIMES[0], VALID_TIMES[1]

        # Start with only step 0
        store.register_forecasts(
            run, vt0, MemberType.CF, "https://test/cf_000",
            [("2t", OM_FIXTURE_DIR / "cf_2t_000.om")],
        )

        def mock_expected(run, since, until):
            return [vt0, vt6], ["cf"]

        reader = Reader(store)
        with patch("ecmwf_charts.reader.expected_for_run", side_effect=mock_expected):
            result = await reader.stream(["2t"], LAT, LON, [run])

            points = []
            async def collect_with_insert():
                async for p in result.points:
                    points.append(p)
                    if len(points) == 1:
                        # After first point arrives, register step 6
                        store.register_forecasts(
                            run, vt6, MemberType.CF, "https://test/cf_006",
                            [("2t", OM_FIXTURE_DIR / "cf_2t_006.om")],
                        )

            with patch("asyncio.sleep", return_value=None):
                await collect_with_insert()

        assert len(points) == 2
        assert {p.valid_time for p in points} == {vt0, vt6}
        store.close()

    @pytest.mark.asyncio
    async def test_stop_terminates_poll_loop(self, tmp_path):
        """Calling result.stop() breaks out of the poll loop promptly."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("aifs", INIT_TIME)
        vt0, vt6 = VALID_TIMES[0], VALID_TIMES[1]
        store.register_forecasts(
            run, vt0, MemberType.CF, "https://test/cf_000",
            [("2t", OM_FIXTURE_DIR / "cf_2t_000.om")],
        )

        # vt6 will never arrive
        def mock_expected(run, since, until):
            return [vt0, vt6], ["cf"]

        reader = Reader(store)
        with patch("ecmwf_charts.reader.expected_for_run", side_effect=mock_expected):
            result = await reader.stream(["2t"], LAT, LON, [run])

            points = []
            async for p in result.points:
                points.append(p)
                result.stop()

        assert len(points) == 1
        assert points[0].valid_time == vt0
        store.close()

    @pytest.mark.asyncio
    async def test_migrated_data_readable(self, tmp_path):
        """Data migrated from step→valid_time must be readable through the
        reader. If the migration produces a different timestamp format than
        the ingester (e.g. space vs T separator), the reader returns empty
        traces — the chart shows no data after a server restart."""
        import sqlite3
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE runs (model TEXT, init_time TEXT, PRIMARY KEY (model, init_time))")
        conn.execute("CREATE TABLE forecasts (model TEXT, init_time TEXT, step INTEGER, "
                     "member_type TEXT, param TEXT, file_path TEXT, source_url TEXT, created_at TEXT, "
                     "PRIMARY KEY (model, init_time, step, member_type, param))")
        conn.execute("INSERT INTO runs VALUES ('aifs', '2026-04-10T12:00:00')")
        om_path = str(OM_FIXTURE_DIR / "cf_2t_000.om")
        conn.execute("INSERT INTO forecasts VALUES ('aifs', '2026-04-10T12:00:00', 0, 'cf', '2t', ?, 'http://x', '2026-04-10')",
                     (om_path,))
        conn.commit()
        conn.close()

        store = Store(db_path, tmp_path / "gribs")
        run = store.list_runs(model="aifs")[0]
        reader = Reader(store)
        result = await reader.read("2t", LAT, LON, [run])
        store.close()

        assert len(result.traces) > 0, "Migrated data not found — timestamp format mismatch?"

    @pytest.mark.asyncio
    async def test_since_filters_valid_times(self, stream_store):
        """read(since=) excludes early valid_times from results."""
        store, run = stream_store
        reader = Reader(store)
        # since = init_time + 12h → only VALID_TIMES[2] included
        since = datetime(2026, 4, 11, 0)
        result = await reader.read("2t", LAT, LON, [run], since=since)
        vts = {vt for t in result.traces for vt in t.valid_times}
        assert VALID_TIMES[0] not in vts
        assert VALID_TIMES[1] not in vts
        assert VALID_TIMES[2] in vts

    @pytest.mark.asyncio
    async def test_until_filters_valid_times(self, stream_store):
        """read(until=) excludes late valid_times from results."""
        store, run = stream_store
        reader = Reader(store)
        # until = init_time + 6h → only VALID_TIMES[0:2] included
        until = datetime(2026, 4, 10, 18)
        result = await reader.read("2t", LAT, LON, [run], until=until)
        vts = {vt for t in result.traces for vt in t.valid_times}
        assert VALID_TIMES[0] in vts
        assert VALID_TIMES[1] in vts
        assert VALID_TIMES[2] not in vts

    @pytest.mark.asyncio
    async def test_analysis_run_without_since_raises(self, tmp_path):
        """Analysis runs require a since parameter — without it, ValueError."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        analysis_run = store.analysis_run("aifs")
        reader = Reader(store)
        with pytest.raises(ValueError, match="requires since"):
            await reader.stream(["2t"], LAT, LON, [analysis_run])
        store.close()

    @pytest.mark.asyncio
    @patch("ecmwf_charts.reader.expected_for_run", side_effect=_mock_expected)
    async def test_stream_continues_when_one_file_raises(
        self, _mock, stream_store, monkeypatch,
    ):
        """One worker raising mid-stream is logged and skipped; the other
        reads still yield. Regression guard for the per-future try/except
        in the drain loop -- earlier serial code would have aborted the
        whole stream on a single OM read error."""
        from ecmwf_charts import reader as reader_mod

        real_read = reader_mod._read_one_sync

        def selective_read(file_path, *args, **kwargs):
            # Deterministic, thread-safe target: one specific fixture
            # filename always raises, everything else passes through.
            if "cf_2t_000" in str(file_path):
                raise OSError("simulated corrupt file")
            return real_read(file_path, *args, **kwargs)

        monkeypatch.setattr("ecmwf_charts.reader._read_one_sync", selective_read)

        store, run = stream_store
        reader = Reader(store)
        result = await reader.stream(["2t"], LAT, LON, [run])
        points = await _collect(result.points)
        # stream_store has 3 steps × 2 mts × 1 param = 6 forecasts.
        # cf-2t-step-0 fails; the other 5 should still arrive.
        assert len(points) == 5
        keys = {(p.valid_time, p.member_type, p.param) for p in points}
        assert (VALID_TIMES[0], "cf", "2t") not in keys

    @pytest.mark.asyncio
    @patch("ecmwf_charts.reader.expected_for_run", side_effect=_mock_expected)
    async def test_stream_cancels_inflight_on_consumer_exit(
        self, _mock, stream_store, monkeypatch,
    ):
        """When the consumer aborts (task cancel / SSE client disconnect)
        the generator's finally cancels queued futures so the pool stays
        free for the next stream rather than churning on work no one is
        listening for."""
        import threading
        from ecmwf_charts import reader as reader_mod

        # Block every worker on an event; if the test forgets to set
        # the event the timeout bails so the suite never hangs.
        release = threading.Event()

        def blocking_read(*args, **kwargs):
            if not release.wait(timeout=2.0):
                raise RuntimeError("blocking_read timed out")
            return [1.0] * 50

        monkeypatch.setattr("ecmwf_charts.reader._read_one_sync", blocking_read)

        store, run = stream_store
        reader = Reader(store)
        result = await reader.stream(["2t"], LAT, LON, [run])

        async def consume():
            async for _ in result.points:
                pass

        task = asyncio.create_task(consume())
        # Wait long enough for the generator to submit its batch and
        # for workers to start blocking on release.
        await asyncio.sleep(0.05)
        task.cancel()
        # Let blocked workers finish so the pool isn't tied up beyond
        # this test (won't affect the assertion below).
        release.set()
        # The cancelled consumer should terminate promptly -- finally
        # cancels queued futures rather than waiting on them.
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)

