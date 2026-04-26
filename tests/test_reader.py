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
        _, param_files = _convert_to_om(grib, om_dir, "fc", 0)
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

    def test_clamps_to_bounds(self):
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


# -- OM metadata --

class TestOmGridAndData:
    def test_reads_grid_from_new_format(self):
        from ecmwf_charts.reader import _om_grid_and_data
        reader = OmFileReader(str(OM_FIXTURE_DIR / "cf_2t_000.om"))
        grid_id, data_var = _om_grid_and_data(reader, "aifs")
        assert grid_id == "ecmwf_0.25_180"
        assert data_var.shape == (721, 1440, 1)
        reader.close()

    def test_falls_back_on_old_format(self, tmp_path):
        """Old OM files without grid scalar fall back to model default."""
        from ecmwf_charts.reader import _om_grid_and_data
        from omfiles import OmFileWriter
        # Write old-style OM file (bare array, no group)
        arr = np.zeros((3, 3, 1), dtype=np.float32)
        om_path = tmp_path / "old.om"
        writer = OmFileWriter(str(om_path))
        child = writer.write_array(arr, chunks=[3, 3, 1], scale_factor=1.0,
                                   add_offset=0.0, name="data")
        writer.close(child)

        reader = OmFileReader(str(om_path))
        grid_id, data_var = _om_grid_and_data(reader, "aifs")
        assert grid_id == "ecmwf_0.25_180"  # model default
        assert data_var.shape == (3, 3, 1)  # root is the data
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
    async def test_reads_old_sparse_member_layout(self, tmp_path):
        """Old PF files have a phantom NaN at member index 0. Reader must
        skip it and still return the real members."""
        from omfiles import OmFileWriter
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = store.create_run("aifs", datetime(2026, 4, 10, 12))

        # Build an old-layout OM file: shape [nj, ni, 4] with index 0 = NaN
        NJ, NI = 721, 1440
        arr = np.full((NJ, NI, 4), np.nan, dtype=np.float32)
        for m in [1, 2, 3]:
            arr[:, :, m] = float(m) * 1.0  # distinct values per member
        om_path = tmp_path / "2t_000_pf.om"
        writer = OmFileWriter(str(om_path))
        child = writer.write_array(arr, chunks=[8, 8, 4],
                                   scale_factor=20.0, add_offset=0.0,
                                   compression="pfor_delta_2d", name="data")
        writer.close(child)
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
        """StreamResult carries snapped lat/lon, units, and expected model info."""
        store, run = stream_store
        reader = Reader(store)
        result = await reader.stream(["2t"], LAT, LON, [run])
        assert isinstance(result, StreamResult)
        assert abs(result.lat - LAT) < 0.25
        assert abs(result.lon - LON) < 0.25
        assert result.units["2t"] == "°C"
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

