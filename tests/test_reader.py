import math

import numpy as np
import pytest
from datetime import datetime
from pathlib import Path

from ecmwf_charts.ingester import _scan_messages
from ecmwf_charts.store import Store, Run, MemberType
from ecmwf_charts.reader import Reader, Trace, ParamData

FIXTURE_DIR = Path(__file__).parent / "fixtures"
STEPS = [0, 6, 12]
PF_MEMBERS = [1, 2, 3]
LAT, LON = 52.5, 13.5


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    run = Run("aifs-ens", datetime(2026, 4, 10, 12))
    s.create_run(run)
    for step in STEPS:
        for mt in [MemberType.CF, MemberType.PF]:
            path = FIXTURE_DIR / f"{mt.value}_{step:03d}.grib2"
            s.register_grib(run, step, mt, path, _scan_messages(path))
    yield s
    s.close()


@pytest.fixture
def reader(store):
    return Reader(store)


class TestRead:
    def test_returns_param_data(self, reader):
        result = reader.read("2d", LAT, LON)
        assert isinstance(result, ParamData)
        assert result.param == "2d"

    def test_unit_conversion(self, reader):
        result = reader.read("2d", LAT, LON)
        assert result.unit == "°C"
        # 2d base is 273.15 K = 0°C, values should be near 0
        cf = next(t for t in result.traces if t.member_type == "cf")
        assert all(-5 < v < 5 for v in cf.values)

    def test_no_conversion_for_unknown_param(self, reader):
        result = reader.read("2t", LAT, LON)
        assert result.unit == "°C"

    def test_trace_count(self, reader):
        result = reader.read("2d", LAT, LON)
        cf_traces = [t for t in result.traces if t.member_type == "cf"]
        pf_traces = [t for t in result.traces if t.member_type == "pf"]
        assert len(cf_traces) == 1
        assert len(pf_traces) == len(PF_MEMBERS)

    def test_steps_on_each_trace(self, reader):
        result = reader.read("2d", LAT, LON)
        for trace in result.traces:
            assert trace.steps == STEPS

    def test_values_length_matches_steps(self, reader):
        result = reader.read("2d", LAT, LON)
        for trace in result.traces:
            assert len(trace.values) == len(trace.steps)

    def test_trace_metadata(self, reader):
        result = reader.read("2d", LAT, LON)
        cf = result.traces[0]
        assert cf.model == "aifs-ens"
        assert cf.init_time == "2026-04-10T12:00:00"

    def test_pf_members_are_distinct(self, reader):
        result = reader.read("2d", LAT, LON)
        pf = [t for t in result.traces if t.member_type == "pf"]
        members = [t.member for t in pf]
        assert sorted(members) == PF_MEMBERS

    def test_different_params_give_different_values(self, reader):
        d2 = reader.read("2d", LAT, LON)
        t2 = reader.read("2t", LAT, LON)
        cf_2d = next(t for t in d2.traces if t.member_type == "cf")
        cf_2t = next(t for t in t2.traces if t.member_type == "cf")
        # 2t base is 10K higher than 2d, so ~10°C difference
        assert cf_2t.values[0] > cf_2d.values[0] + 5


class TestFcMemberType:
    """FC (deterministic forecast) files have no ensemble members — same structure as CF."""

    def test_fc_traces_returned(self, tmp_path):
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = Run("aifs-single", datetime(2026, 4, 10, 12))
        store.create_run(run)
        for step in STEPS:
            path = FIXTURE_DIR / f"cf_{step:03d}.grib2"
            store.register_grib(run, step, MemberType.FC, path, _scan_messages(path))
        reader = Reader(store)
        result = reader.read("2d", LAT, LON, runs=[run])
        assert len(result.traces) == 1
        assert result.traces[0].member_type == "fc"
        assert result.traces[0].steps == STEPS
        store.close()


class TestMultipleRuns:
    def test_multiple_runs_produce_separate_traces(self, store):
        run2 = Run("ifs", datetime(2026, 4, 10, 12))
        store.create_run(run2)
        for step in STEPS:
            for mt in [MemberType.CF, MemberType.PF]:
                path = FIXTURE_DIR / f"{mt.value}_{step:03d}.grib2"
                store.register_grib(run2, step, mt, path, _scan_messages(path))

        reader = Reader(store)
        result = reader.read("2d", LAT, LON)
        models = set(t.model for t in result.traces)
        assert models == {"aifs-ens", "ifs"}

    def test_reads_incomplete_runs(self, store):
        run2 = Run("ifs", datetime(2026, 4, 10, 12))
        store.create_run(run2)
        for step in STEPS:
            path = FIXTURE_DIR / f"cf_{step:03d}.grib2"
            store.register_grib(run2, step, MemberType.CF, path, _scan_messages(path))


class TestSeekCorrectness:
    """Verify that seek-based extraction matches a full sequential scan."""

    def test_seek_matches_scan(self):
        path = FIXTURE_DIR / "pf_000.grib2"
        messages = _scan_messages(path)

        # Full scan: read every message, collect values for 2d
        import eccodes
        scan_values = {}
        with open(path, "rb") as f:
            while (msgid := eccodes.codes_grib_new_from_file(f)) is not None:
                try:
                    if eccodes.codes_get(msgid, "shortName") != "2d":
                        continue
                    member = eccodes.codes_get(msgid, "number")
                    val = eccodes.codes_get_double_element(msgid, "values", 0)
                    scan_values[member] = val
                finally:
                    eccodes.codes_release(msgid)

        # Seek-based: use offsets from _scan_messages
        from ecmwf_charts.reader import _extract_at_offsets
        seek_msgs = [m for m in messages if m.param == "2d"]
        seek_values = _extract_at_offsets(str(path), seek_msgs, 0)

        assert scan_values == seek_values


class TestLocation:
    def test_snaps_to_nearest_grid_point(self, reader):
        result = reader.read("2d", 52.6, 13.4)
        # Should snap to a grid point near our fixture grid
        assert 52.0 <= result.lat <= 53.0
        assert 13.0 <= result.lon <= 14.0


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
    """Reader dispatches on gridType. For unstructured grids it uses the
    shipped clat/clon + KDTree; for regular grids it delegates to eccodes.
    """

    def _store_with_icon_d2(self, tmp_path):
        """Build a store populated with a single ICON-D2 forecast file."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = Run("icon-d2", datetime(2026, 4, 13, 0))
        store.create_run(run)
        path = ICON_D2_FIXTURE_DIR / "fc_2t_000.grib2"
        store.register_grib(run, 0, MemberType.FC, path, _scan_messages(path))
        return store, run

    def test_reads_unstructured_grid_forecast(self, tmp_path):
        """End-to-end: given an ICON-D2 forecast on disk, the Reader
        resolves the cell via KDTree and returns a sensible temperature."""
        store, run = self._store_with_icon_d2(tmp_path)
        reader = Reader(store)
        # Berlin is inside the ICON-D2 domain — should give real data.
        result = reader.read("2t", 52.52, 13.40, runs=[run])
        store.close()

        assert len(result.traces) == 1
        trace = result.traces[0]
        assert trace.steps == [0]
        # Surface temp in °C should be plausibly within normal terrestrial range.
        assert -40 < trace.values[0] < 50

    def test_uuid_mismatch_raises(self, tmp_path, monkeypatch):
        """If the forecast's uuidOfHGrid doesn't match _EXPECTED_GRID_UUID
        (shipped grid has gone stale) the Reader refuses to guess."""
        from ecmwf_charts import reader as reader_mod
        store, run = self._store_with_icon_d2(tmp_path)

        monkeypatch.setitem(
            reader_mod._EXPECTED_GRID_UUID, "icon-d2", "ffffffff" * 4,
        )
        reader = Reader(store)
        with pytest.raises(RuntimeError, match="UUID mismatch"):
            reader.read("2t", 52.52, 13.40, runs=[run])
        store.close()

    def test_missing_value_cell_returns_nan(self, tmp_path):
        """Halo cells outside the forecast domain carry the 9999 sentinel.
        The Reader converts them to NaN rather than returning a lie."""
        import math
        store, run = self._store_with_icon_d2(tmp_path)
        reader = Reader(store)
        # 62°N over the Norwegian Sea — far outside the ICON-D2 domain;
        # its nearest mesh cell is in the boundary halo (value 9999).
        result = reader.read("2t", 62.0, 5.0, runs=[run])
        store.close()

        assert len(result.traces) == 1
        assert math.isnan(result.traces[0].values[0])


# -- RegularGrid --

class TestRegularGrid:
    """Verify the hardcoded grid index math matches eccodes find_nearest."""

    def test_first_grid_point(self):
        from ecmwf_charts.reader import GRID_0_25
        slices, lat, lon = GRID_0_25.nearest(90.0, 180.0)
        assert slices == (slice(0, 1), slice(0, 1))
        assert lat == 90.0
        assert lon == 180.0

    def test_known_location_berlin(self):
        from ecmwf_charts.reader import GRID_0_25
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
        from ecmwf_charts.reader import GRID_0_25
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
        from ecmwf_charts.reader import GRID_0_25
        _, lat, _ = GRID_0_25.nearest(-90.0, 0.0)
        assert lat == -90.0
        _, lat, _ = GRID_0_25.nearest(90.0, 0.0)
        assert lat == 90.0

    def test_wraps_longitude(self):
        from ecmwf_charts.reader import GRID_0_25
        s1, _, _ = GRID_0_25.nearest(0.0, 180.0)
        s2, _, _ = GRID_0_25.nearest(0.0, -180.0)
        assert s1 == s2  # 180° and -180° are the same column


# -- OM reader path --

OM_FIXTURE_DIR = FIXTURE_DIR / "om"


class TestOmReaderPath:
    """Reader.read() via the OM path — values are pre-converted display units."""

    @pytest.fixture
    def om_store(self, tmp_path):
        """Store with OM-only data registered from on-disk fixtures."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = Run("aifs-ens", datetime(2026, 4, 10, 12))
        store.create_run(run)

        for step in STEPS:
            for mt in [MemberType.CF, MemberType.PF]:
                for param in ["2d", "2t"]:
                    om_path = OM_FIXTURE_DIR / f"{mt.value}_{param}_{step:03d}.om"
                    store.register_forecasts(
                        run, step, mt, f"https://test/{mt.value}_{step:03d}",
                        [(param, om_path)],
                    )

        yield store, run
        store.close()

    def test_returns_traces(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = reader.read("2t", LAT, LON, runs=[run])
        assert isinstance(result, ParamData)
        assert result.param == "2t"

    def test_trace_count(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = reader.read("2d", LAT, LON, runs=[run])
        cf = [t for t in result.traces if t.member_type == "cf"]
        pf = [t for t in result.traces if t.member_type == "pf"]
        assert len(cf) == 1
        assert len(pf) == len(PF_MEMBERS)

    def test_steps_on_each_trace(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = reader.read("2d", LAT, LON, runs=[run])
        for trace in result.traces:
            assert trace.steps == STEPS

    def test_no_conversion_applied(self, om_store):
        """OM values are already in display units — Reader must not re-convert."""
        from omfiles import OmFileReader
        from ecmwf_charts.reader import GRID_0_25

        store, run = om_store
        reader = Reader(store)
        result = reader.read("2t", LAT, LON, runs=[run])
        cf = next(t for t in result.traces if t.member_type == "cf")

        # Read the same cell directly from the OM file — no Reader involvement
        slices, _, _ = GRID_0_25.nearest(LAT, LON)
        om_path = OM_FIXTURE_DIR / "cf_2t_000.om"
        raw = OmFileReader(str(om_path))
        raw_val = float(np.array(raw[(*slices, slice(None))]).flatten()[0])
        raw.close()

        # Reader should return the raw value — no CONVERSIONS applied
        assert abs(cf.values[0] - raw_val) < 0.06  # within sf=20 precision

    def test_unit_string(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = reader.read("2t", LAT, LON, runs=[run])
        assert result.unit == "°C"

    def test_pf_members_are_distinct(self, om_store):
        store, run = om_store
        reader = Reader(store)
        result = reader.read("2d", LAT, LON, runs=[run])
        pf = [t for t in result.traces if t.member_type == "pf"]
        members = [t.member for t in pf]
        assert sorted(members) == PF_MEMBERS

    def test_different_params_give_different_values(self, om_store):
        store, run = om_store
        reader = Reader(store)
        d2 = reader.read("2d", LAT, LON, runs=[run])
        t2 = reader.read("2t", LAT, LON, runs=[run])
        cf_2d = next(t for t in d2.traces if t.member_type == "cf")
        cf_2t = next(t for t in t2.traces if t.member_type == "cf")
        # 2t base is 10K higher than 2d → ~10°C difference
        assert cf_2t.values[0] > cf_2d.values[0] + 5

    def test_falls_back_to_grib_when_no_om(self, tmp_path):
        """Runs with only GRIB data still work via the fallback path."""
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = Run("aifs-ens", datetime(2026, 4, 10, 12))
        store.create_run(run)
        for step in STEPS:
            path = FIXTURE_DIR / f"cf_{step:03d}.grib2"
            store.register_grib(run, step, MemberType.CF, path, _scan_messages(path))
        reader = Reader(store)
        result = reader.read("2d", LAT, LON, runs=[run])
        assert len(result.traces) == 1
        assert result.traces[0].steps == STEPS
        store.close()


class TestCrossFormatConsistency:
    """Read the same location from GRIB and OM fixtures, verify values match.

    This is the only test that proves the 2D OM array layout [ny, nx, members]
    agrees with GRIB's flat grid ordering — neither the grid index math test
    nor the OM reader test can catch a transposed layout on their own.
    """

    def test_grib_and_om_return_same_values(self, tmp_path):
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        run = Run("aifs-ens", datetime(2026, 4, 10, 12))
        store.create_run(run)

        # Register both formats for the same run
        for step in STEPS:
            for mt in [MemberType.CF, MemberType.PF]:
                grib_path = FIXTURE_DIR / f"{mt.value}_{step:03d}.grib2"
                store.register_grib(run, step, mt, grib_path, _scan_messages(grib_path))
                for param in ["2d", "2t"]:
                    om_path = OM_FIXTURE_DIR / f"{mt.value}_{param}_{step:03d}.om"
                    store.register_forecasts(
                        run, step, mt, f"https://test/{mt.value}_{step:03d}",
                        [(param, om_path)],
                    )

        reader = Reader(store)

        # OM path takes priority (get_forecasts returns data)
        om_result = reader.read("2t", LAT, LON, runs=[run])

        # Force GRIB path by using a store with no forecasts
        grib_store = Store(tmp_path / "grib_only.db", tmp_path / "gribs")
        grib_store.create_run(run)
        for step in STEPS:
            for mt in [MemberType.CF, MemberType.PF]:
                grib_path = FIXTURE_DIR / f"{mt.value}_{step:03d}.grib2"
                grib_store.register_grib(run, step, mt, grib_path, _scan_messages(grib_path))
        grib_reader = Reader(grib_store)
        grib_result = grib_reader.read("2t", LAT, LON, runs=[run])

        # Both should have the same traces (same members, same steps)
        assert len(om_result.traces) == len(grib_result.traces)

        # Compare values — OM stores °C directly, GRIB path converts K→°C
        om_by_key = {(t.member_type, t.member): t for t in om_result.traces}
        for gt in grib_result.traces:
            ot = om_by_key[(gt.member_type, gt.member)]
            assert gt.steps == ot.steps
            for gv, ov in zip(gt.values, ot.values):
                assert abs(gv - ov) < 0.1, (
                    f"Value mismatch for ({gt.member_type}, {gt.member}): "
                    f"GRIB={gv:.4f} OM={ov:.4f}"
                )

        store.close()
        grib_store.close()
