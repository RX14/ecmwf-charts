import pytest
from datetime import datetime
from pathlib import Path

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
        s.register_grib(run, step, MemberType.CF, FIXTURE_DIR / f"cf_{step:03d}.grib2", ["2d", "2t"])
        s.register_grib(run, step, MemberType.PF, FIXTURE_DIR / f"pf_{step:03d}.grib2", ["2d", "2t"])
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
            store.register_grib(run, step, MemberType.FC, FIXTURE_DIR / f"cf_{step:03d}.grib2", ["2d", "2t"])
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
            store.register_grib(run2, step, MemberType.CF, FIXTURE_DIR / f"cf_{step:03d}.grib2", ["2d"])
            store.register_grib(run2, step, MemberType.PF, FIXTURE_DIR / f"pf_{step:03d}.grib2", ["2d"])

        reader = Reader(store)
        result = reader.read("2d", LAT, LON)
        models = set(t.model for t in result.traces)
        assert models == {"aifs-ens", "ifs"}

    def test_reads_incomplete_runs(self, store):
        run2 = Run("ifs", datetime(2026, 4, 10, 12))
        store.create_run(run2)
        for step in STEPS:
            store.register_grib(run2, step, MemberType.CF, FIXTURE_DIR / f"cf_{step:03d}.grib2", ["2d"])

        reader = Reader(store)
        result = reader.read("2d", LAT, LON)
        models = set(t.model for t in result.traces)
        assert "ifs" in models


class TestLocation:
    def test_snaps_to_nearest_grid_point(self, reader):
        result = reader.read("2d", 52.6, 13.4)
        # Should snap to a grid point near our fixture grid
        assert 52.0 <= result.lat <= 53.0
        assert 13.0 <= result.lon <= 14.0
