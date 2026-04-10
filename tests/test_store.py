import pytest
from datetime import datetime
from pathlib import Path

from ecmwf_charts.store import Store, Status, MemberType, Run


def make_run(model="aifs-ens", hour=12, status=Status.PENDING):
    return Run(model=model, init_time=datetime(2026, 4, 10, hour), status=status)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    yield s
    s.close()


@pytest.fixture
def run_with_data(store):
    """A run with a few grib files registered."""
    run = make_run()
    store.create_run(run)
    for step in [0, 6, 12, 24]:
        store.register_grib(run, step, MemberType.CF, Path(f"cf_{step:03d}.grib2"), ["2d", "2t", "tp"])
        store.register_grib(run, step, MemberType.PF, Path(f"pf_{step:03d}.grib2"), ["2d", "2t", "tp"])
    return run


class TestCreateRun:
    def test_creates(self, store):
        store.create_run(make_run())
        assert len(store.list_runs()) == 1

    def test_duplicate_is_noop(self, store):
        store.create_run(make_run())
        store.create_run(make_run())
        assert len(store.list_runs()) == 1

    def test_different_models(self, store):
        store.create_run(make_run(model="aifs-ens"))
        store.create_run(make_run(model="ifs"))
        assert len(store.list_runs()) == 2

    def test_initial_status_is_pending(self, store):
        store.create_run(make_run())
        runs = store.list_runs()
        assert runs[0].status == Status.PENDING


class TestRegisterGrib:
    def test_registers_and_retrieves(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 24, MemberType.PF, Path("pf_024.grib2"), ["2d", "2t"])
        files = store.get_grib_files(run)
        assert len(files) == 1
        assert files[0].step == 24
        assert files[0].member_type == MemberType.PF
        assert files[0].params == ["2d", "2t"]

    def test_replace_on_duplicate(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 24, MemberType.PF, Path("old.grib2"), ["2d"])
        store.register_grib(run, 24, MemberType.PF, Path("new.grib2"), ["2d", "2t"])
        files = store.get_grib_files(run)
        assert len(files) == 1
        assert files[0].file_path == Path("new.grib2")
        assert files[0].params == ["2d", "2t"]

    def test_default_status_is_ready(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 24, MemberType.CF, Path("cf.grib2"), ["2d"])
        files = store.get_grib_files(run)
        assert files[0].status == Status.READY


class TestParamFilter:
    def test_exact_match(self, run_with_data, store):
        files = store.get_grib_files(run_with_data, param="2d")
        assert len(files) == 8  # 4 steps × 2 types

    def test_no_substring_match(self, run_with_data, store):
        files = store.get_grib_files(run_with_data, param="t")
        assert len(files) == 0

    def test_no_match(self, run_with_data, store):
        files = store.get_grib_files(run_with_data, param="msl")
        assert len(files) == 0


class TestStepFilter:
    def test_single_step(self, run_with_data, store):
        files = store.get_grib_files(run_with_data, steps=[24])
        assert len(files) == 2  # cf + pf
        assert all(f.step == 24 for f in files)

    def test_multiple_steps(self, run_with_data, store):
        files = store.get_grib_files(run_with_data, steps=[0, 12])
        assert len(files) == 4  # 2 steps × 2 types

    def test_ordered_by_step(self, run_with_data, store):
        files = store.get_grib_files(run_with_data)
        steps = [f.step for f in files]
        assert steps == sorted(steps)


class TestMemberTypeFilter:
    def test_cf_only(self, run_with_data, store):
        files = store.get_grib_files(run_with_data, member_type=MemberType.CF)
        assert len(files) == 4
        assert all(f.member_type == MemberType.CF for f in files)

    def test_pf_only(self, run_with_data, store):
        files = store.get_grib_files(run_with_data, member_type=MemberType.PF)
        assert len(files) == 4

    def test_combined_filters(self, run_with_data, store):
        files = store.get_grib_files(
            run_with_data, param="2t", steps=[0, 6], member_type=MemberType.CF,
        )
        assert len(files) == 2


class TestAvailableSteps:
    def test_returns_sorted(self, run_with_data, store):
        steps = store.get_available_steps(run_with_data)
        assert steps == [0, 6, 12, 24]

    def test_excludes_non_ready(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 0, MemberType.CF, Path("a.grib2"), ["2d"])
        store.register_grib(run, 6, MemberType.CF, Path("b.grib2"), ["2d"], status=Status.DOWNLOADING)
        assert store.get_available_steps(run) == [0]


class TestListRuns:
    def test_lists_all(self, store):
        store.create_run(make_run(hour=0))
        store.create_run(make_run(hour=12))
        store.create_run(make_run(model="ifs"))
        assert len(store.list_runs()) == 3

    def test_filter_by_model(self, store):
        store.create_run(make_run())
        store.create_run(make_run(model="ifs"))
        runs = store.list_runs(model="ifs")
        assert len(runs) == 1
        assert runs[0].model == "ifs"

    def test_ordered_newest_first(self, store):
        store.create_run(make_run(hour=0))
        store.create_run(make_run(hour=12))
        runs = store.list_runs()
        assert runs[0].init_time > runs[1].init_time


class TestGetLatestRun:
    def test_returns_latest_ready(self, store):
        r1 = make_run(hour=0)
        r2 = make_run(hour=12)
        store.create_run(r1)
        store.create_run(r2)
        store.update_run_status(r1, Status.READY)
        store.update_run_status(r2, Status.READY)
        run = store.get_latest_run("aifs-ens")
        assert run.init_time == datetime(2026, 4, 10, 12)

    def test_skips_pending(self, store):
        r1 = make_run(hour=0)
        store.create_run(r1)
        store.update_run_status(r1, Status.READY)
        store.create_run(make_run(hour=12))  # stays pending
        run = store.get_latest_run("aifs-ens")
        assert run.init_time == datetime(2026, 4, 10, 0)

    def test_returns_none_when_empty(self, store):
        assert store.get_latest_run("aifs-ens") is None


class TestRetention:
    def test_deletes_old_runs(self, store):
        run = Run(model="aifs-ens", init_time=datetime(2026, 4, 8, 0), status=Status.PENDING)
        store.create_run(run)
        grib_path = store.grib_dir / "old.grib2"
        grib_path.write_bytes(b"fake grib")
        store.register_grib(run, 0, MemberType.CF, grib_path, ["2d"])

        store.delete_runs_before(datetime(2026, 4, 9, 0))

        assert store.list_runs() == []
        assert not grib_path.exists()

    def test_keeps_recent_runs(self, store):
        store.create_run(make_run())
        store.delete_runs_before(datetime(2026, 4, 9, 0))
        assert len(store.list_runs()) == 1
