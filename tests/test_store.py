import sqlite3

import pytest
from datetime import datetime
from pathlib import Path

from ecmwf_charts.store import ForecastFile, GribMessage, Store, MemberType, Run


def make_run(model="aifs-ens", hour=12):
    return Run(model=model, init_time=datetime(2026, 4, 10, hour))


def _msgs(*params, member=0):
    """Create GribMessage list from param names with fake offsets."""
    return [GribMessage(param=p, member=member, offset=i * 1000) for i, p in enumerate(params)]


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
        store.register_grib(run, step, MemberType.CF, Path(f"cf_{step:03d}.grib2"), _msgs("2d", "2t", "tp"))
        store.register_grib(run, step, MemberType.PF, Path(f"pf_{step:03d}.grib2"), _msgs("2d", "2t", "tp"))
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


class TestRegisterGrib:
    def test_registers_and_retrieves(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 24, MemberType.PF, Path("pf_024.grib2"), _msgs("2d", "2t"))
        files = store.get_grib_files(run)
        assert len(files) == 1
        assert files[0].step == 24
        assert files[0].member_type == MemberType.PF

    def test_replace_on_duplicate(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 24, MemberType.PF, Path("old.grib2"), _msgs("2d"))
        store.register_grib(run, 24, MemberType.PF, Path("new.grib2"), _msgs("2d", "2t"))
        files = store.get_grib_files(run)
        assert len(files) == 1
        assert files[0].file_path == Path("new.grib2")
        # Messages should be replaced too
        msgs = store.get_message_offsets(run, 24, MemberType.PF, "2t")
        assert len(msgs) == 1

    def test_registered_grib_is_immediately_queryable(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 24, MemberType.CF, Path("cf.grib2"), _msgs("2d"))
        assert len(store.get_grib_files(run)) == 1

    def test_per_param_files_at_same_step(self, store):
        """DWD-style: separate files per param at the same step and member_type."""
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 6, MemberType.FC, Path("t_2m_006.grib2"), _msgs("2t"))
        store.register_grib(run, 6, MemberType.FC, Path("td_2m_006.grib2"), _msgs("2d"))

        # Both files coexist — old schema would have overwritten
        files = store.get_grib_files(run)
        assert len(files) == 2
        paths = {f.file_path for f in files}
        assert paths == {Path("t_2m_006.grib2"), Path("td_2m_006.grib2")}

        # Param filter returns the right file
        files_2t = store.get_grib_files(run, param="2t")
        assert len(files_2t) == 1
        assert files_2t[0].file_path == Path("t_2m_006.grib2")

        # get_files_with_messages returns both with correct offsets
        fm_2t = store.get_files_with_messages(run, "2t")
        fm_2d = store.get_files_with_messages(run, "2d")
        assert len(fm_2t) == 1
        assert fm_2t[0].file_path == Path("t_2m_006.grib2")
        assert len(fm_2d) == 1
        assert fm_2d[0].file_path == Path("td_2m_006.grib2")


class TestMessageOffsets:
    def test_returns_offsets_for_param(self, store):
        run = make_run()
        store.create_run(run)
        messages = [
            GribMessage(param="2t", member=0, offset=0),
            GribMessage(param="2t", member=1, offset=1000),
            GribMessage(param="2d", member=0, offset=2000),
        ]
        store.register_grib(run, 0, MemberType.PF, Path("pf.grib2"), messages)
        result = store.get_message_offsets(run, 0, MemberType.PF, "2t")
        assert len(result) == 2
        assert {m.member for m in result} == {0, 1}
        assert {m.offset for m in result} == {0, 1000}

    def test_no_match_returns_empty(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 0, MemberType.CF, Path("cf.grib2"), _msgs("2t"))
        result = store.get_message_offsets(run, 0, MemberType.CF, "msl")
        assert result == []


class TestFilesWithMessages:
    def test_returns_grouped_by_file(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 0, MemberType.CF, Path("cf_000.grib2"), [
            GribMessage(param="2t", member=0, offset=0),
            GribMessage(param="2d", member=0, offset=1000),
        ])
        store.register_grib(run, 0, MemberType.PF, Path("pf_000.grib2"), [
            GribMessage(param="2t", member=1, offset=0),
            GribMessage(param="2t", member=2, offset=1000),
            GribMessage(param="2d", member=1, offset=2000),
        ])
        result = store.get_files_with_messages(run, "2t")
        assert len(result) == 2  # cf + pf
        cf = result[0]
        assert cf.file_path == Path("cf_000.grib2")
        assert len(cf.messages) == 1
        pf = result[1]
        assert len(pf.messages) == 2

    def test_multiple_steps(self, run_with_data, store):
        result = store.get_files_with_messages(run_with_data, "2d")
        assert len(result) == 8  # 4 steps × 2 member types
        steps = [fm.step for fm in result]
        assert steps == sorted(steps)

    def test_no_match_returns_empty(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 0, MemberType.CF, Path("cf.grib2"), _msgs("2t"))
        assert store.get_files_with_messages(run, "msl") == []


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

    def test_unregistered_steps_not_available(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 0, MemberType.CF, Path("a.grib2"), _msgs("2d"))
        assert store.get_available_steps(run) == [0]


class TestIsRegistered:
    def test_false_before_registration(self, store):
        run = make_run()
        store.create_run(run)
        assert store.is_registered(Path("cf_000.grib2")) is False

    def test_true_after_registration(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 0, MemberType.CF, Path("cf_000.grib2"), _msgs("2t"))
        assert store.is_registered(Path("cf_000.grib2")) is True

    def test_false_for_different_path(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 0, MemberType.CF, Path("cf_000.grib2"), _msgs("2t"))
        assert store.is_registered(Path("pf_000.grib2")) is False

    def test_accepts_str_or_path(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 0, MemberType.CF, Path("/data/cf_000.grib2"), _msgs("2t"))
        assert store.is_registered("/data/cf_000.grib2") is True
        assert store.is_registered(Path("/data/cf_000.grib2")) is True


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

    def test_has_data_excludes_empty_runs(self, store):
        empty = make_run(hour=0)
        with_data = make_run(hour=12)
        store.create_run(empty)
        store.create_run(with_data)
        grib_path = store.grib_dir / "test.grib2"
        grib_path.write_bytes(b"fake")
        store.register_grib(with_data, 0, MemberType.CF, grib_path, _msgs("2d"))
        runs = store.list_runs(has_data=True)
        assert len(runs) == 1
        assert runs[0].init_time == with_data.init_time


class TestGetLatestRun:
    def test_returns_most_recent(self, store):
        store.create_run(make_run(hour=0))
        store.create_run(make_run(hour=12))
        run = store.get_latest_run("aifs-ens")
        assert run.init_time == datetime(2026, 4, 10, 12)

    def test_returns_none_when_empty(self, store):
        assert store.get_latest_run("aifs-ens") is None


class TestRetention:
    def test_deletes_old_runs(self, store):
        run = Run(model="aifs-ens", init_time=datetime(2026, 4, 8, 0))
        store.create_run(run)
        grib_path = store.grib_dir / "old.grib2"
        grib_path.write_bytes(b"fake grib")
        store.register_grib(run, 0, MemberType.CF, grib_path, _msgs("2d"))

        store.delete_runs_before(datetime(2026, 4, 9, 0))

        assert store.list_runs() == []
        assert not grib_path.exists()

    def test_keeps_recent_runs(self, store):
        store.create_run(make_run())
        store.delete_runs_before(datetime(2026, 4, 9, 0))
        assert len(store.list_runs()) == 1


class TestSchemaMigration:
    """Opening a Store with the old two-table schema auto-migrates."""

    def _create_old_schema(self, db_path):
        conn = sqlite3.connect(db_path)
        conn.execute("""CREATE TABLE runs (
            model TEXT NOT NULL, init_time TEXT NOT NULL,
            PRIMARY KEY (model, init_time))""")
        conn.execute("""CREATE TABLE grib_files (
            model TEXT NOT NULL, init_time TEXT NOT NULL,
            step INTEGER NOT NULL, member_type TEXT NOT NULL,
            file_path TEXT NOT NULL,
            PRIMARY KEY (model, init_time, step, member_type))""")
        conn.execute("""CREATE TABLE grib_messages (
            model TEXT NOT NULL, init_time TEXT NOT NULL,
            step INTEGER NOT NULL, member_type TEXT NOT NULL,
            param TEXT NOT NULL, member INTEGER NOT NULL,
            offset INTEGER NOT NULL)""")
        conn.execute("INSERT INTO runs VALUES ('m', '2026-04-10T12:00:00')")
        conn.execute("INSERT INTO grib_files VALUES ('m', '2026-04-10T12:00:00', 0, 'cf', '/data/cf.grib2')")
        conn.execute("INSERT INTO grib_messages VALUES ('m', '2026-04-10T12:00:00', 0, 'cf', '2t', 0, 0)")
        conn.execute("INSERT INTO grib_messages VALUES ('m', '2026-04-10T12:00:00', 0, 'cf', '2d', 0, 1000)")
        conn.commit()
        conn.close()

    def test_migrates_data(self, tmp_path):
        db_path = tmp_path / "old.db"
        self._create_old_schema(db_path)

        store = Store(db_path, tmp_path / "gribs")

        # grib_files table should be gone
        tables = [r[0] for r in store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]
        assert "grib_files" not in tables

        # Data should be queryable through normal API
        run = Run(model="m", init_time=datetime(2026, 4, 10, 12))
        files = store.get_grib_files(run)
        assert len(files) == 1
        assert files[0].file_path == Path("/data/cf.grib2")

        msgs = store.get_message_offsets(run, 0, MemberType.CF, "2t")
        assert len(msgs) == 1
        store.close()

    def test_fresh_db_has_no_grib_files_table(self, tmp_path):
        store = Store(tmp_path / "fresh.db", tmp_path / "gribs")
        tables = [r[0] for r in store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]
        assert "grib_files" not in tables
        assert "grib_messages" in tables
        assert "forecasts" in tables
        store.close()


# -- Forecasts (OM path) --


class TestRegisterForecasts:
    def test_registers_and_retrieves(self, store):
        run = make_run()
        store.create_run(run)
        store.register_forecasts(
            run, 0, MemberType.EF, "https://example.com/ef_000.grib2",
            [("2t", Path("ef_2t_000.om")), ("2d", Path("ef_2d_000.om"))],
        )
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 1
        assert forecasts[0].step == 0
        assert forecasts[0].param == "2t"
        assert forecasts[0].file_path == Path("ef_2t_000.om")

    def test_multiple_steps(self, store):
        run = make_run()
        store.create_run(run)
        for step in [0, 6, 12]:
            store.register_forecasts(
                run, step, MemberType.CF, f"https://example.com/cf_{step:03d}",
                [("2t", Path(f"cf_2t_{step:03d}.om"))],
            )
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 3
        assert [f.step for f in forecasts] == [0, 6, 12]

    def test_replace_on_duplicate(self, store):
        run = make_run()
        store.create_run(run)
        store.register_forecasts(
            run, 0, MemberType.CF, "https://old",
            [("2t", Path("old.om"))],
        )
        store.register_forecasts(
            run, 0, MemberType.CF, "https://new",
            [("2t", Path("new.om"))],
        )
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 1
        assert forecasts[0].file_path == Path("new.om")

    def test_no_match_returns_empty(self, store):
        run = make_run()
        store.create_run(run)
        assert store.get_forecasts(run, "msl") == []


class TestIsSourceRegistered:
    def test_false_before_registration(self, store):
        assert store.is_source_registered("https://example.com/ef_000") is False

    def test_true_after_registration(self, store):
        run = make_run()
        store.create_run(run)
        store.register_forecasts(
            run, 0, MemberType.EF, "https://example.com/ef_000",
            [("2t", Path("ef_2t_000.om"))],
        )
        assert store.is_source_registered("https://example.com/ef_000") is True

    def test_false_for_different_url(self, store):
        run = make_run()
        store.create_run(run)
        store.register_forecasts(
            run, 0, MemberType.EF, "https://example.com/ef_000",
            [("2t", Path("ef_2t_000.om"))],
        )
        assert store.is_source_registered("https://example.com/ef_006") is False


class TestDualPathSharedMethods:
    """Shared methods (list_runs, get_available_steps, delete_runs_before)
    must query both grib_messages and forecasts tables."""

    def test_has_data_includes_forecast_only_run(self, store):
        run = make_run()
        store.create_run(run)
        store.register_forecasts(
            run, 0, MemberType.CF, "https://example.com/cf_000",
            [("2t", Path("cf_2t_000.om"))],
        )
        runs = store.list_runs(has_data=True)
        assert len(runs) == 1

    def test_available_steps_unions_both_tables(self, store):
        run = make_run()
        store.create_run(run)
        store.register_grib(run, 0, MemberType.CF, Path("cf_000.grib2"), _msgs("2t"))
        store.register_forecasts(
            run, 6, MemberType.CF, "https://example.com/cf_006",
            [("2t", Path("cf_2t_006.om"))],
        )
        steps = store.get_available_steps(run)
        assert steps == [0, 6]

    def test_retention_deletes_forecasts(self, store):
        run = Run(model="aifs-ens", init_time=datetime(2026, 4, 8, 0))
        store.create_run(run)
        om_path = store.grib_dir / "old.om"
        om_path.write_bytes(b"fake om")
        store.register_forecasts(
            run, 0, MemberType.CF, "https://example.com/cf_000",
            [("2t", om_path)],
        )
        store.delete_runs_before(datetime(2026, 4, 9, 0))
        assert store.list_runs() == []
        assert not om_path.exists()
