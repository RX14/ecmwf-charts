import pytest
from datetime import datetime, timedelta
from pathlib import Path

from ecmwf_charts.store import ForecastFile, Store, MemberType


def make_run(store, model="aifs", hour=12):
    return store.create_run(model, datetime(2026, 4, 10, hour))


def _vt(init_hour: int, step: int) -> str:
    """valid_time ISO string for a step offset from 2026-04-10 at init_hour."""
    return (datetime(2026, 4, 10, init_hour) + timedelta(hours=step)).isoformat()


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    yield s
    s.close()


class TestRunId:
    def test_forecast_run_id_format(self, store):
        run = make_run(store, model="ifs", hour=6)
        assert run.id == "ifs_2026-04-10-06z"

    def test_analysis_run_id(self):
        from ecmwf_charts.store import Run
        run = Run(model="ifs", init_time=None)
        assert run.id == "ifs_analysis"


class TestCreateRun:
    def test_creates(self, store):
        make_run(store)
        assert len(store.list_runs()) == 1

    def test_duplicate_is_noop(self, store):
        make_run(store)
        make_run(store)
        assert len(store.list_runs()) == 1

    def test_different_models(self, store):
        make_run(store, model="aifs")
        make_run(store, model="ifs")
        assert len(store.list_runs()) == 2


class TestListRuns:
    def test_lists_all(self, store):
        make_run(store, hour=0)
        make_run(store, hour=12)
        make_run(store, model="ifs")
        assert len(store.list_runs()) == 3

    def test_filter_by_model(self, store):
        make_run(store)
        make_run(store, model="ifs")
        runs = store.list_runs(model="ifs")
        assert len(runs) == 1
        assert runs[0].model == "ifs"

    def test_ordered_newest_first(self, store):
        make_run(store, hour=0)
        make_run(store, hour=12)
        runs = store.list_runs()
        assert runs[0].init_time > runs[1].init_time

    def test_has_data_excludes_empty_runs(self, store):
        empty = make_run(store, hour=0)
        with_data = make_run(store, hour=12)
        store.register_forecasts(
            with_data, _vt(12, 0), MemberType.CF, "https://test/cf_000",
            [("2t", Path("2t_000_cf.om"))],
        )
        runs = store.list_runs(has_data=True)
        assert len(runs) == 1
        assert runs[0].init_time == with_data.init_time


class TestGetLatestRun:
    def test_returns_most_recent(self, store):
        make_run(store, hour=0)
        make_run(store, hour=12)
        run = store.get_latest_run("aifs")
        assert run.init_time == datetime(2026, 4, 10, 12)

    def test_returns_none_when_empty(self, store):
        assert store.get_latest_run("aifs") is None


class TestRetention:
    def test_deletes_old_runs(self, store):
        run = store.create_run("aifs", datetime(2026, 4, 8, 0))
        run_dir = store.data_dir / "aifs" / "2026-04-08-00z"
        run_dir.mkdir(parents=True)
        om_path = run_dir / "2t_000_cf.om"
        om_path.write_bytes(b"fake om")
        store.register_forecasts(
            run, "2026-04-08T00:00:00", MemberType.CF, "https://test/cf_000",
            [("2t", om_path)],
        )

        store.delete_runs_before(datetime(2026, 4, 9, 0))

        assert store.list_runs() == []
        assert not om_path.exists()
        assert not run_dir.exists()

    def test_cleans_up_old_model_directories(self, store):
        """After AIFS migration, file_path still points to old aifs-ens/ dir.
        Retention should clean up based on actual file paths, not model name."""
        run = store.create_run("aifs", datetime(2026, 4, 8, 0))
        # File lives under old directory name
        old_run_dir = store.data_dir / "aifs-ens" / "2026-04-08-00z"
        old_run_dir.mkdir(parents=True)
        om_path = old_run_dir / "2t_000_cf.om"
        om_path.write_bytes(b"fake om")
        store.register_forecasts(
            run, "2026-04-08T00:00:00", MemberType.CF, "https://test/cf_000",
            [("2t", om_path)],
        )

        store.delete_runs_before(datetime(2026, 4, 9, 0))

        assert not om_path.exists()
        assert not old_run_dir.exists()

    def test_preserves_analysis_runs(self, store):
        """Analysis rows must never be deleted by retention."""
        analysis_run = store.analysis_run("aifs")
        analysis_dir = store.data_dir / "aifs" / "analysis"
        analysis_dir.mkdir(parents=True)
        om_path = analysis_dir / "2026-04-08T00:00:00_2t.om"
        om_path.write_bytes(b"fake om")
        store.register_forecasts(
            analysis_run, "2026-04-08T00:00:00", MemberType.FC, "https://test/fc_000",
            [("2t", om_path)],
        )

        store.delete_runs_before(datetime(2026, 4, 30, 0))

        assert om_path.exists()
        assert len(store.get_forecasts(analysis_run, "2t")) == 1

    def test_keeps_recent_runs(self, store):
        make_run(store)
        store.delete_runs_before(datetime(2026, 4, 9, 0))
        assert len(store.list_runs()) == 1


class TestFreshSchema:
    def test_fresh_db_has_expected_tables(self, tmp_path):
        store = Store(tmp_path / "fresh.db", tmp_path / "gribs")
        tables = [r[0] for r in store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]
        assert "runs" in tables
        assert "forecasts" in tables
        store.close()


# -- Forecasts (OM path) --


class TestRegisterForecasts:
    def test_registers_and_retrieves(self, store):
        run = make_run(store)
        store.register_forecasts(
            run, _vt(12, 0), MemberType.EF, "https://example.com/ef_000.grib2",
            [("2t", Path("ef_2t_000.om")), ("2d", Path("ef_2d_000.om"))],
        )
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 1
        assert forecasts[0].valid_time == _vt(12, 0)
        assert forecasts[0].param == "2t"
        assert forecasts[0].file_path == Path("ef_2t_000.om")

    def test_multiple_valid_times(self, store):
        run = make_run(store)
        for step in [0, 6, 12]:
            store.register_forecasts(
                run, _vt(12, step), MemberType.CF, f"https://example.com/cf_{step:03d}",
                [("2t", Path(f"cf_2t_{step:03d}.om"))],
            )
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 3
        assert [f.valid_time for f in forecasts] == [_vt(12, 0), _vt(12, 6), _vt(12, 12)]

    def test_replace_on_duplicate(self, store):
        run = make_run(store)
        vt = _vt(12, 0)
        store.register_forecasts(
            run, vt, MemberType.CF, "https://old",
            [("2t", Path("old.om"))],
        )
        store.register_forecasts(
            run, vt, MemberType.CF, "https://new",
            [("2t", Path("new.om"))],
        )
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 1
        assert forecasts[0].file_path == Path("new.om")

    def test_no_match_returns_empty(self, store):
        run = make_run(store)
        assert store.get_forecasts(run, "msl") == []

    def test_filters_by_param(self, store):
        """get_forecasts returns only the requested param, not all."""
        run = make_run(store)
        store.register_forecasts(
            run, _vt(12, 0), MemberType.CF, "https://test/cf_000",
            [("2t", Path("2t_000_cf.om")), ("2d", Path("2d_000_cf.om"))],
        )
        assert len(store.get_forecasts(run, "2t")) == 1
        assert len(store.get_forecasts(run, "2d")) == 1
        assert len(store.get_forecasts(run, "tp")) == 0

    def test_returns_all_member_types(self, store):
        run = make_run(store)
        vt = _vt(12, 0)
        store.register_forecasts(
            run, vt, MemberType.CF, "https://test/cf_000",
            [("2t", Path("2t_000_cf.om"))],
        )
        store.register_forecasts(
            run, vt, MemberType.PF, "https://test/pf_000",
            [("2t", Path("2t_000_pf.om"))],
        )
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 2
        mts = {f.member_type for f in forecasts}
        assert mts == {MemberType.CF, MemberType.PF}

    def test_ordered_by_valid_time(self, store):
        run = make_run(store)
        for step in [12, 0, 6]:
            store.register_forecasts(
                run, _vt(12, step), MemberType.CF, f"https://test/cf_{step:03d}",
                [("2t", Path(f"2t_{step:03d}_cf.om"))],
            )
        forecasts = store.get_forecasts(run, "2t")
        assert [f.valid_time for f in forecasts] == [_vt(12, 0), _vt(12, 6), _vt(12, 12)]


class TestGetForecastsMultiplexed:
    """``get_forecasts`` is variadic over both arguments: pass a single
    run or a list, a single param or a list. Reader's hot path passes
    everything at once so a whole stream's SQL collapses to one query."""

    def test_list_of_params_returns_union(self, store):
        run = make_run(store)
        store.register_forecasts(
            run, _vt(12, 0), MemberType.CF, "https://test/cf_000",
            [("2t", Path("2t_000_cf.om")), ("2d", Path("2d_000_cf.om")),
             ("tp", Path("tp_000_cf.om"))],
        )
        forecasts = store.get_forecasts(run, ["2t", "2d"])
        params = sorted(f.param for f in forecasts)
        assert params == ["2d", "2t"]

    def test_list_of_runs_returns_union(self, store):
        run_a = store.create_run("aifs", datetime(2026, 4, 10, 0))
        run_b = store.create_run("aifs", datetime(2026, 4, 10, 12))
        store.register_forecasts(run_a, _vt(0, 0), MemberType.CF,
                                 "https://a", [("2t", Path("a.om"))])
        store.register_forecasts(run_b, _vt(12, 0), MemberType.CF,
                                 "https://b", [("2t", Path("b.om"))])
        forecasts = store.get_forecasts([run_a, run_b], "2t")
        assert {f.file_path for f in forecasts} == {Path("a.om"), Path("b.om")}

    def test_returned_run_attr_matches_each_row(self, store):
        """The reader keys traces by run id, so each ForecastFile's
        ``run`` attribute must come back as the actual Run instance
        the caller passed in, not a synthetic from the row's columns."""
        run_a = store.create_run("aifs", datetime(2026, 4, 10, 0))
        run_b = store.create_run("aifs", datetime(2026, 4, 10, 12))
        store.register_forecasts(run_a, _vt(0, 0), MemberType.CF,
                                 "https://a", [("2t", Path("a.om"))])
        store.register_forecasts(run_b, _vt(12, 0), MemberType.CF,
                                 "https://b", [("2t", Path("b.om"))])
        by_path = {f.file_path: f for f in
                   store.get_forecasts([run_a, run_b], "2t")}
        assert by_path[Path("a.om")].run is run_a
        assert by_path[Path("b.om")].run is run_b

    def test_full_cross_product_in_one_call(self, store):
        """Two runs × two params returns four rows in one query."""
        run_a = store.create_run("aifs", datetime(2026, 4, 10, 0))
        run_b = store.create_run("aifs", datetime(2026, 4, 10, 12))
        for run, hour in [(run_a, 0), (run_b, 12)]:
            store.register_forecasts(
                run, _vt(hour, 0), MemberType.CF, f"https://r/{hour}",
                [("2t", Path(f"2t_{hour}.om")), ("2d", Path(f"2d_{hour}.om"))],
            )
        forecasts = store.get_forecasts([run_a, run_b], ["2t", "2d"])
        assert len(forecasts) == 4

    def test_empty_params_returns_empty(self, store):
        run = make_run(store)
        store.register_forecasts(
            run, _vt(12, 0), MemberType.CF, "https://x",
            [("2t", Path("x.om"))],
        )
        assert store.get_forecasts(run, []) == []

    def test_empty_runs_returns_empty(self, store):
        assert store.get_forecasts([], "2t") == []

    def test_single_run_single_param_unchanged_api(self, store):
        """The existing callsite shape -- one Run, one string -- still
        works without wrapping. This is the regression guard for the
        many callers in cli.py and tests."""
        run = make_run(store)
        store.register_forecasts(
            run, _vt(12, 0), MemberType.CF, "https://x",
            [("2t", Path("x.om"))],
        )
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 1 and forecasts[0].run is run


class TestAifsMigration:
    """Opening a store with old aifs-ens/aifs-single model names renames them to aifs."""

    def test_migrates_runs(self, tmp_path):
        # Pre-populate with old schema (no migration yet)
        db_path = tmp_path / "test.db"
        import sqlite3
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE runs (model TEXT, init_time TEXT, PRIMARY KEY (model, init_time))")
        conn.execute("CREATE TABLE forecasts (model TEXT, init_time TEXT, step INTEGER, member_type TEXT, param TEXT, file_path TEXT, source_url TEXT, created_at TEXT, PRIMARY KEY (model, init_time, step, member_type, param))")
        conn.execute("INSERT INTO runs VALUES ('aifs-ens', '2026-04-10T12:00:00')")
        conn.execute("INSERT INTO runs VALUES ('aifs-single', '2026-04-10T12:00:00')")
        conn.execute("INSERT INTO runs VALUES ('ifs', '2026-04-10T12:00:00')")
        conn.commit()
        conn.close()

        store = Store(db_path, tmp_path / "gribs")
        runs = store.list_runs()
        models = {r.model for r in runs}
        assert models == {"aifs", "ifs"}
        assert len(runs) == 2  # two old runs merged into one aifs
        store.close()

    def test_migrates_forecasts(self, tmp_path):
        db_path = tmp_path / "test.db"
        import sqlite3
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE runs (model TEXT, init_time TEXT, PRIMARY KEY (model, init_time))")
        conn.execute("CREATE TABLE forecasts (model TEXT, init_time TEXT, step INTEGER, member_type TEXT, param TEXT, file_path TEXT, source_url TEXT, created_at TEXT, PRIMARY KEY (model, init_time, step, member_type, param))")
        conn.execute("INSERT INTO runs VALUES ('aifs-ens', '2026-04-10T12:00:00')")
        conn.execute("INSERT INTO runs VALUES ('aifs-single', '2026-04-10T12:00:00')")
        conn.execute("INSERT INTO forecasts VALUES ('aifs-ens', '2026-04-10T12:00:00', 0, 'cf', '2t', 'cf_2t_000.om', 'http://x', '2026-04-10')")
        conn.execute("INSERT INTO forecasts VALUES ('aifs-single', '2026-04-10T12:00:00', 6, 'fc', '2t', 'fc_2t_000.om', 'http://y', '2026-04-10')")
        conn.commit()
        conn.close()

        store = Store(db_path, tmp_path / "gribs")
        runs = store.list_runs(model="aifs")
        assert len(runs) == 1
        run = runs[0]
        forecasts = store.get_forecasts(run, "2t")
        mts = {f.member_type for f in forecasts}
        assert mts == {MemberType.CF, MemberType.FC}
        # Migrated valid_times must use ISO format with T separator,
        # matching what the ingester produces via datetime.isoformat().
        # If they have space separators instead, the reader's expected
        # set (T-separated) will never match the DB rows.
        assert forecasts[0].valid_time == "2026-04-10T12:00:00"
        assert forecasts[1].valid_time == "2026-04-10T18:00:00"
        store.close()

    def test_idempotent(self, tmp_path):
        """Running migration twice doesn't fail or duplicate data."""
        db_path = tmp_path / "test.db"
        import sqlite3
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE runs (model TEXT, init_time TEXT, PRIMARY KEY (model, init_time))")
        conn.execute("CREATE TABLE forecasts (model TEXT, init_time TEXT, step INTEGER, member_type TEXT, param TEXT, file_path TEXT, source_url TEXT, created_at TEXT, PRIMARY KEY (model, init_time, step, member_type, param))")
        conn.execute("INSERT INTO runs VALUES ('aifs-ens', '2026-04-10T12:00:00')")
        conn.commit()
        conn.close()

        store = Store(db_path, tmp_path / "gribs")
        store.close()
        # Open again — migration runs a second time
        store = Store(db_path, tmp_path / "gribs")
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].model == "aifs"
        store.close()


class TestIsSourceRegistered:
    def test_false_before_registration(self, store):
        assert store.is_source_registered("https://example.com/ef_000") is False

    def test_true_after_registration(self, store):
        run = make_run(store)
        store.register_forecasts(
            run, _vt(12, 0), MemberType.EF, "https://example.com/ef_000",
            [("2t", Path("ef_2t_000.om"))],
        )
        assert store.is_source_registered("https://example.com/ef_000") is True

    def test_false_for_different_url(self, store):
        run = make_run(store)
        store.register_forecasts(
            run, _vt(12, 0), MemberType.EF, "https://example.com/ef_000",
            [("2t", Path("ef_2t_000.om"))],
        )
        assert store.is_source_registered("https://example.com/ef_006") is False



