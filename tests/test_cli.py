"""Tests for the rebuild, validate, and migrate CLI commands.

Rebuild scans .om files on disk and registers them in the forecasts table.
Validate checks OM array shapes for consistency across steps.
Migrate converts existing GRIB data to OM format.
"""

import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from omfiles import OmFileWriter

from ecmwf_charts.cli import migrate, rebuild, validate
from ecmwf_charts.ingester import _scan_messages
from ecmwf_charts.store import MemberType, Run, Store

FIXTURES = Path(__file__).parent / "fixtures"
OM_FIXTURES = FIXTURES / "om"


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    yield s
    s.close()


def _write_om(path: Path, shape: tuple, sf: float = 20.0):
    """Write a small OM file with random data."""
    rng = np.random.default_rng(42)
    arr = rng.standard_normal(shape).astype(np.float32)
    writer = OmFileWriter(str(path))
    chunks = [min(8, s) for s in shape]
    child = writer.write_array(
        arr, chunks=chunks, scale_factor=sf, add_offset=0.0,
        compression="pfor_delta_2d", name="data",
    )
    writer.close(child)


def _seed_om_run(store, model="aifs-ens", init_time=datetime(2026, 4, 10, 12)):
    """Create OM files in the expected layout for rebuild to find."""
    run_dir = store.grib_dir / model / init_time.strftime("%Y-%m-%d-%Hz")
    run_dir.mkdir(parents=True)
    for step in [0, 6]:
        for mt in ["cf", "pf"]:
            n_members = 1 if mt == "cf" else 4
            for param in ["2t", "2d"]:
                path = run_dir / f"{param}_{step:03d}_{mt}.om"
                _write_om(path, (721, 1440, n_members))
    return Run(model=model, init_time=init_time)


def _seed_om_icon_d2(store, init_time=datetime(2026, 4, 13, 0)):
    """Create ICON-D2 style OM files (flat [n_cells, n_members])."""
    run_dir = store.grib_dir / "icon-d2" / init_time.strftime("%Y-%m-%d-%Hz")
    run_dir.mkdir(parents=True)
    for step in [0, 1]:
        path = run_dir / f"2t_{step:03d}_fc.om"
        _write_om(path, (542040, 1))
    return Run(model="icon-d2", init_time=init_time)


def _seed_grib_run(store, model="aifs-ens", init_time=datetime(2026, 4, 10, 12)):
    """Copy GRIB fixtures and register in grib_messages for migration testing."""
    run_dir = store.grib_dir / model / init_time.strftime("%Y-%m-%d-%Hz")
    run_dir.mkdir(parents=True)
    run = Run(model=model, init_time=init_time)
    store.create_run(run)
    for step in [0, 6]:
        for mt in ["cf", "pf"]:
            src = FIXTURES / f"{mt}_{step:03d}.grib2"
            dst = run_dir / f"{mt}_{step:03d}.grib2"
            shutil.copy(src, dst)
            messages = _scan_messages(dst)
            store.register_grib(run, step, MemberType(mt), dst, messages)
    return run


class TestRebuild:
    def test_registers_om_files(self, store):
        run = _seed_om_run(store)
        rebuild(store)
        # 2 steps × 2 member_types = 4 entries per param
        assert len(store.get_forecasts(run, "2t")) == 4
        assert len(store.get_forecasts(run, "2d")) == 4

    def test_extracts_step_and_member_type(self, store):
        run = _seed_om_run(store)
        rebuild(store)
        forecasts = store.get_forecasts(run, "2t")
        steps = sorted(set(f.step for f in forecasts))
        mts = sorted(set(f.member_type for f in forecasts), key=lambda m: m.value)
        assert steps == [0, 6]
        assert mts == [MemberType.CF, MemberType.PF]

    def test_icon_d2_style_filenames(self, store):
        run = _seed_om_icon_d2(store)
        rebuild(store)
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 2
        assert all(f.member_type == MemberType.FC for f in forecasts)
        assert {f.step for f in forecasts} == {0, 1}

    def test_both_styles_coexist(self, store):
        """A grib_dir with both ECMWF and ICON-D2 directories indexes both."""
        ecmwf_run = _seed_om_run(store)
        dwd_run = _seed_om_icon_d2(store)
        rebuild(store)
        assert len(store.get_forecasts(ecmwf_run, "2t")) == 4
        assert len(store.get_forecasts(dwd_run, "2t")) == 2

    def test_skips_unrecognised_files(self, store):
        run = _seed_om_run(store)
        # Add some junk
        run_dir = store.grib_dir / "aifs-ens" / "2026-04-10-12z"
        (run_dir / "README.txt").write_text("not om")
        (run_dir / "weird.om").write_text("bad name")
        rebuild(store)
        # Only valid OM files registered
        assert len(store.get_forecasts(run, "2t")) == 4


class TestValidate:
    def test_consistent_shapes_pass(self, store):
        _seed_om_run(store)
        rebuild(store)
        errors = validate(store)
        assert errors == []

    def test_detects_shape_mismatch(self, store):
        run = _seed_om_run(store)
        # Overwrite step 6 cf 2t with a different shape
        run_dir = store.grib_dir / "aifs-ens" / "2026-04-10-12z"
        _write_om(run_dir / "2t_006_cf.om", (721, 1440, 2))  # 2 members instead of 1
        rebuild(store)
        errors = validate(store)
        assert len(errors) > 0

    def test_icon_d2_run_all_steps_ok(self, store):
        _seed_om_icon_d2(store)
        rebuild(store)
        errors = validate(store)
        assert errors == []

    def test_groups_by_param_independently(self, store):
        """2t and 2d files are validated independently — a shape difference
        between params is not an error, only within the same param."""
        run_dir = store.grib_dir / "icon-d2" / "2026-04-13-00z"
        run_dir.mkdir(parents=True)
        # 2t: shape (100, 1), 2d: shape (200, 1) — different but both consistent
        for step in [0, 1]:
            _write_om(run_dir / f"2t_{step:03d}_fc.om", (100, 1))
            _write_om(run_dir / f"2d_{step:03d}_fc.om", (200, 1))
        rebuild(store)
        errors = validate(store)
        assert errors == []

    def test_detects_missing_file(self, store):
        _seed_om_run(store)
        rebuild(store)
        # Delete a file after registration
        run_dir = store.grib_dir / "aifs-ens" / "2026-04-10-12z"
        (run_dir / "2t_006_cf.om").unlink()
        errors = validate(store)
        assert any("missing" in e for e in errors)

    def test_fix_deletes_stale_rows(self, store):
        """validate(fix=True) removes forecasts rows whose files are missing."""
        run = _seed_om_run(store)
        rebuild(store)
        run_dir = store.grib_dir / "aifs-ens" / "2026-04-10-12z"
        (run_dir / "2t_006_cf.om").unlink()

        # Before fix: stale row exists
        forecasts = store.get_forecasts(run, "2t")
        assert any(f.step == 6 and f.member_type == MemberType.CF for f in forecasts)

        validate(store, fix=True)

        # After fix: stale row gone, others intact
        forecasts = store.get_forecasts(run, "2t")
        assert not any(f.step == 6 and f.member_type == MemberType.CF for f in forecasts)
        assert len(forecasts) == 3  # 2 steps × 2 mts - 1 deleted


class TestMigrate:
    def test_converts_gribs_to_om(self, store):
        run = _seed_grib_run(store)
        migrate(store)
        # OM forecasts registered for both params
        assert len(store.get_forecasts(run, "2t")) > 0
        assert len(store.get_forecasts(run, "2d")) > 0

    def test_deletes_grib_files(self, store):
        _seed_grib_run(store)
        run_dir = store.grib_dir / "aifs-ens" / "2026-04-10-12z"
        grib_files = list(run_dir.glob("*.grib2"))
        assert len(grib_files) > 0

        migrate(store)

        remaining = list(run_dir.glob("*.grib2"))
        assert remaining == []

    def test_om_files_created(self, store):
        _seed_grib_run(store)
        run_dir = store.grib_dir / "aifs-ens" / "2026-04-10-12z"

        migrate(store)

        om_files = list(run_dir.glob("*.om"))
        assert len(om_files) > 0
        # Should have files for both params × steps × member_types
        names = {f.name for f in om_files}
        assert "2t_000_cf.om" in names
        assert "2d_006_pf.om" in names

    def test_clears_grib_messages(self, store):
        _seed_grib_run(store)
        # Verify grib_messages has data before
        count = store._conn.execute("SELECT COUNT(*) FROM grib_messages").fetchone()[0]
        assert count > 0

        migrate(store)

        count = store._conn.execute("SELECT COUNT(*) FROM grib_messages").fetchone()[0]
        assert count == 0

    def test_noop_when_no_gribs(self, store):
        """Migrate on a fresh store with no GRIB data does nothing."""
        migrate(store)
        # No crash, no forecasts
        assert store.list_runs() == []
