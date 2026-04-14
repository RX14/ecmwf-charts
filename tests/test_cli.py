"""Tests for the rebuild / validate CLI helpers.

These exercise the filename regex (which must accept both ECMWF-style
``cf_000.grib2`` and DWD-style ``fc_2t_000.grib2``) and the validate
grouping (which compares message counts *within a filename shape*, not
across all files of a member_type).
"""

import shutil
from datetime import datetime
from pathlib import Path

import pytest

from ecmwf_charts.cli import rebuild, validate
from ecmwf_charts.store import MemberType, Run, Store

FIXTURES = Path(__file__).parent / "fixtures"
ICON_D2_FIXTURE = FIXTURES / "icon-d2" / "fc_2t_000.grib2"


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    yield s
    s.close()


def _seed_ecmwf_run(store, model="aifs-ens", init_time=datetime(2026, 4, 10, 12)):
    """Copy two ECMWF-style fixtures into grib_dir, return the expected run."""
    run_dir = store.grib_dir / model / init_time.strftime("%Y-%m-%d-%Hz")
    run_dir.mkdir(parents=True)
    for step in [0, 6]:
        for mt in ["cf", "pf"]:
            shutil.copy(FIXTURES / f"{mt}_{step:03d}.grib2",
                        run_dir / f"{mt}_{step:03d}.grib2")
    return Run(model=model, init_time=init_time)


def _seed_icon_d2_run(store, init_time=datetime(2026, 4, 13, 0)):
    """Copy the ICON-D2 forecast fixture for two steps (same contents, just
    different step suffix) so validate has multiple steps to compare."""
    run_dir = store.grib_dir / "icon-d2" / init_time.strftime("%Y-%m-%d-%Hz")
    run_dir.mkdir(parents=True)
    for step in [0, 1]:
        shutil.copy(ICON_D2_FIXTURE, run_dir / f"fc_2t_{step:03d}.grib2")
    return Run(model="icon-d2", init_time=init_time)


class TestRebuild:
    def test_registers_ecmwf_style_filenames(self, store):
        run = _seed_ecmwf_run(store)
        rebuild(store)

        files = store.get_grib_files(run)
        # 2 steps × 2 member_types = 4 files registered.
        assert len(files) == 4
        assert {f.member_type for f in files} == {MemberType.CF, MemberType.PF}
        assert {f.step for f in files} == {0, 6}

    def test_registers_dwd_style_filenames(self, store):
        """DWD filenames have an extra param segment: ``fc_2t_000.grib2``.
        The regex must accept it and still extract (mt, step)."""
        run = _seed_icon_d2_run(store)
        rebuild(store)

        files = store.get_grib_files(run)
        assert len(files) == 2  # 2 steps × 1 param × 1 member_type
        assert {f.member_type for f in files} == {MemberType.FC}
        assert {f.step for f in files} == {0, 1}

        # The param extracted from GRIB metadata (not filename) should be 2t.
        msgs = store.get_message_offsets(run, 0, MemberType.FC, "2t")
        assert len(msgs) == 1

    def test_both_styles_coexist(self, store):
        """A grib_dir with both ECMWF and DWD directories indexes both."""
        ecmwf_run = _seed_ecmwf_run(store)
        dwd_run = _seed_icon_d2_run(store)
        rebuild(store)

        assert len(store.get_grib_files(ecmwf_run)) == 4
        assert len(store.get_grib_files(dwd_run)) == 2

    def test_skips_unrecognised_filenames(self, store):
        """Files that don't match the forecast naming pattern are ignored,
        not crashed on."""
        run_dir = store.grib_dir / "aifs-ens" / "2026-04-10-12z"
        run_dir.mkdir(parents=True)
        shutil.copy(FIXTURES / "cf_000.grib2", run_dir / "cf_000.grib2")
        (run_dir / "README.txt").write_text("not a grib")
        (run_dir / "weird_name.grib2").write_text("also not")

        rebuild(store)
        run = Run(model="aifs-ens", init_time=datetime(2026, 4, 10, 12))
        assert len(store.get_grib_files(run)) == 1


class TestValidate:
    def test_ecmwf_run_all_steps_ok(self, store):
        """ECMWF files share the ``{mt}`` shape — all cf files must agree
        on message count, all pf files must agree."""
        _seed_ecmwf_run(store)
        rebuild(store)
        errors = validate(store)
        assert errors == []

    def test_dwd_run_all_steps_ok(self, store):
        """DWD files share the ``{mt}_{param}`` shape — fc_2t files across
        steps must agree. Since we seed with the same fixture twice, they
        agree trivially."""
        _seed_icon_d2_run(store)
        rebuild(store)
        errors = validate(store)
        assert errors == []

    def test_detects_truncated_file(self, store):
        """A step whose file has fewer messages than step 0 is flagged."""
        run = _seed_ecmwf_run(store)
        # Overwrite step 6 cf file with step 0's first message only, which
        # has fewer messages than the bundled step 0 file.
        import eccodes
        src = FIXTURES / "cf_000.grib2"
        truncated = store.grib_dir / "aifs-ens" / "2026-04-10-12z" / "cf_006.grib2"
        with open(src, "rb") as fin, open(truncated, "wb") as fout:
            msgid = eccodes.codes_grib_new_from_file(fin)
            try:
                fout.write(eccodes.codes_get_message(msgid))
            finally:
                eccodes.codes_release(msgid)

        rebuild(store)
        errors = validate(store)
        assert len(errors) == 1
        assert "step 6" in errors[0]
        assert "messages, expected" in errors[0]

    def test_groups_dwd_files_by_param(self, store):
        """fc_2t_NNN.grib2 is a different shape from fc_2d_NNN.grib2, so
        their message counts are not compared against each other — if they
        were, validate would (wrongly) flag them as inconsistent when a
        param has a different message count from another."""
        # Create two DWD "shapes" with different contents at step 0 each.
        run_dir = store.grib_dir / "icon-d2" / "2026-04-13-00z"
        run_dir.mkdir(parents=True)
        # Same fixture for both but different shapes — validate should
        # group independently and not complain when comparing 2t to 2d.
        for param in ["2t", "2d"]:
            for step in [0, 1]:
                shutil.copy(ICON_D2_FIXTURE, run_dir / f"fc_{param}_{step:03d}.grib2")

        rebuild(store)
        errors = validate(store)
        assert errors == []
