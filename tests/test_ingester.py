"""Integration tests for the ingester.

Uses a real Store (SQLite on tmp_path) with a mocked downloader.
Tests the full chain: submit job → worker downloads → store registration.
"""

import asyncio
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

import eccodes

from ecmwf_charts.downloader import GribRef
from ecmwf_charts.ingester import DownloadJob, Ingester, _reencode_grib
from ecmwf_charts.store import MemberType, Run, Store

FIXTURES = Path(__file__).parent / "fixtures"
FAKE_REF = GribRef("aifs-ens", "enfo", datetime(2026, 4, 10, 12), 24, "cf")


def make_run(model="aifs-ens", hour=12):
    return Run(model=model, init_time=datetime(2026, 4, 10, hour))


def make_job(run, step=24, member_type=MemberType.CF, params=None):
    return DownloadJob(
        run=run, step=step, member_type=member_type,
        params=params or ["2t", "2d"], ref=FAKE_REF,
    )


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    yield s
    s.close()


@pytest_asyncio.fixture
async def ingester(store):
    ing = Ingester(store, max_workers=2)
    await ing.start()
    yield ing
    await ing.stop()


async def fake_download_step(http, url, params, target):
    """Write fake grib data to the target path."""
    target.write_bytes(b"fake grib data")


def fake_reencode(src, dst):
    """Copy src to dst (skip real GRIB re-encoding in tests)."""
    dst.write_bytes(src.read_bytes())


def _patch_download():
    """Patch both download_step and _reencode_grib for tests."""
    return (
        patch("ecmwf_charts.ingester.download_step", side_effect=fake_download_step),
        patch("ecmwf_charts.ingester._reencode_grib", side_effect=fake_reencode),
    )


@pytest.mark.asyncio
class TestIngester:
    async def test_downloads_and_registers(self, store, ingester):
        run = make_run()
        store.create_run(run)

        p_dl, p_reencode = _patch_download()
        with p_dl, p_reencode:
            await ingester.submit(make_job(run, step=24, params=["2t", "2d"]))
            await ingester.queue.join()

        files = store.get_grib_files(run, steps=[24])
        assert len(files) == 1
        assert files[0].step == 24
        assert files[0].member_type == MemberType.CF
        assert files[0].params == ["2t", "2d"]
        assert files[0].file_path.exists()

    async def test_file_path_convention(self, store, ingester):
        run = make_run()
        store.create_run(run)

        p_dl, p_reencode = _patch_download()
        with p_dl, p_reencode:
            await ingester.submit(make_job(run, step=6, member_type=MemberType.PF, params=["2t"]))
            await ingester.queue.join()

        files = store.get_grib_files(run, steps=[6])
        expected = store.grib_dir / "aifs-ens" / "2026041012" / "pf_006.grib2"
        assert files[0].file_path == expected

    async def test_tmp_file_cleaned_up(self, store, ingester):
        run = make_run()
        store.create_run(run)

        p_dl, p_reencode = _patch_download()
        with p_dl, p_reencode:
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        files = store.get_grib_files(run, steps=[0])
        assert files[0].file_path.exists()
        assert not files[0].file_path.with_suffix(".tmp").exists()

    async def test_multiple_jobs_processed(self, store, ingester):
        run = make_run()
        store.create_run(run)

        p_dl, p_reencode = _patch_download()
        with p_dl, p_reencode:
            for step in [0, 6, 12]:
                for mt in [MemberType.CF, MemberType.PF]:
                    await ingester.submit(make_job(run, step=step, member_type=mt, params=["2t"]))
            await ingester.queue.join()

        files = store.get_grib_files(run)
        assert len(files) == 6  # 3 steps × 2 types

    async def test_failure_does_not_crash_worker(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with (
            patch("ecmwf_charts.ingester.download_step", side_effect=ConnectionError("down")),
            patch("ecmwf_charts.ingester._reencode_grib", side_effect=fake_reencode),
        ):
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        # Nothing registered, but worker survives for next job
        assert store.get_grib_files(run, steps=[0]) == []

        p_dl, p_reencode = _patch_download()
        with p_dl, p_reencode:
            await ingester.submit(make_job(run, step=6, params=["2t"]))
            await ingester.queue.join()

        assert len(store.get_grib_files(run, steps=[6])) == 1

    async def test_download_step_called_with_correct_args(self, store, ingester):
        run = make_run()
        store.create_run(run)

        mock_dl = AsyncMock(side_effect=fake_download_step)
        with (
            patch("ecmwf_charts.ingester.download_step", mock_dl),
            patch("ecmwf_charts.ingester._reencode_grib", side_effect=fake_reencode),
        ):
            await ingester.submit(make_job(run, step=24, params=["2t", "tp"]))
            await ingester.queue.join()

        call_args = mock_dl.call_args
        assert call_args.args[1] == FAKE_REF
        assert call_args.args[2] == ["2t", "tp"]
        # Target should be .tmp
        assert str(call_args.args[3]).endswith(".tmp")

    async def test_overwrites_partial_file_from_crashed_run(self, store, ingester):
        """Simulate a crash: partial .grib2 on disk, no store record.
        Re-submitting the job should overwrite and register correctly."""
        run = make_run()
        store.create_run(run)

        target = store.grib_dir / "aifs-ens" / "2026041012" / "cf_000.grib2"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"partial garbage from a crash")
        assert target.exists()
        assert store.get_grib_files(run, steps=[0]) == []

        p_dl, p_reencode = _patch_download()
        with p_dl, p_reencode:
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        assert target.exists()
        assert target.read_bytes() != b"partial garbage from a crash"

        files = store.get_grib_files(run, steps=[0])
        assert len(files) == 1
        assert files[0].file_path.exists()


class TestReencodeGrib:
    """Test GRIB re-encoding using a CCSDS-packed fixture."""

    CCSDS_FIXTURE = FIXTURES / "cf_000_ccsds.grib2"

    def test_fixture_is_ccsds(self):
        """Verify the test fixture is actually CCSDS-encoded."""
        with open(self.CCSDS_FIXTURE, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            try:
                assert eccodes.codes_get(msgid, "packingType") == "grid_ccsds"
            finally:
                eccodes.codes_release(msgid)

    def test_converts_to_grid_simple(self, tmp_path):
        dst = tmp_path / "reencoded.grib2"

        # Verify source is NOT grid_simple (so the test is meaningful)
        with open(self.CCSDS_FIXTURE, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            assert eccodes.codes_get(msgid, "packingType") != "grid_simple"
            eccodes.codes_release(msgid)

        _reencode_grib(self.CCSDS_FIXTURE, dst)

        with open(dst, "rb") as f:
            while True:
                msgid = eccodes.codes_grib_new_from_file(f)
                if msgid is None:
                    break
                try:
                    assert eccodes.codes_get(msgid, "packingType") == "grid_simple"
                    assert eccodes.codes_get(msgid, "bitsPerValue") == 12
                finally:
                    eccodes.codes_release(msgid)

    def test_preserves_message_count(self, tmp_path):
        dst = tmp_path / "reencoded.grib2"

        def count_messages(path):
            n = 0
            with open(path, "rb") as f:
                while eccodes.codes_grib_new_from_file(f) is not None:
                    n += 1
            return n

        _reencode_grib(self.CCSDS_FIXTURE, dst)
        assert count_messages(dst) == count_messages(self.CCSDS_FIXTURE)

    def test_preserves_values(self, tmp_path):
        dst = tmp_path / "reencoded.grib2"
        _reencode_grib(self.CCSDS_FIXTURE, dst)

        with open(self.CCSDS_FIXTURE, "rb") as f:
            orig_msg = eccodes.codes_grib_new_from_file(f)
            orig_vals = eccodes.codes_get_values(orig_msg)
            eccodes.codes_release(orig_msg)

        with open(dst, "rb") as f:
            new_msg = eccodes.codes_grib_new_from_file(f)
            new_vals = eccodes.codes_get_values(new_msg)
            eccodes.codes_release(new_msg)

        import numpy as np
        np.testing.assert_allclose(orig_vals, new_vals, atol=0.1)
