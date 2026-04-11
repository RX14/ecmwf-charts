"""Integration tests for the ingester.

Uses a real Store (SQLite on tmp_path) with a mocked downloader.
Tests the full chain: submit job → worker downloads → store registration.
"""

import asyncio
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import pytest_asyncio

import eccodes

from ecmwf_charts.downloader import GribRef
from ecmwf_charts.ingester import DownloadJob, Ingester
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


async def fake_download_step(http, ref, params, target):
    """Copy a real CCSDS fixture as if we downloaded it."""
    import shutil
    shutil.copy(FIXTURES / "cf_000_ccsds.grib2", target)


def _patch_download():
    """Patch only download_step — reencode and index run for real."""
    return patch("ecmwf_charts.ingester.download_step", side_effect=fake_download_step)


@pytest.mark.asyncio
class TestIngester:
    async def test_downloads_and_registers(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with _patch_download():
            await ingester.submit(make_job(run, step=24, params=["2t", "2d"]))
            await ingester.queue.join()

        files = store.get_grib_files(run, steps=[24])
        assert len(files) == 1
        assert files[0].step == 24
        assert files[0].member_type == MemberType.CF
        assert files[0].params == ["2t", "2d"]
        assert files[0].file_path.exists()

        # Source fixture is CCSDS (not already grid_simple)
        with open(FIXTURES / "cf_000_ccsds.grib2", "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            assert eccodes.codes_get(msgid, "packingType") == "grid_ccsds"
            eccodes.codes_release(msgid)

        # Re-encoded to grid_simple
        with open(files[0].file_path, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            assert eccodes.codes_get(msgid, "packingType") == "grid_simple"
            eccodes.codes_release(msgid)

        # Index built alongside
        assert files[0].file_path.with_suffix(".gidx").exists()

    async def test_file_path_convention(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with _patch_download():
            await ingester.submit(make_job(run, step=6, member_type=MemberType.PF, params=["2t"]))
            await ingester.queue.join()

        files = store.get_grib_files(run, steps=[6])
        expected = store.grib_dir / "aifs-ens" / "2026-04-10-12z" / "pf_006.grib2"
        assert files[0].file_path == expected

    async def test_tmp_file_cleaned_up(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with _patch_download():
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        files = store.get_grib_files(run, steps=[0])
        assert files[0].file_path.exists()
        assert not files[0].file_path.with_suffix(".tmp").exists()

    async def test_multiple_jobs_processed(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with _patch_download():
            for step in [0, 6, 12]:
                for mt in [MemberType.CF, MemberType.PF]:
                    await ingester.submit(make_job(run, step=step, member_type=mt, params=["2t"]))
            await ingester.queue.join()

        files = store.get_grib_files(run)
        assert len(files) == 6  # 3 steps × 2 types

    async def test_failure_does_not_crash_worker(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with patch("ecmwf_charts.ingester.download_step", side_effect=ConnectionError("down")), \
             patch("asyncio.sleep", new_callable=AsyncMock):
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        # Nothing registered, but worker survives for next job
        assert store.get_grib_files(run, steps=[0]) == []

        with _patch_download():
            await ingester.submit(make_job(run, step=6, params=["2t"]))
            await ingester.queue.join()

        assert len(store.get_grib_files(run, steps=[6])) == 1

    async def test_download_step_called_with_correct_args(self, store, ingester):
        run = make_run()
        store.create_run(run)

        mock_dl = AsyncMock(side_effect=fake_download_step)
        with patch("ecmwf_charts.ingester.download_step", mock_dl):
            await ingester.submit(make_job(run, step=24, params=["2t", "tp"]))
            await ingester.queue.join()

        call_args = mock_dl.call_args
        assert call_args.args[1] == FAKE_REF
        assert call_args.args[2] == ["2t", "tp"]
        # Target should be .tmp
        assert str(call_args.args[3]).endswith(".tmp")

    async def test_retries_mid_stream_failure(self, store, ingester):
        """Mid-stream errors (ReadError) are retried, not passed to httpx-retries."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        async def fail_then_succeed(http, ref, params, target):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ReadError("peer closed connection")
            await fake_download_step(http, ref, params, target)

        with patch("ecmwf_charts.ingester.download_step", side_effect=fail_then_succeed), \
             patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            await ingester.submit(make_job(run, step=24, params=["2t"]))
            await ingester.queue.join()

        assert call_count == 2
        mock_sleep.assert_awaited_once_with(60)
        assert len(store.get_grib_files(run, steps=[24])) == 1

    async def test_no_retry_on_connect_error(self, store, ingester):
        """ConnectError (already retried by httpx-retries) is not retried again."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        async def always_fail(http, ref, params, target):
            nonlocal call_count
            call_count += 1
            raise httpx.ConnectError("connection refused")

        with patch("ecmwf_charts.ingester.download_step", side_effect=always_fail):
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        assert call_count == 1
        assert store.get_grib_files(run, steps=[0]) == []

    async def test_no_retry_on_http_status_error(self, store, ingester):
        """HTTPStatusError (already retried by httpx-retries) is not retried again."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        async def always_fail(http, ref, params, target):
            nonlocal call_count
            call_count += 1
            raise httpx.HTTPStatusError(
                "503", request=httpx.Request("GET", "http://x"), response=httpx.Response(503),
            )

        with patch("ecmwf_charts.ingester.download_step", side_effect=always_fail):
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        assert call_count == 1
        assert store.get_grib_files(run, steps=[0]) == []

    async def test_retry_cleans_tmp_between_attempts(self, store, ingester):
        """Tmp file is cleaned up between retry attempts."""
        run = make_run()
        store.create_run(run)

        tmp_existed_on_retry = None
        call_count = 0
        async def check_tmp_then_succeed(http, ref, params, target):
            nonlocal call_count, tmp_existed_on_retry
            call_count += 1
            if call_count == 1:
                target.write_bytes(b"partial data")
                raise httpx.ReadError("peer closed")
            tmp_existed_on_retry = target.exists()
            await fake_download_step(http, ref, params, target)

        with patch("ecmwf_charts.ingester.download_step", side_effect=check_tmp_then_succeed), \
             patch("asyncio.sleep", new_callable=AsyncMock):
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        assert call_count == 2
        assert tmp_existed_on_retry is False

    async def test_retry_exhaustion_raises(self, store, ingester):
        """After MAX_RETRIES mid-stream failures, the error propagates."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        async def always_fail(http, ref, params, target):
            nonlocal call_count
            call_count += 1
            raise httpx.ReadError("peer closed connection")

        with patch("ecmwf_charts.ingester.download_step", side_effect=always_fail), \
             patch("asyncio.sleep", new_callable=AsyncMock):
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        assert call_count == ingester.MAX_RETRIES
        assert store.get_grib_files(run, steps=[0]) == []

    async def test_overwrites_partial_file_from_crashed_run(self, store, ingester):
        """Simulate a crash: partial .grib2 on disk, no store record.
        Re-submitting the job should overwrite and register correctly."""
        run = make_run()
        store.create_run(run)

        target = store.grib_dir / "aifs-ens" / "2026-04-10-12z" / "cf_000.grib2"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"partial garbage from a crash")
        assert target.exists()
        assert store.get_grib_files(run, steps=[0]) == []

        with _patch_download():
            await ingester.submit(make_job(run, step=0, params=["2t"]))
            await ingester.queue.join()

        assert target.exists()
        assert target.read_bytes() != b"partial garbage from a crash"

        files = store.get_grib_files(run, steps=[0])
        assert len(files) == 1
        assert files[0].file_path.exists()