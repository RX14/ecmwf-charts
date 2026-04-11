"""Integration tests for the ingester.

Uses a real Store (SQLite on tmp_path) with a mocked downloader.
Tests the full chain: submit job → worker downloads → store registration.
"""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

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


@pytest.fixture
def ingester(store):
    ing = Ingester(store, max_workers=2)
    ing.start()
    yield ing
    ing.stop()


def fake_download_step(http, ref, params, target):
    """Copy a real CCSDS fixture as if we downloaded it."""
    import shutil
    shutil.copy(FIXTURES / "cf_000_ccsds.grib2", target)


def _patch_download():
    """Patch only download_step — reencode and index run for real."""
    return patch("ecmwf_charts.ingester.download_step", side_effect=fake_download_step)


def _drain(ingester):
    """Wait for all queued jobs to finish."""
    ingester._queue.join()


class TestScanMessages:
    def test_cf_fixture(self):
        """CF fixture has 2 params (2d, 2t), 1 member each."""
        from ecmwf_charts.ingester import _scan_messages
        msgs = _scan_messages(FIXTURES / "cf_000.grib2")
        params = sorted(set(m.param for m in msgs))
        assert params == ["2d", "2t"]
        assert all(m.member == 0 for m in msgs)
        assert all(m.offset >= 0 for m in msgs)
        # Offsets should be distinct
        assert len(set(m.offset for m in msgs)) == len(msgs)

    def test_pf_fixture(self):
        """PF fixture has 2 params × 3 members = 6 messages."""
        from ecmwf_charts.ingester import _scan_messages
        msgs = _scan_messages(FIXTURES / "pf_000.grib2")
        params = sorted(set(m.param for m in msgs))
        assert params == ["2d", "2t"]
        members = sorted(set(m.member for m in msgs))
        assert members == [1, 2, 3]
        assert len(msgs) == 6  # 2 params × 3 members


class TestIngester:
    def test_downloads_and_registers(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with _patch_download():
            ingester.submit(make_job(run, step=24, params=["2t", "2d"]))
            _drain(ingester)

        files = store.get_grib_files(run, steps=[24])
        assert len(files) == 1
        assert files[0].step == 24
        assert files[0].member_type == MemberType.CF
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

        # Message offsets registered
        msgs = store.get_message_offsets(run, 24, MemberType.CF, "2t")
        assert len(msgs) == 1
        msgs = store.get_message_offsets(run, 24, MemberType.CF, "2d")
        assert len(msgs) == 1

    def test_file_path_convention(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with _patch_download():
            ingester.submit(make_job(run, step=6, member_type=MemberType.PF, params=["2t"]))
            _drain(ingester)

        files = store.get_grib_files(run, steps=[6])
        expected = store.grib_dir / "aifs-ens" / "2026-04-10-12z" / "pf_006.grib2"
        assert files[0].file_path == expected

    def test_tmp_file_cleaned_up(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with _patch_download():
            ingester.submit(make_job(run, step=0, params=["2t"]))
            _drain(ingester)

        files = store.get_grib_files(run, steps=[0])
        assert files[0].file_path.exists()
        assert not files[0].file_path.with_suffix(".tmp").exists()

    def test_multiple_jobs_processed(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with _patch_download():
            for step in [0, 6, 12]:
                for mt in [MemberType.CF, MemberType.PF]:
                    ingester.submit(make_job(run, step=step, member_type=mt, params=["2t"]))
            _drain(ingester)

        files = store.get_grib_files(run)
        assert len(files) == 6  # 3 steps × 2 types

    def test_failure_does_not_crash_worker(self, store, ingester):
        run = make_run()
        store.create_run(run)

        with patch("ecmwf_charts.ingester.download_step", side_effect=ConnectionError("down")), \
             patch("time.sleep"):
            ingester.submit(make_job(run, step=0, params=["2t"]))
            _drain(ingester)

        # Nothing registered, but worker survives for next job
        assert store.get_grib_files(run, steps=[0]) == []

        with _patch_download():
            ingester.submit(make_job(run, step=6, params=["2t"]))
            _drain(ingester)

        assert len(store.get_grib_files(run, steps=[6])) == 1

    def test_download_step_called_with_correct_args(self, store, ingester):
        run = make_run()
        store.create_run(run)

        mock_dl = MagicMock(side_effect=fake_download_step)
        with patch("ecmwf_charts.ingester.download_step", mock_dl):
            ingester.submit(make_job(run, step=24, params=["2t", "tp"]))
            _drain(ingester)

        call_args = mock_dl.call_args
        assert call_args.args[1] == FAKE_REF
        assert call_args.args[2] == ["2t", "tp"]
        # Target should be .tmp
        assert str(call_args.args[3]).endswith(".tmp")

    def test_retries_mid_stream_failure(self, store, ingester):
        """Mid-stream errors (ReadError) are retried, not passed to httpx-retries."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def fail_then_succeed(http, ref, params, target):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ReadError("peer closed connection")
            fake_download_step(http, ref, params, target)

        with patch("ecmwf_charts.ingester.download_step", side_effect=fail_then_succeed), \
             patch("time.sleep") as mock_sleep:
            ingester.submit(make_job(run, step=24, params=["2t"]))
            _drain(ingester)

        assert call_count == 2
        mock_sleep.assert_called_once_with(60)
        assert len(store.get_grib_files(run, steps=[24])) == 1

    def test_no_retry_on_connect_error(self, store, ingester):
        """ConnectError (already retried by httpx-retries) is not retried again."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def always_fail(http, ref, params, target):
            nonlocal call_count
            call_count += 1
            raise httpx.ConnectError("connection refused")

        with patch("ecmwf_charts.ingester.download_step", side_effect=always_fail):
            ingester.submit(make_job(run, step=0, params=["2t"]))
            _drain(ingester)

        assert call_count == 1
        assert store.get_grib_files(run, steps=[0]) == []

    def test_no_retry_on_http_status_error(self, store, ingester):
        """HTTPStatusError (already retried by httpx-retries) is not retried again."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def always_fail(http, ref, params, target):
            nonlocal call_count
            call_count += 1
            raise httpx.HTTPStatusError(
                "503", request=httpx.Request("GET", "http://x"), response=httpx.Response(503),
            )

        with patch("ecmwf_charts.ingester.download_step", side_effect=always_fail):
            ingester.submit(make_job(run, step=0, params=["2t"]))
            _drain(ingester)

        assert call_count == 1
        assert store.get_grib_files(run, steps=[0]) == []

    def test_retries_non_forcelist_http_error(self, store, ingester):
        """404 is not in the transport forcelist, so ingester retries it."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def fail_then_succeed(http, ref, params, target):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.HTTPStatusError(
                    "404", request=httpx.Request("GET", "http://x"), response=httpx.Response(404),
                )
            fake_download_step(http, ref, params, target)

        with patch("ecmwf_charts.ingester.download_step", side_effect=fail_then_succeed), \
             patch("time.sleep"):
            ingester.submit(make_job(run, step=24, params=["2t"]))
            _drain(ingester)

        assert call_count == 2
        assert len(store.get_grib_files(run, steps=[24])) == 1

    def test_retry_cleans_tmp_between_attempts(self, store, ingester):
        """Tmp file is cleaned up between retry attempts."""
        run = make_run()
        store.create_run(run)

        tmp_existed_on_retry = None
        call_count = 0
        def check_tmp_then_succeed(http, ref, params, target):
            nonlocal call_count, tmp_existed_on_retry
            call_count += 1
            if call_count == 1:
                target.write_bytes(b"partial data")
                raise httpx.ReadError("peer closed")
            tmp_existed_on_retry = target.exists()
            fake_download_step(http, ref, params, target)

        with patch("ecmwf_charts.ingester.download_step", side_effect=check_tmp_then_succeed), \
             patch("time.sleep"):
            ingester.submit(make_job(run, step=0, params=["2t"]))
            _drain(ingester)

        assert call_count == 2
        assert tmp_existed_on_retry is False

    def test_retry_exhaustion_raises(self, store, ingester):
        """After MAX_RETRIES mid-stream failures, the error propagates."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def always_fail(http, ref, params, target):
            nonlocal call_count
            call_count += 1
            raise httpx.ReadError("peer closed connection")

        with patch("ecmwf_charts.ingester.download_step", side_effect=always_fail), \
             patch("time.sleep"):
            ingester.submit(make_job(run, step=0, params=["2t"]))
            _drain(ingester)

        assert call_count == ingester.MAX_RETRIES
        assert store.get_grib_files(run, steps=[0]) == []

    def test_overwrites_partial_file_from_crashed_run(self, store, ingester):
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
            ingester.submit(make_job(run, step=0, params=["2t"]))
            _drain(ingester)

        assert target.exists()
        assert target.read_bytes() != b"partial garbage from a crash"

        files = store.get_grib_files(run, steps=[0])
        assert len(files) == 1
        assert files[0].file_path.exists()
