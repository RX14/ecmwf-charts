"""Integration tests for the ingester.

Uses a real Store (SQLite on tmp_path) with a mocked Source.
Tests the full chain: submit job → worker calls source.download → scan → register.
"""

import shutil
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from ecmwf_charts.ingester import DownloadJob, Ingester
from ecmwf_charts.source import RemoteFile
from ecmwf_charts.store import MemberType, Run, Store

FIXTURES = Path(__file__).parent / "fixtures"


def make_run(model="aifs-ens", hour=12):
    return Run(model=model, init_time=datetime(2026, 4, 10, hour))


def make_file(step=24, member_type="cf"):
    return RemoteFile(
        url=f"http://fake/{member_type}_{step:03d}.grib2",
        relative_path=f"{member_type}_{step:03d}.grib2",
        step=step,
        member_type=member_type,
    )


def fake_source(side_effect=None):
    """Return a MagicMock source whose download copies a grid_simple fixture."""
    def default_download(http, file, target):
        shutil.copy(FIXTURES / "cf_000.grib2", target)

    source = MagicMock()
    source.download.side_effect = side_effect or default_download
    return source


def make_job(run, step=24, member_type="cf", source=None):
    return DownloadJob(
        run=run,
        file=make_file(step, member_type),
        source=source or fake_source(),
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

        ingester.submit(make_job(run, step=24))
        _drain(ingester)

        files = store.get_grib_files(run, steps=[24])
        assert len(files) == 1
        assert files[0].step == 24
        assert files[0].member_type == MemberType.CF
        assert files[0].file_path.exists()

        # Message offsets registered
        msgs = store.get_message_offsets(run, 24, MemberType.CF, "2t")
        assert len(msgs) == 1
        msgs = store.get_message_offsets(run, 24, MemberType.CF, "2d")
        assert len(msgs) == 1

    def test_file_path_convention(self, store, ingester):
        run = make_run()
        store.create_run(run)

        ingester.submit(make_job(run, step=6, member_type="pf"))
        _drain(ingester)

        files = store.get_grib_files(run, steps=[6])
        expected = store.grib_dir / "aifs-ens" / "2026-04-10-12z" / "pf_006.grib2"
        assert files[0].file_path == expected

    def test_skips_already_registered_file(self, store, ingester):
        """If the target file_path is already registered in the store, the
        ingester must NOT call source.download. This is the dedupe point:
        the scheduler submits optimistically and the ingester is the
        source-of-truth gate at the write boundary."""
        run = make_run()
        store.create_run(run)

        # Pre-register the target file
        target = store.grib_dir / "aifs-ens" / "2026-04-10-12z" / "cf_024.grib2"
        from ecmwf_charts.store import GribMessage
        store.register_grib(
            run, 24, MemberType.CF, target,
            [GribMessage(param="2t", member=0, offset=0)],
        )

        source = fake_source()
        ingester.submit(make_job(run, step=24, source=source))
        _drain(ingester)

        # source.download should never be called for already-registered files
        source.download.assert_not_called()

    def test_unregistered_file_proceeds_normally(self, store, ingester):
        """Sanity: when the target isn't registered, the ingester proceeds
        to download (companion to test_skips_already_registered_file)."""
        run = make_run()
        store.create_run(run)

        source = fake_source()
        ingester.submit(make_job(run, step=24, source=source))
        _drain(ingester)

        source.download.assert_called_once()
        assert len(store.get_grib_files(run, steps=[24])) == 1

    def test_source_called_with_correct_target(self, store, ingester):
        run = make_run()
        store.create_run(run)

        source = fake_source()
        ingester.submit(make_job(run, step=24, source=source))
        _drain(ingester)

        call_args = source.download.call_args
        http_arg, file_arg, target_arg = call_args.args
        assert file_arg.step == 24
        assert file_arg.member_type == "cf"
        expected = store.grib_dir / "aifs-ens" / "2026-04-10-12z" / "cf_024.grib2"
        assert target_arg == expected

    def test_multiple_jobs_processed(self, store, ingester):
        run = make_run()
        store.create_run(run)

        for step in [0, 6, 12]:
            for mt in ["cf", "pf"]:
                ingester.submit(make_job(run, step=step, member_type=mt))
        _drain(ingester)

        files = store.get_grib_files(run)
        assert len(files) == 6  # 3 steps × 2 types

    def test_failure_does_not_crash_worker(self, store, ingester):
        run = make_run()
        store.create_run(run)

        fail_source = MagicMock()
        fail_source.download.side_effect = ConnectionError("down")

        with patch("time.sleep"):
            ingester.submit(make_job(run, step=0, source=fail_source))
            _drain(ingester)

        # Nothing registered, but worker survives for next job
        assert store.get_grib_files(run, steps=[0]) == []

        ingester.submit(make_job(run, step=6))
        _drain(ingester)

        assert len(store.get_grib_files(run, steps=[6])) == 1

    def test_retries_mid_stream_failure(self, store, ingester):
        """Mid-stream errors (ReadError) are retried, not passed to httpx-retries."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def fail_then_succeed(http, file, target):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ReadError("peer closed connection")
            shutil.copy(FIXTURES / "cf_000.grib2", target)

        source = MagicMock()
        source.download.side_effect = fail_then_succeed

        with patch("time.sleep") as mock_sleep:
            ingester.submit(make_job(run, step=24, source=source))
            _drain(ingester)

        assert call_count == 2
        mock_sleep.assert_called_once_with(60)
        assert len(store.get_grib_files(run, steps=[24])) == 1

    def test_no_retry_on_connect_error(self, store, ingester):
        """ConnectError (already retried by httpx-retries) is not retried again."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def always_fail(http, file, target):
            nonlocal call_count
            call_count += 1
            raise httpx.ConnectError("connection refused")

        source = MagicMock()
        source.download.side_effect = always_fail

        ingester.submit(make_job(run, step=0, source=source))
        _drain(ingester)

        assert call_count == 1
        assert store.get_grib_files(run, steps=[0]) == []

    def test_no_retry_on_http_status_error(self, store, ingester):
        """HTTPStatusError in forcelist (already retried by httpx-retries) is not retried again."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def always_fail(http, file, target):
            nonlocal call_count
            call_count += 1
            raise httpx.HTTPStatusError(
                "503", request=httpx.Request("GET", "http://x"), response=httpx.Response(503),
            )

        source = MagicMock()
        source.download.side_effect = always_fail

        ingester.submit(make_job(run, step=0, source=source))
        _drain(ingester)

        assert call_count == 1
        assert store.get_grib_files(run, steps=[0]) == []

    def test_retries_non_forcelist_http_error(self, store, ingester):
        """404 is not in the transport forcelist, so ingester retries it."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def fail_then_succeed(http, file, target):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.HTTPStatusError(
                    "404", request=httpx.Request("GET", "http://x"), response=httpx.Response(404),
                )
            shutil.copy(FIXTURES / "cf_000.grib2", target)

        source = MagicMock()
        source.download.side_effect = fail_then_succeed

        with patch("time.sleep"):
            ingester.submit(make_job(run, step=24, source=source))
            _drain(ingester)

        assert call_count == 2
        assert len(store.get_grib_files(run, steps=[24])) == 1

    def test_retry_exhaustion_raises(self, store, ingester):
        """After MAX_RETRIES mid-stream failures, the error propagates."""
        run = make_run()
        store.create_run(run)

        call_count = 0
        def always_fail(http, file, target):
            nonlocal call_count
            call_count += 1
            raise httpx.ReadError("peer closed connection")

        source = MagicMock()
        source.download.side_effect = always_fail

        with patch("time.sleep"):
            ingester.submit(make_job(run, step=0, source=source))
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

        ingester.submit(make_job(run, step=0))
        _drain(ingester)

        assert target.exists()
        assert target.read_bytes() != b"partial garbage from a crash"

        files = store.get_grib_files(run, steps=[0])
        assert len(files) == 1
        assert files[0].file_path.exists()
