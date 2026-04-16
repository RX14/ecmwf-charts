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


class TestConvertToOm:
    """Unit tests for _convert_to_om: GRIB → OM file conversion."""

    def test_produces_one_om_per_param(self, tmp_path):
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(FIXTURES / "cf_000.grib2", tmp_path, "cf", 0)
        params = sorted(p for p, _ in result)
        assert params == ["2d", "2t"]
        assert all(path.exists() for _, path in result)

    def test_om_file_naming(self, tmp_path):
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(FIXTURES / "pf_006.grib2", tmp_path, "pf", 6)
        paths = {p: path.name for p, path in result}
        assert paths["2t"] == "2t_006_pf.om"
        assert paths["2d"] == "2d_006_pf.om"

    def test_regular_grid_produces_3d_array(self, tmp_path):
        """Regular-grid OM files should be [ny, nx, n_members]."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        result = _convert_to_om(FIXTURES / "pf_000.grib2", tmp_path, "pf", 0)
        om_path = next(path for p, path in result if p == "2t")
        reader = OmFileReader(str(om_path))
        # PF fixture: 3 members (1, 2, 3) → n_members = 4 (0 is NaN)
        assert reader.shape == (721, 1440, 4)
        reader.close()

    def test_unit_conversion_applied(self, tmp_path):
        """2t values should be in °C (converted from K), not raw Kelvin."""
        from ecmwf_charts.ingester import _convert_to_om
        from omfiles import OmFileReader
        import numpy as np
        result = _convert_to_om(FIXTURES / "cf_000.grib2", tmp_path, "cf", 0)
        om_path = next(path for p, path in result if p == "2t")
        reader = OmFileReader(str(om_path))
        # Read a single cell — should be in °C range, not Kelvin
        val = float(np.array(reader[0:1, 0:1, 0:1]).flatten()[0])
        reader.close()
        assert -50 < val < 60  # °C range, not 200-300 K range

    def test_skips_unknown_params(self, tmp_path):
        """Params not in PARAM_ENCODING are silently skipped."""
        from ecmwf_charts.ingester import _convert_to_om
        result = _convert_to_om(FIXTURES / "cf_000.grib2", tmp_path, "cf", 0)
        params = [p for p, _ in result]
        # Fixture only has 2d and 2t, both in PARAM_ENCODING
        assert "msl" not in params


class TestAssertGrid:
    """_assert_grid validates that GRIB grid params match hardcoded specs."""

    def test_known_regular_grid_passes(self):
        """The test fixtures use the 0.25° grid — should pass silently."""
        import eccodes
        from ecmwf_charts.ingester import _assert_grid
        with open(FIXTURES / "cf_000.grib2", "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            try:
                _assert_grid(msgid)  # should not raise
            finally:
                eccodes.codes_release(msgid)

    def test_unknown_grid_raises(self, tmp_path):
        """A GRIB with unexpected grid dimensions should raise."""
        import eccodes
        from ecmwf_charts.ingester import _assert_grid
        # Create a tiny GRIB with non-standard grid
        path = tmp_path / "weird.grib2"
        msgid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
        eccodes.codes_set(msgid, "Ni", 10)
        eccodes.codes_set(msgid, "Nj", 10)
        eccodes.codes_set_values(msgid, [0.0] * 100)
        with open(path, "wb") as f:
            eccodes.codes_write(msgid, f)
        eccodes.codes_release(msgid)

        with open(path, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            try:
                with pytest.raises(ValueError, match="Unknown grid"):
                    _assert_grid(msgid)
            finally:
                eccodes.codes_release(msgid)


class TestIngester:
    def test_downloads_and_registers(self, store, ingester):
        run = make_run()
        store.create_run(run)

        ingester.submit(make_job(run, step=24))
        _drain(ingester)

        # Both params from the fixture should be registered as OM forecasts
        forecasts_2t = store.get_forecasts(run, "2t")
        forecasts_2d = store.get_forecasts(run, "2d")
        assert len(forecasts_2t) == 1
        assert len(forecasts_2d) == 1
        assert forecasts_2t[0].step == 24
        assert forecasts_2t[0].member_type == MemberType.CF
        assert forecasts_2t[0].file_path.exists()

        # Source GRIB should be deleted after conversion
        grib_target = store.grib_dir / "aifs-ens" / "2026-04-10-12z" / "cf_024.grib2"
        assert not grib_target.exists()

    def test_file_path_convention(self, store, ingester):
        run = make_run()
        store.create_run(run)

        ingester.submit(make_job(run, step=6, member_type="pf"))
        _drain(ingester)

        forecasts = store.get_forecasts(run, "2t")
        run_dir = store.grib_dir / "aifs-ens" / "2026-04-10-12z"
        assert forecasts[0].file_path == run_dir / "2t_006_pf.om"

    def test_skips_already_registered_url(self, store, ingester):
        """If the source URL is already registered, the ingester must NOT
        call source.download. Dedup is by URL, not file path."""
        run = make_run()
        store.create_run(run)

        # Pre-register with the same URL the job will use
        url = "http://fake/cf_024.grib2"
        store.register_forecasts(
            run, 24, MemberType.CF, url,
            [("2t", Path("2t_024_cf.om"))],
        )

        source = fake_source()
        ingester.submit(make_job(run, step=24, source=source))
        _drain(ingester)

        source.download.assert_not_called()

    def test_unregistered_url_proceeds_normally(self, store, ingester):
        """Sanity: when the URL isn't registered, the ingester proceeds."""
        run = make_run()
        store.create_run(run)

        source = fake_source()
        ingester.submit(make_job(run, step=24, source=source))
        _drain(ingester)

        source.download.assert_called_once()
        assert len(store.get_forecasts(run, "2t")) == 1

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

        # 3 steps × 2 member types = 6 forecast entries per param
        assert len(store.get_forecasts(run, "2t")) == 6

    def test_failure_does_not_crash_worker(self, store, ingester):
        run = make_run()
        store.create_run(run)

        fail_source = MagicMock()
        fail_source.download.side_effect = ConnectionError("down")

        with patch("time.sleep"):
            ingester.submit(make_job(run, step=0, source=fail_source))
            _drain(ingester)

        # Nothing registered, but worker survives for next job
        assert store.get_forecasts(run, "2t") == []

        ingester.submit(make_job(run, step=6))
        _drain(ingester)

        assert len(store.get_forecasts(run, "2t")) == 1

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
        assert len(store.get_forecasts(run, "2t")) == 1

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
        assert store.get_forecasts(run, "2t") == []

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
        assert store.get_forecasts(run, "2t") == []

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
        assert len(store.get_forecasts(run, "2t")) == 1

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
        assert store.get_forecasts(run, "2t") == []

    def test_overwrites_partial_file_from_crashed_run(self, store, ingester):
        """Simulate a crash: partial .grib2 on disk, no store record.
        Re-submitting the job should overwrite, convert, and register."""
        run = make_run()
        store.create_run(run)

        target = store.grib_dir / "aifs-ens" / "2026-04-10-12z" / "cf_000.grib2"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"partial garbage from a crash")
        assert target.exists()
        assert store.get_forecasts(run, "2t") == []

        ingester.submit(make_job(run, step=0))
        _drain(ingester)

        # GRIB deleted after conversion, OM files exist
        assert not target.exists()
        forecasts = store.get_forecasts(run, "2t")
        assert len(forecasts) == 1
        assert forecasts[0].file_path.exists()
