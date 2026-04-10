"""Integration tests for the ingester.

Uses a real Store (SQLite on tmp_path) with a mocked ecmwf-opendata Client.
Tests the full chain: submit job → worker downloads → store registration.
"""

import asyncio
from datetime import datetime
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import pytest_asyncio

import eccodes

from ecmwf_charts.ingester import DownloadJob, Ingester, MAX_RETRIES, _reencode_grib
from ecmwf_charts.store import MemberType, Run, Store

FIXTURES = Path(__file__).parent / "fixtures"


def make_run(model="aifs-ens", hour=12):
    return Run(model=model, init_time=datetime(2026, 4, 10, hour))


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


def fake_retrieve(target, **kwargs):
    """Write a fake grib file to the target path."""
    Path(target).write_bytes(b"fake grib data")


def fake_reencode(src, dst):
    """Copy src to dst (skip real GRIB re-encoding in tests)."""
    dst.write_bytes(src.read_bytes())


def _patch_download():
    """Patch both Client and _reencode_grib for tests."""
    return (
        patch("ecmwf_charts.ingester.Client"),
        patch("ecmwf_charts.ingester._reencode_grib", side_effect=fake_reencode),
    )


@pytest.mark.asyncio
class TestIngester:
    async def test_downloads_and_registers(self, store, ingester):
        run = make_run()
        store.create_run(run)

        p_client, p_reencode = _patch_download()
        with p_client as MockClient, p_reencode:
            MockClient.return_value.retrieve.side_effect = (
                lambda **kw: fake_retrieve(**kw)
            )

            job = DownloadJob(
                run=run, step=24, member_type=MemberType.CF, params=["2t", "2d"],
            )
            await ingester.submit(job)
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

        p_client, p_reencode = _patch_download()
        with p_client as MockClient, p_reencode:
            MockClient.return_value.retrieve.side_effect = (
                lambda **kw: fake_retrieve(**kw)
            )

            job = DownloadJob(
                run=run, step=6, member_type=MemberType.PF, params=["2t"],
            )
            await ingester.submit(job)
            await ingester.queue.join()

        files = store.get_grib_files(run, steps=[6])
        expected = store.grib_dir / "aifs-ens" / "2026041012" / "pf_006.grib2"
        assert files[0].file_path == expected

    async def test_tmp_file_cleaned_up(self, store, ingester):
        run = make_run()
        store.create_run(run)

        p_client, p_reencode = _patch_download()
        with p_client as MockClient, p_reencode:
            MockClient.return_value.retrieve.side_effect = (
                lambda **kw: fake_retrieve(**kw)
            )

            await ingester.submit(DownloadJob(
                run=run, step=0, member_type=MemberType.CF, params=["2t"],
            ))
            await ingester.queue.join()

        files = store.get_grib_files(run, steps=[0])
        # Final file exists, .tmp does not
        assert files[0].file_path.exists()
        assert not files[0].file_path.with_suffix(".tmp").exists()

    async def test_multiple_jobs_processed(self, store, ingester):
        run = make_run()
        store.create_run(run)

        p_client, p_reencode = _patch_download()
        with p_client as MockClient, p_reencode:
            MockClient.return_value.retrieve.side_effect = (
                lambda **kw: fake_retrieve(**kw)
            )

            for step in [0, 6, 12]:
                for mt in [MemberType.CF, MemberType.PF]:
                    await ingester.submit(DownloadJob(
                        run=run, step=step, member_type=mt, params=["2t"],
                    ))
            await ingester.queue.join()

        files = store.get_grib_files(run)
        assert len(files) == 6  # 3 steps × 2 types

    async def test_retries_on_failure(self, store, ingester):
        run = make_run()
        store.create_run(run)

        call_count = 0

        def flaky_retrieve(**kw):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise ConnectionError("server hiccup")
            fake_retrieve(**kw)

        p_client, p_reencode = _patch_download()
        with p_client as MockClient, p_reencode:
            MockClient.return_value.retrieve.side_effect = flaky_retrieve

            await ingester.submit(DownloadJob(
                run=run, step=0, member_type=MemberType.CF, params=["2t"],
            ))
            await ingester.queue.join()

        # Should have succeeded after retries
        files = store.get_grib_files(run, steps=[0])
        assert len(files) == 1
        assert call_count == 3  # 2 failures + 1 success

    async def test_gives_up_after_max_retries(self, store, ingester):
        run = make_run()
        store.create_run(run)

        p_client, p_reencode = _patch_download()
        with p_client as MockClient, p_reencode:
            MockClient.return_value.retrieve.side_effect = ConnectionError("down")

            await ingester.submit(DownloadJob(
                run=run, step=0, member_type=MemberType.CF, params=["2t"],
            ))
            await ingester.queue.join()

        # Should have given up — nothing registered
        files = store.get_grib_files(run, steps=[0])
        assert len(files) == 0

    async def test_client_called_with_correct_args(self, store, ingester):
        run = make_run()
        store.create_run(run)

        p_client, p_reencode = _patch_download()
        with p_client as MockClient, p_reencode:
            mock_client = MockClient.return_value
            mock_client.retrieve.side_effect = lambda **kw: fake_retrieve(**kw)

            await ingester.submit(DownloadJob(
                run=run, step=24, member_type=MemberType.PF, params=["2t", "tp"],
            ))
            await ingester.queue.join()

        MockClient.assert_called_with(source="ecmwf", model="aifs-ens")
        call_kwargs = mock_client.retrieve.call_args.kwargs
        assert call_kwargs["step"] == 24
        assert call_kwargs["type"] == "pf"
        assert call_kwargs["param"] == ["2t", "tp"]
        assert call_kwargs["time"] == 12
        # Download target should be .tmp
        assert call_kwargs["target"].endswith(".tmp")


    async def test_overwrites_partial_file_from_crashed_run(self, store, ingester):
        """Simulate a crash: partial .grib2 on disk, no store record.
        Re-submitting the job should overwrite and register correctly."""
        run = make_run()
        store.create_run(run)

        # Simulate partial file left by a crash
        target = (
            store.grib_dir / "aifs-ens" / "2026041012" / "cf_000.grib2"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"partial garbage from a crash")
        assert target.exists()

        # No store record — step looks undownloaded
        assert store.get_grib_files(run, steps=[0]) == []

        p_client, p_reencode = _patch_download()
        with p_client as MockClient, p_reencode:
            MockClient.return_value.retrieve.side_effect = (
                lambda **kw: fake_retrieve(**kw)
            )

            await ingester.submit(DownloadJob(
                run=run, step=0, member_type=MemberType.CF, params=["2t"],
            ))
            await ingester.queue.join()

        # File overwritten with valid data
        assert target.exists()
        assert target.read_bytes() != b"partial garbage from a crash"

        # Registered in store
        files = store.get_grib_files(run, steps=[0])
        assert len(files) == 1
        # File exists in store = ready to read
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
