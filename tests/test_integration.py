"""End-to-end integration test.

Drives the scheduler, ingester, and a test Source through a full forecast
run with real threading, real SQLite, real asyncio — only HTTP and the
clock are substituted.  Verifies every layer calls the next correctly
and that no retry/sleep paths are exercised on the happy path.
"""

import asyncio
import shutil
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from ecmwf_charts.ingester import Ingester
from ecmwf_charts.scheduler import ProductConfig, Scheduler
from ecmwf_charts.source import RemoteFile
from ecmwf_charts.store import MemberType, Run, Store

FIXTURES = Path(__file__).parent / "fixtures"


class RecordingSource:
    """A real Source implementation (not a mock) that records every call
    and copies a grid_simple fixture on download."""

    def __init__(self, member_types):
        self.member_types = member_types
        self.files_for_run_calls: list[tuple] = []
        self.download_calls: list[RemoteFile] = []

    def files_for_run(self, init_time, steps):
        self.files_for_run_calls.append((init_time, tuple(steps)))
        files = []
        for step in steps:
            for mt in self.member_types:
                files.append(RemoteFile(
                    url=f"http://fake/{mt}_{step:03d}.grib2",
                    relative_path=f"{mt}_{step:03d}.grib2",
                    step=step,
                    member_type=mt,
                ))
        return files

    def download(self, http, file, target):
        self.download_calls.append(file)
        shutil.copy(FIXTURES / "cf_000.grib2", target)


def _make_config(source, steps=(0, 6)):
    return ProductConfig(
        name="test-model",
        model="test-model",
        params=["2t", "2d"],
        steps=list(steps),
        run_hours=[0, 12],
        earliest_release_minutes=300,  # 5h
        initial_detect_interval_seconds=300,
        detect_interval_seconds=300,
        chase_file_timeout_seconds=180,
        source=source,
    )


@pytest.mark.asyncio
async def test_full_pipeline_happy_path(tmp_path):
    """Scheduler → ingester → source → store, all on the happy path.

    Asserts real behavior end-to-end: files land on disk, messages land in
    the store, the source is called with the expected arguments, and no
    retry/sleep paths are exercised.
    """
    init_time = datetime(2026, 4, 10, 0)
    # 8h past init — comfortably past the 5h earliest release
    now = datetime(2026, 4, 10, 8)

    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    ingester = Ingester(store, max_workers=2)
    ingester.start()

    source = RecordingSource(member_types=["cf", "pf"])
    config = _make_config(source, steps=(0, 6))

    # Record HTTP requests; always respond 200 (no retries exercised)
    http_requests: list[httpx.Request] = []

    def handler(request):
        http_requests.append(request)
        return httpx.Response(200)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    scheduler = Scheduler(store, ingester, config, http=http, clock=lambda: now)
    stop = asyncio.Event()

    try:
        with patch("time.sleep") as mock_sleep, \
                patch("asyncio.wait_for", side_effect=asyncio.wait_for) as mock_wait_for:
            await scheduler._process_run(init_time, stop)
            # Wait for ingester worker threads to drain the queue
            ingester._queue.join()

        # No retry/sleep path should have been hit
        mock_sleep.assert_not_called()
        # asyncio.wait_for is only used for stop.wait() timeouts
        # (sleep_until, detect backoff, chase retry) — happy path hits none.
        mock_wait_for.assert_not_called()
    finally:
        ingester.stop()
        await http.aclose()

    # -- Source called with the right things --
    assert len(source.files_for_run_calls) == 1
    called_init, called_steps = source.files_for_run_calls[0]
    assert called_init == init_time
    assert called_steps == (0, 6)

    # 2 steps × 2 member_types = 4 downloads, each RemoteFile matches
    assert len(source.download_calls) == 4
    paths = sorted(f.relative_path for f in source.download_calls)
    assert paths == ["cf_000.grib2", "cf_006.grib2", "pf_000.grib2", "pf_006.grib2"]

    # -- HTTP: 1 HEAD for detect + 4 HEADs for chase = 5 total --
    assert len(http_requests) == 5
    assert all(r.method == "HEAD" for r in http_requests)

    # -- Store state --
    run = Run(model="test-model", init_time=init_time)
    files = store.get_grib_files(run)
    assert len(files) == 4

    # Scan recorded messages for each file (cf_000 fixture has 2t + 2d)
    msgs_cf = store.get_message_offsets(run, 0, MemberType.CF, "2t")
    assert len(msgs_cf) == 1
    msgs_pf = store.get_message_offsets(run, 6, MemberType.PF, "2d")
    assert len(msgs_pf) == 1

    # -- Files on disk in the expected layout --
    for mt in ["cf", "pf"]:
        for step in [0, 6]:
            assert (
                store.grib_dir / "test-model" / "2026-04-10-00z" / f"{mt}_{step:03d}.grib2"
            ).exists()

    store.close()


@pytest.mark.asyncio
async def test_backburner_picks_up_initially_unavailable_file(tmp_path):
    """A file that returns 404 on the first chase pass is retried in the
    backburner sweep and eventually submitted."""
    init_time = datetime(2026, 4, 10, 0)
    now = datetime(2026, 4, 10, 8)

    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    ingester = Ingester(store, max_workers=1)
    ingester.start()

    source = RecordingSource(member_types=["cf"])
    config = _make_config(source, steps=(0,))

    # pf URL doesn't exist (single member_type, but path contains "cf_").
    # Make cf_000 return 404 on the first HEAD, then 200 afterwards.
    state = {"cf_000_calls": 0}

    def handler(request):
        if request.url.path.endswith("cf_000.grib2"):
            state["cf_000_calls"] += 1
            if state["cf_000_calls"] == 1:
                return httpx.Response(404)
        return httpx.Response(200)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    scheduler = Scheduler(store, ingester, config, http=http, clock=lambda: now)
    # Make the backburner sweep's inter-pass wait return immediately
    orig_wait_for = asyncio.wait_for

    async def instant_wait_for(aw, timeout):
        # Consume the coroutine to avoid "never awaited" warnings
        aw.close()
        raise asyncio.TimeoutError
    stop = asyncio.Event()

    try:
        with patch("asyncio.wait_for", side_effect=instant_wait_for):
            await scheduler._process_run(init_time, stop)
            ingester._queue.join()
    finally:
        ingester.stop()
        await http.aclose()

    # The first HEAD (detect) + first chase HEAD (404) + backburner HEAD (200)
    assert state["cf_000_calls"] >= 3

    run = Run(model="test-model", init_time=init_time)
    files = store.get_grib_files(run)
    assert len(files) == 1
    assert files[0].step == 0
    assert files[0].member_type == MemberType.CF

    store.close()
