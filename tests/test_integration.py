"""End-to-end integration test.

Drives the scheduler, ingester, and a test Source through a full forecast
run with real threading, real SQLite, real asyncio — only HTTP and the
clock are substituted.  Verifies every layer calls the next correctly
and that no retry/sleep paths are exercised on the happy path.
"""

import asyncio
import bz2
import shutil
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from ecmwf_charts.ingester import Ingester
from ecmwf_charts.reader import Reader
from ecmwf_charts.products import ProductConfig
from ecmwf_charts.scheduler import Scheduler
from ecmwf_charts.dwd import DwdSource
from ecmwf_charts.source import RemoteFile
from ecmwf_charts.store import MemberType, Run, Store

FIXTURES = Path(__file__).parent / "fixtures"


class RecordingSource:
    """A real Source implementation (not a mock) that records every call
    and copies a grid_simple fixture on download."""

    def __init__(self, member_types, params=("2t", "2d")):
        self.member_types = member_types
        self.params = list(params)
        # No office reference needed — download() ignores http (copies a
        # fixture). Stand-in source for testing the ingester wiring.
        self.files_for_run_calls: list[tuple] = []
        self.download_calls: list[RemoteFile] = []

    def files_for_run(self, init_time, steps):
        self.files_for_run_calls.append((init_time, tuple(steps)))
        expected = frozenset(self.params)
        files = []
        for step in steps:
            for mt in self.member_types:
                files.append(RemoteFile(
                    url=f"http://fake/{mt}_{step:03d}.grib2",
                    relative_path=f"{mt}_{step:03d}.grib2",
                    step=step,
                    member_type=mt,
                    expected_params=expected,
                ))
        return files

    def download(self, file, target):
        self.download_calls.append(file)
        shutil.copy(FIXTURES / "cf_000.grib2", target)


def _make_config(source, steps=(0, 6)):
    return ProductConfig(
        name="test-model",
        model="test-model",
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
    sync_http = httpx.Client()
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
    run = store.list_runs(model="test-model", init_time=init_time)[0]
    # 2 steps × 2 member_types = 4 forecast entries per param
    forecasts_2t = store.get_forecasts(run, "2t")
    forecasts_2d = store.get_forecasts(run, "2d")
    assert len(forecasts_2t) == 4
    assert len(forecasts_2d) == 4

    # -- OM files on disk, GRIB files deleted --
    run_dir = store.data_dir / "test-model" / "2026-04-10-00z"
    for mt in ["cf", "pf"]:
        for step in [0, 6]:
            assert (run_dir / f"2t_{step:03d}_{mt}.om").exists()
            assert not (run_dir / f"{mt}_{step:03d}.grib2").exists()

    store.close()


@pytest.mark.asyncio
async def test_backburner_picks_up_initially_unavailable_file(tmp_path):
    """A file that returns 404 on the first chase pass is retried in the
    backburner sweep and eventually submitted."""
    init_time = datetime(2026, 4, 10, 0)
    now = datetime(2026, 4, 10, 8)

    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    sync_http = httpx.Client()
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

    run = store.list_runs(model="test-model", init_time=init_time)[0]
    forecasts = store.get_forecasts(run, "2t")
    assert len(forecasts) == 1
    assert forecasts[0].valid_time == init_time.isoformat()
    assert forecasts[0].member_type == MemberType.CF

    store.close()


# Pre-compress the ICON-D2 forecast fixture once per test module — the HTTP
# mock serves these bytes directly rather than re-compressing per request.
_ICON_D2_FIXTURE = FIXTURES / "icon-d2" / "fc_2t_000.grib2"
_ICON_D2_BZ2 = bz2.compress(_ICON_D2_FIXTURE.read_bytes())


def _make_icon_d2_config(office, steps=(0,), params=("2t",)):
    """A minimal ICON-D2 deterministic config — one step, one param by
    default to keep the integration test fast."""
    return ProductConfig(
        name="icon-d2-test",
        model="icon-d2",
        steps=list(steps),
        run_hours=[0, 3, 6, 9, 12, 15, 18, 21],
        earliest_release_minutes=43,
        initial_detect_interval_seconds=30,
        detect_interval_seconds=300,
        chase_file_timeout_seconds=180,
        source=DwdSource(
            office=office,
            endpoint="icon-d2", member_type="fc", params=list(params),
        ),
    )


@pytest.mark.asyncio
async def test_icon_d2_pipeline_end_to_end(tmp_path, mock_office):
    """Real DwdSource + real Scheduler + real Ingester + real Store + real
    Reader, with only HTTP and the clock substituted.

    Covers what the ECMWF integration test doesn't: bz2 download, WMO→DWD
    URL translation, unstructured-grid cell lookup, and the Reader's UUID
    check against the shipped grid files.
    """
    init_time = datetime(2026, 4, 13, 0)
    # 2h past init — comfortably past the 43m earliest release for ICON-D2.
    now = datetime(2026, 4, 13, 2)

    store = Store(tmp_path / "test.db", tmp_path / "gribs")

    http_requests: list[httpx.Request] = []

    def handler(request):
        http_requests.append(request)
        if request.method == "HEAD":
            return httpx.Response(200)
        # GET: serve the bz2-compressed ICON-D2 forecast fixture.
        return httpx.Response(200, content=_ICON_D2_BZ2)

    # DwdSource reads its http through the office it's constructed with; the
    # mock_office fixture provides one whose http is wired to the MockTransport.
    office = mock_office(handler=handler)
    config = _make_icon_d2_config(office, steps=(0,), params=("2t",))
    ingester = Ingester(store, max_workers=1)
    ingester.start()

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    scheduler = Scheduler(store, ingester, config, http=http, clock=lambda: now)
    stop = asyncio.Event()

    try:
        with patch("time.sleep") as mock_sleep, \
                patch("asyncio.wait_for", side_effect=asyncio.wait_for) as mock_wait_for:
            await scheduler._process_run(init_time, stop)
            ingester._queue.join()

        mock_sleep.assert_not_called()
        mock_wait_for.assert_not_called()
    finally:
        ingester.stop()
        await http.aclose()

    # -- HTTP: 1 HEAD detect + 1 HEAD chase + 1 GET download = 3 requests --
    methods = [r.method for r in http_requests]
    assert methods == ["HEAD", "HEAD", "GET"]
    # URL translation: WMO '2t' must become DWD 't_2m' in the upstream URL.
    get_url = str(http_requests[2].url)
    assert "/t_2m/" in get_url
    assert get_url.endswith("_2d_t_2m.grib2.bz2")

    # -- Store state: one OM file for 2t, GRIB deleted --
    run = store.list_runs(model="icon-d2", init_time=init_time)[0]
    forecasts = store.get_forecasts(run, "2t")
    assert len(forecasts) == 1
    assert forecasts[0].valid_time == init_time.isoformat()
    assert forecasts[0].member_type == MemberType.FC
    assert forecasts[0].file_path == (
        store.data_dir / "icon-d2" / "2026-04-13-00z" / "2t_000_fc.om"
    )
    assert not (store.data_dir / "icon-d2" / "2026-04-13-00z" / "fc_2t_000.grib2").exists()

    # -- Reader: extracts a plausible temperature for Berlin via the KDTree --
    reader = Reader(store)
    result = await reader.read("2t", 52.52, 13.40, runs=[run])
    assert len(result.traces) == 1
    trace = result.traces[0]
    assert trace.member_type == "fc"
    assert trace.valid_times == [init_time.isoformat()]
    # Surface temp in °C should be plausibly in a normal terrestrial range —
    # any out-of-range value would indicate a broken KDTree or wrong cell.
    assert -40 < trace.values[0] < 50

    store.close()
