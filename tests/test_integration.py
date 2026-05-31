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
from ecmwf_charts.dwd import DWDSource, DWDV1Source
from ecmwf_charts.source import RemoteFile
from ecmwf_charts.store import MemberType, Run, Store

FIXTURES = Path(__file__).parent / "fixtures"


class RecordingSource:
    """A real Source implementation (not a mock) that records every call
    and copies a grid_simple fixture on download."""

    def __init__(self, member_types, params=("2t", "2d")):
        self.member_types = member_types
        # Pass-through storage policy: the test source declares the same
        # mts on URL and storage sides (no ef/cf split here -- that's
        # CMC-specific). The ingester reads this off the source to drive
        # the per-bucket filter in _convert_to_om.
        self.stored_member_types = list(member_types)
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
                url = f"http://fake/{mt}_{step:03d}.grib2"
                files.append(RemoteFile(
                    url=url,
                    relative_path=f"{mt}_{step:03d}.grib2",
                    member_type=mt,
                    dedup_key=url,
                    expected_params=expected,
                    expected_outputs=frozenset(
                        (mt, p, step) for p in self.params
                    ),
                ))
        return files

    def download(self, file, target):
        self.download_calls.append(file)
        # The ingester now reads step from each GRIB message, so the
        # fixture must match the file's step or registered valid_times
        # will collapse onto step 0. Pick by relative_path; if no
        # matching fixture exists, the FileNotFoundError surfaces as a
        # signal to add the fixture rather than fall back silently.
        shutil.copy(FIXTURES / file.relative_path, target)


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


@pytest.mark.asyncio
async def test_icon_d2_pipeline_end_to_end(tmp_path, mock_office):
    """Real DWDSource + real DWDEventSource + real Ingester + real Store +
    real Reader, with only HTTP substituted. Exercises the alda.log
    reactive path that prod actually uses: an event source emits a
    LogEvent for our path, the office's dispatcher matches it via
    DWDSource.path_to_remote_file and submits a DownloadJob.

    Covers what the ECMWF integration test doesn't: bz2 download, WMO/DWD
    URL translation, unstructured-grid cell lookup, and the Reader's
    UUID check against the shipped grid files.
    """
    from ecmwf_charts.dwd.events import DWDEventSource
    from ecmwf_charts.dwd.office import DWDProduct, _DWDOffice

    init_time = datetime(2026, 4, 13, 0)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")

    # The alda.log line for the file we want to ingest. Path mirrors
    # exactly what DWDSource.files_for_run would produce for this
    # (init_time, step, param) tuple -- the round-trip invariant means
    # path_to_remote_file recovers the same RemoteFile.
    target_path = (
        "nwp/icon-d2/grib/00/t_2m/"
        "icon-d2_germany_icosahedral_single-level_2026041300_000_2d_t_2m.grib2.bz2"
    )
    alda_log_body = f"1000|123|{target_path}\n".encode()

    http_requests: list[httpx.Request] = []

    def handler(request):
        http_requests.append(request)
        path = request.url.path
        if path == "/weather/alda.log":
            return httpx.Response(200, content=alda_log_body)
        if path == "/weather/alda.log.1":
            return httpx.Response(200, content=b"")
        if path.endswith(".grib2.bz2"):
            return httpx.Response(200, content=_ICON_D2_BZ2)
        return httpx.Response(404)

    # Sync client for the DWDSource's downloads (called from Ingester
    # worker threads via _fetch_bz2 -> office.http).
    office = mock_office(handler=handler)
    source = DWDSource(
        office=office, endpoint="icon-d2", member_type="fc", params=["2t"],
    )

    # Real _DWDOffice instance with a single hand-built product. We drive
    # _dispatch_events directly rather than going through run() so the
    # test owns the async client + event source lifecycle.
    test_office = _DWDOffice()
    test_office.products = [DWDProduct(
        name="icon-d2-test",
        model="icon-d2",
        steps=[0],
        run_hours=[0],
        source=source,
    )]

    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    # Clock past the 6h window so the event source does not fetch
    # alda.log.1 at cold start; the empty alda.log.1 in the handler is
    # just a safety net.
    event_source = DWDEventSource(
        async_http, clock=lambda: datetime(2026, 4, 13, 12),
    )

    ingester = Ingester(store, max_workers=1)
    ingester.start()

    try:
        task = asyncio.create_task(
            test_office._dispatch_events(event_source, ingester, store),
        )
        # Wait for the file to be ingested. Poll the store rather than
        # sleeping a fixed time -- avoids flakiness across slow CI.
        for _ in range(200):
            await asyncio.sleep(0.01)
            runs = store.list_runs(model="icon-d2", init_time=init_time)
            if runs:
                forecasts = store.get_forecasts(runs[0], "2t")
                if forecasts:
                    break
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, BaseException):
            pass
        ingester._queue.join()
    finally:
        ingester.stop()
        await async_http.aclose()

    # -- HTTP: 1 GET alda.log + 1 GET .grib2.bz2 (no HEADs, no polling) --
    methods = [r.method for r in http_requests]
    paths = [r.url.path for r in http_requests]
    assert "HEAD" not in methods, f"expected no HEAD requests, got {methods}"
    assert "/weather/alda.log" in paths
    assert any(p.endswith(".grib2.bz2") for p in paths)
    # URL translation: WMO '2t' becomes DWD 't_2m' in the actual download URL.
    bz2_request = next(r for r in http_requests if str(r.url).endswith(".grib2.bz2"))
    bz2_url = str(bz2_request.url)
    assert "/t_2m/" in bz2_url
    assert bz2_url.endswith("_2d_t_2m.grib2.bz2")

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
    # Surface temp in C should be plausibly in a normal terrestrial range;
    # any out-of-range value would indicate a broken KDTree or wrong cell.
    assert -40 < trace.values[0] < 50

    store.close()


@pytest.mark.asyncio
async def test_dispatch_loop_skips_already_registered_urls(tmp_path, mock_office):
    """Cold-start backfill replays the entire day's alda.log, but the
    great majority of those paths are files we've already downloaded
    in earlier runs of the same process. The dispatch loop must skip
    already-registered URLs *before* submitting -- otherwise the Ingester
    queue fills with thousands of no-op jobs and workers serialise their
    way through them (visible in prod as a 15+ minute warm-up).

    Pre-register a URL, drive _dispatch_events with an event for that
    URL, verify the Ingester never sees the job.
    """
    from types import SimpleNamespace

    from ecmwf_charts.dwd.events import LogEvent
    from ecmwf_charts.dwd.office import DWDProduct, _DWDOffice

    init_time = datetime(2026, 4, 13, 0)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")

    office = mock_office()
    source = DWDSource(
        office=office, endpoint="icon-d2", member_type="fc", params=["2t"],
    )
    # Pre-populate: pretend "step 0" was already ingested earlier today.
    expected = source.files_for_run(init_time, [0])[0]
    run = store.create_run("icon-d2", init_time)
    store.register_forecasts(
        run, init_time.isoformat(), MemberType.FC,
        expected.url, [("2t", tmp_path / "previously_downloaded.om")],
    )

    test_office = _DWDOffice()
    test_office.products = [DWDProduct(
        name="icon-d2-test", model="icon-d2", steps=[0, 6], run_hours=[0],
        source=source,
    )]

    # Recording Ingester: a SimpleNamespace with the minimal surface
    # _dispatch_events touches (submit). Lets us assert which DownloadJobs
    # would have been submitted without spinning up real workers.
    submitted: list = []
    fake_ingester = SimpleNamespace(submit=submitted.append)

    # Stub event_source.events() to yield two LogEvents:
    #   - one whose path resolves to the already-registered URL (skip)
    #   - one whose path resolves to a NEW URL (submit)
    already_registered_path = expected.url.removeprefix(
        "https://opendata.dwd.de/weather/",
    )
    new_file = source.files_for_run(init_time, [6])[0]
    new_path = new_file.url.removeprefix("https://opendata.dwd.de/weather/")

    async def fake_events():
        yield LogEvent(epoch=1, size=1, path=already_registered_path)
        yield LogEvent(epoch=2, size=1, path=new_path)

    event_source = SimpleNamespace(events=fake_events)

    await test_office._dispatch_events(event_source, fake_ingester, store)

    # Exactly one submission: the new step-6 file. The pre-registered
    # step-0 must be silently skipped.
    assert len(submitted) == 1
    assert submitted[0].file.relative_path == new_file.relative_path

    store.close()


@pytest.mark.asyncio
async def test_dwd_dispatch_adds_analysis_slots_to_submitted_file(tmp_path, mock_office):
    """DWD's reactive dispatcher augments the matched file's expected_outputs
    with an ("an", param, 0) slot, so the worker copies the step-0 OM into
    the analysis dir. Mirrors the scheduler-side contract from
    ``test_chase_carries_analysis_slots_on_submitted_files``.
    """
    from types import SimpleNamespace
    from ecmwf_charts.dwd.events import LogEvent
    from ecmwf_charts.dwd.office import DWDProduct, _DWDOffice

    init_time = datetime(2026, 4, 13, 0)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")

    office = mock_office()
    source = DWDSource(
        office=office, endpoint="icon-d2", member_type="fc", params=["2t"],
    )

    test_office = _DWDOffice()
    test_office.products = [DWDProduct(
        name="icon-d2-test", model="icon-d2", steps=[0], run_hours=[0],
        source=source, analysis=True,
    )]

    submitted: list = []
    fake_ingester = SimpleNamespace(submit=submitted.append)

    file = source.files_for_run(init_time, [0])[0]
    path = file.url.removeprefix("https://opendata.dwd.de/weather/")

    async def fake_events():
        yield LogEvent(epoch=1, size=1, path=path)

    event_source = SimpleNamespace(events=fake_events)
    await test_office._dispatch_events(event_source, fake_ingester, store)

    assert len(submitted) == 1
    # analysis=True + step 0 → the file gains an "an" slot.
    assert ("an", "2t", 0) in submitted[0].file.expected_outputs

    store.close()


# -- Per-source: end-to-end analysis recording --
#
# Each source class implements a different download mechanism (DWD bz2,
# DWD v1 plain, MF Arome plain, MF Arpege step-ranges, ECMWF S3). The
# dispatch path that hands the ``analysis`` flag to the ingester differs too
# (alda.log for DWD, Scheduler for ECMWF/MF). A regression at any of
# those seams could leave analysis silently un-recorded for one model
# without affecting the others -- that's exactly what happened between
# 2026-05-16 and 2026-05-18 when the DWD alda.log dispatch landed without
# wiring analysis. Each test drives one source through its real dispatch
# path and asserts the analysis OM and 'an' row appear.


async def _poll_for_analysis(store, model, param, timeout_s=2.0):
    """Spin-wait until an analysis row for (model, param) appears, or
    raise after timeout. Avoids fixed sleeps in async ingester paths."""
    analysis_run = store.analysis_run(model)
    for _ in range(int(timeout_s / 0.01)):
        await asyncio.sleep(0.01)
        if store.get_forecasts(analysis_run, param):
            return analysis_run
    raise AssertionError(
        f"no analysis row for {model}/{param} after {timeout_s}s",
    )


@pytest.mark.asyncio
async def test_dwd_source_saves_analysis_end_to_end(tmp_path, mock_office):
    """DWDSource (icon-d2 et al.) -- alda.log dispatch path. The bug that
    motivated this test class went undetected for 53h because the dispatch
    silently skipped the analysis augmentation while everything else
    worked."""
    from ecmwf_charts.dwd.events import DWDEventSource
    from ecmwf_charts.dwd.office import DWDProduct, _DWDOffice

    init_time = datetime(2026, 4, 13, 0)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")

    target_path = (
        "nwp/icon-d2/grib/00/t_2m/"
        "icon-d2_germany_icosahedral_single-level_2026041300_000_2d_t_2m.grib2.bz2"
    )
    alda_log_body = f"1000|123|{target_path}\n".encode()

    def handler(request):
        path = request.url.path
        if path == "/weather/alda.log":
            return httpx.Response(200, content=alda_log_body)
        if path == "/weather/alda.log.1":
            return httpx.Response(200, content=b"")
        if path.endswith(".grib2.bz2"):
            return httpx.Response(200, content=_ICON_D2_BZ2)
        return httpx.Response(404)

    office = mock_office(handler=handler)
    source = DWDSource(
        office=office, endpoint="icon-d2", member_type="fc", params=["2t"],
    )
    test_office = _DWDOffice()
    test_office.products = [DWDProduct(
        name="icon-d2-test", model="icon-d2",
        steps=[0], run_hours=[0], source=source,
        analysis=True,
    )]

    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    event_source = DWDEventSource(
        async_http, clock=lambda: datetime(2026, 4, 13, 12),
    )
    ingester = Ingester(store, max_workers=1)
    ingester.start()

    try:
        task = asyncio.create_task(
            test_office._dispatch_events(event_source, ingester, store),
        )
        analysis_run = await _poll_for_analysis(store, "icon-d2", "2t")
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, BaseException):
            pass
        ingester._queue.join()
    finally:
        ingester.stop()
        await async_http.aclose()

    rows = store.get_forecasts(analysis_run, "2t")
    assert len(rows) == 1
    assert rows[0].valid_time == init_time.isoformat()
    assert rows[0].member_type == MemberType.AN
    assert rows[0].file_path.exists()
    assert rows[0].file_path == (
        store.data_dir / "icon-d2" / "analysis" / f"{init_time.isoformat()}_2t.om"
    )

    store.close()


@pytest.mark.asyncio
async def test_dwdv1_source_saves_analysis_end_to_end(tmp_path, mock_office):
    """DWDV1Source (icon-d2-ruc) -- same dispatch as DWDSource but distinct
    URL parsing and uncompressed downloads."""
    from ecmwf_charts.dwd.events import DWDEventSource
    from ecmwf_charts.dwd.office import DWDProduct, _DWDOffice

    init_time = datetime(2026, 4, 13, 0)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")

    target_path = "v1/m/icon-d2-ruc/p/T_2M/r/2026-04-13T00:00/s/PT000H00M.grib2"
    alda_log_body = f"1000|123|{target_path}\n".encode()
    grib_bytes = (FIXTURES / "icon-d2" / "fc_2t_000.grib2").read_bytes()

    def handler(request):
        path = request.url.path
        if path == "/weather/alda.log":
            return httpx.Response(200, content=alda_log_body)
        if path == "/weather/alda.log.1":
            return httpx.Response(200, content=b"")
        if path.endswith(".grib2"):
            return httpx.Response(200, content=grib_bytes)
        return httpx.Response(404)

    office = mock_office(handler=handler)
    source = DWDV1Source(
        office=office, endpoint="icon-d2-ruc", member_type="fc", params=["2t"],
    )
    test_office = _DWDOffice()
    test_office.products = [DWDProduct(
        name="icon-d2-ruc-test", model="icon-d2-ruc",
        steps=[0], run_hours=[0], source=source,
        analysis=True,
    )]

    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    event_source = DWDEventSource(
        async_http, clock=lambda: datetime(2026, 4, 13, 12),
    )
    ingester = Ingester(store, max_workers=1)
    ingester.start()

    try:
        task = asyncio.create_task(
            test_office._dispatch_events(event_source, ingester, store),
        )
        analysis_run = await _poll_for_analysis(store, "icon-d2-ruc", "2t")
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, BaseException):
            pass
        ingester._queue.join()
    finally:
        ingester.stop()
        await async_http.aclose()

    rows = store.get_forecasts(analysis_run, "2t")
    assert len(rows) == 1
    assert rows[0].valid_time == init_time.isoformat()
    assert rows[0].member_type == MemberType.AN

    store.close()


@pytest.mark.asyncio
async def test_meteofrance_arome_source_saves_analysis_end_to_end(tmp_path, mock_office):
    """MeteoFranceAromeSource -- Scheduler dispatch + plain httpx download."""
    from ecmwf_charts.meteofrance import MeteoFranceAromeSource

    init_time = datetime(2026, 4, 10, 0)
    now = datetime(2026, 4, 10, 8)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")

    grib_bytes = (FIXTURES / "cf_000.grib2").read_bytes()

    def handler(request):
        if request.url.path.endswith(".grib2"):
            return httpx.Response(200, content=grib_bytes)
        return httpx.Response(404)

    office = mock_office(handler=handler)
    source = MeteoFranceAromeSource(
        office=office, endpoint="arome", subgroup="001",
        member_type="fc", packages={"SP1": ["2t"]},
    )
    config = ProductConfig(
        name="arome-test", model="arome-france",
        steps=[0], run_hours=[0],
        earliest_release_minutes=300,
        initial_detect_interval_seconds=300,
        detect_interval_seconds=300,
        chase_file_timeout_seconds=180,
        source=source,
        analysis=True,
    )

    ingester = Ingester(store, max_workers=1)
    ingester.start()
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    scheduler = Scheduler(store, ingester, config, http=async_http, clock=lambda: now)
    stop = asyncio.Event()

    try:
        await scheduler._process_run(init_time, stop)
        ingester._queue.join()
    finally:
        ingester.stop()
        await async_http.aclose()

    analysis_run = store.analysis_run("arome-france")
    rows = store.get_forecasts(analysis_run, "2t")
    assert len(rows) == 1
    assert rows[0].valid_time == init_time.isoformat()
    assert rows[0].member_type == MemberType.AN
    assert rows[0].file_path == (
        store.data_dir / "arome-france" / "analysis" / f"{init_time.isoformat()}_2t.om"
    )

    store.close()


@pytest.mark.asyncio
async def test_meteofrance_arpege_source_saves_analysis_end_to_end(tmp_path, mock_office):
    """MeteoFranceArpegeSource -- multi-step bundle. Analysis is the step-0
    field only: one multi-step download yields exactly one analysis
    valid_time (the run's init time), with every later step in the bundle a
    forecast row only."""
    from ecmwf_charts.meteofrance import MeteoFranceArpegeSource

    init_time = datetime(2026, 4, 10, 0)
    now = datetime(2026, 4, 10, 8)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")

    grib_bytes = (FIXTURES / "cf_multistep_000H012H.grib2").read_bytes()

    def handler(request):
        if request.url.path.endswith(".grib2"):
            return httpx.Response(200, content=grib_bytes)
        return httpx.Response(404)

    office = mock_office(handler=handler)
    source = MeteoFranceArpegeSource(
        office=office, endpoint="arpege", subgroup="001",
        member_type="fc",
        packages={"SP1": ["2t"]},
        step_ranges=((0, 12),),
    )
    config = ProductConfig(
        name="arpege-test", model="arpege-eurat01",
        steps=[0, 6, 12], run_hours=[0],
        earliest_release_minutes=300,
        initial_detect_interval_seconds=300,
        detect_interval_seconds=300,
        chase_file_timeout_seconds=180,
        source=source,
        analysis=True,
    )

    ingester = Ingester(store, max_workers=1)
    ingester.start()
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    scheduler = Scheduler(store, ingester, config, http=async_http, clock=lambda: now)
    stop = asyncio.Event()

    try:
        await scheduler._process_run(init_time, stop)
        ingester._queue.join()
    finally:
        ingester.stop()
        await async_http.aclose()

    analysis_run = store.analysis_run("arpege-eurat01")
    rows = sorted(store.get_forecasts(analysis_run, "2t"), key=lambda r: r.valid_time)
    # Only step 0 is analysis -- the run's init time, not the later bundle steps.
    assert [r.valid_time for r in rows] == ["2026-04-10T00:00:00"]
    assert all(r.member_type == MemberType.AN for r in rows)
    # Steps 6 and 12 are in the file but are not step 0 -- they must be
    # forecast rows only, never under the analysis run.
    forecast_run = store.list_runs(model="arpege-eurat01", init_time=init_time)[0]
    forecast_vts = sorted(r.valid_time for r in store.get_forecasts(forecast_run, "2t"))
    assert "2026-04-10T06:00:00" in forecast_vts
    assert "2026-04-10T12:00:00" in forecast_vts

    store.close()


@pytest.mark.asyncio
async def test_ecmwf_source_saves_analysis_end_to_end(tmp_path, mock_office, s3):
    """ECMWFSource -- Scheduler dispatch + S3 download via moto."""
    from ecmwf_charts.ecmwf import ECMWFSource, ECMWF_BASE

    init_time = datetime(2026, 4, 10, 12)
    now = datetime(2026, 4, 10, 18)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")

    office = mock_office()  # office.http unused -- S3 path wins
    source = ECMWFSource(
        office=office, model="ifs", stream="oper",
        member_types=["cf"], params=["2t"],
    )

    # Populate moto with the GRIB bytes at the key the source will derive.
    files = source.files_for_run(init_time, [0])
    s3_key = files[0].url.removeprefix(f"{ECMWF_BASE}/")
    s3.put_object(
        Bucket="ecmwf-forecasts", Key=s3_key,
        Body=(FIXTURES / "cf_000.grib2").read_bytes(),
    )

    config = ProductConfig(
        name="ifs-test", model="ifs",
        steps=[0], run_hours=[12],
        earliest_release_minutes=300,
        initial_detect_interval_seconds=300,
        detect_interval_seconds=300,
        chase_file_timeout_seconds=180,
        source=source,
        analysis=True,
    )

    def head_only(request):
        # Scheduler issues HEAD against data.ecmwf.int to detect availability;
        # download itself goes through S3 (moto). 200 unconditionally.
        return httpx.Response(200)

    ingester = Ingester(store, max_workers=1)
    ingester.start()
    async_http = httpx.AsyncClient(transport=httpx.MockTransport(head_only))
    scheduler = Scheduler(store, ingester, config, http=async_http, clock=lambda: now)
    stop = asyncio.Event()

    try:
        await scheduler._process_run(init_time, stop)
        ingester._queue.join()
    finally:
        ingester.stop()
        await async_http.aclose()

    analysis_run = store.analysis_run("ifs")
    rows = store.get_forecasts(analysis_run, "2t")
    assert len(rows) == 1
    assert rows[0].valid_time == init_time.isoformat()
    assert rows[0].member_type == MemberType.AN
    assert rows[0].file_path == (
        store.data_dir / "ifs" / "analysis" / f"{init_time.isoformat()}_2t.om"
    )

    store.close()
