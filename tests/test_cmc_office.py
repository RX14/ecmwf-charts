"""Tests for cmc/office.py: dispatch loop matches paths to products and
submits to the Ingester. Mirrors the DWD dispatch tests in shape; CMC's
upstream is AMQP rather than alda.log but the dispatch contract is the
same -- LogEvent in, DownloadJob out, dedup via store."""

from datetime import datetime
from types import SimpleNamespace

import pytest

from ecmwf_charts.cmc import CMCSource
from ecmwf_charts.cmc.events import LogEvent
from ecmwf_charts.cmc.office import CMCProduct, _CMCOffice
from ecmwf_charts.store import MemberType, Store


_GEM_PARAMS = ["2t", "tp", "t@850hPa"]


def _make_cmc_office(source):
    office = _CMCOffice()
    office.products = [CMCProduct(
        name="gdps-test", model="gem", steps=[0, 3], run_hours=[0],
        source=source,
    )]
    return office


@pytest.mark.asyncio
async def test_dispatch_submits_download_job_for_matching_path(tmp_path, mock_office):
    """The dispatch loop tries each product's source on each event, and
    submits a DownloadJob with the matched RemoteFile when one claims the
    path. Init_time comes from the path parser, not the event."""
    init_time = datetime(2026, 5, 20, 0)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    source = CMCSource(mock_office(), _GEM_PARAMS, member_type="fc")
    office = _make_cmc_office(source)

    submitted: list = []
    fake_ingester = SimpleNamespace(submit=submitted.append)

    target_path = (
        "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/003/"
        "CMC_glb_TMP_TGL_2_latlon.15x.15_2026052000_P003.grib2"
    )

    async def fake_events():
        yield LogEvent(epoch=1, size=1, path=target_path)

    event_source = SimpleNamespace(events=fake_events)
    await office._dispatch_events(event_source, fake_ingester, store)

    assert len(submitted) == 1
    job = submitted[0]
    assert job.run.model == "gem"
    assert job.run.init_time == init_time
    assert job.file.expected_params == frozenset({"2t"})
    store.close()


@pytest.mark.asyncio
async def test_dispatch_skips_already_registered_urls(tmp_path, mock_office):
    """When a redelivered AMQP message arrives for a file we've already
    ingested, dedup must skip the submission *before* the Ingester queue
    grows -- otherwise workers serialize through thousands of no-op jobs
    that all return early after the registration check."""
    init_time = datetime(2026, 5, 20, 0)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    source = CMCSource(mock_office(), _GEM_PARAMS, member_type="fc")
    office = _make_cmc_office(source)

    already_path = (
        "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/000/"
        "CMC_glb_TMP_TGL_2_latlon.15x.15_2026052000_P000.grib2"
    )
    new_path = (
        "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/003/"
        "CMC_glb_TMP_TGL_2_latlon.15x.15_2026052000_P003.grib2"
    )

    # Pre-register the step-0 URL exactly as the source would produce it.
    already_match = source.path_to_remote_file(already_path)
    run = store.create_run("gem", init_time)
    store.register_forecasts(
        run, init_time.isoformat(), MemberType.FC,
        already_match.file.url, [("2t", tmp_path / "previously.om")],
    )

    submitted: list = []
    fake_ingester = SimpleNamespace(submit=submitted.append)

    async def fake_events():
        yield LogEvent(epoch=1, size=1, path=already_path)
        yield LogEvent(epoch=2, size=1, path=new_path)

    event_source = SimpleNamespace(events=fake_events)
    await office._dispatch_events(event_source, fake_ingester, store)

    # Only the new step-3 submission survives the dedup check.
    assert len(submitted) == 1
    assert submitted[0].file.relative_path == "fc_2t_003.grib2"
    store.close()


@pytest.mark.asyncio
async def test_dispatch_sets_analysis_steps_on_download_job(tmp_path, mock_office):
    """The product's ``analysis_steps`` flows into the DownloadJob so the
    worker can decide per-message whether to copy the OM to the analysis
    dir. Same contract DWD's dispatcher honours."""
    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    source = CMCSource(mock_office(), _GEM_PARAMS, member_type="fc")
    office = _CMCOffice()
    office.products = [CMCProduct(
        name="gdps-test", model="gem", steps=[0], run_hours=[0], source=source,
        analysis_steps=[0, 3],
    )]

    submitted: list = []
    fake_ingester = SimpleNamespace(submit=submitted.append)
    path = (
        "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/000/"
        "CMC_glb_TMP_TGL_2_latlon.15x.15_2026052000_P000.grib2"
    )

    async def fake_events():
        yield LogEvent(epoch=1, size=1, path=path)

    event_source = SimpleNamespace(events=fake_events)
    await office._dispatch_events(event_source, fake_ingester, store)

    assert len(submitted) == 1
    assert submitted[0].analysis_steps == frozenset({0, 3})
    store.close()


@pytest.mark.asyncio
async def test_dispatch_ignores_non_matching_paths(tmp_path, mock_office):
    """Citypage, observations, gibberish -- the dispatch loop tries each
    product source and silently moves on when no source claims the path.
    The Ingester must not see any submission for these."""
    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    source = CMCSource(mock_office(), _GEM_PARAMS, member_type="fc")
    office = _make_cmc_office(source)

    submitted: list = []
    fake_ingester = SimpleNamespace(submit=submitted.append)

    async def fake_events():
        yield LogEvent(epoch=1, size=1, path="20260520/WXO-DD/citypage_weather/BC/19/foo.xml")
        yield LogEvent(epoch=2, size=1, path="not a path at all")
        yield LogEvent(epoch=3, size=1, path="")

    event_source = SimpleNamespace(events=fake_events)
    await office._dispatch_events(event_source, fake_ingester, store)

    assert submitted == []
    store.close()
