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


def _make_source(office, params, member_type="fc"):
    """GDPS-shaped CMCSource for dispatch tests. The schedule + member
    handling differ between products but the dispatch contract is the
    same -- one source class with knobs, the dispatch loop doesn't care
    which knobs are set."""
    return CMCSource(
        office, params,
        endpoint="model_gem_global/15km/grib2/lat_lon",
        filename_prefix="CMC_glb",
        grid_string="latlon.15x.15",
        binding_steps=list(range(0, 241, 3)),
        member_type=member_type,
    )


def _make_cmc_office(source):
    office = _CMCOffice()
    office.products = [CMCProduct(
        name="gdps-test", model="gem", steps=[0, 3], run_hours=[0],
        source=source,
    )]
    return office


class TestStepsFor:
    """CMCProduct.steps_for accepts a list (uniform), a dict keyed by run
    hour (DWD-style per-cycle), or a callable taking the full init_time
    (GEPS-style schedule that varies by weekday + hour). The callable
    form is what lets us encode the GEPS Monday/Thursday 00Z extended
    runs without modelling a separate product."""

    def test_list_returns_same_for_any_init_time(self):
        p = CMCProduct(name="x", model="gem", steps=[0, 3, 6],
                       run_hours=[0], source=None)
        assert p.steps_for(datetime(2026, 5, 18, 0)) == [0, 3, 6]
        assert p.steps_for(datetime(2026, 5, 21, 12)) == [0, 3, 6]

    def test_dict_returns_per_run_hour(self):
        p = CMCProduct(name="x", model="gem",
                       steps={0: [0, 3, 6, 9], 12: [0, 3]},
                       run_hours=[0, 12], source=None)
        assert p.steps_for(datetime(2026, 5, 21, 0)) == [0, 3, 6, 9]
        assert p.steps_for(datetime(2026, 5, 21, 12)) == [0, 3]

    def test_callable_receives_full_init_time(self):
        """A schedule callable can branch on weekday + hour. This is the
        shape GEM_ENS uses: Mon (weekday 0) and Thu (weekday 3) at 00Z
        publish out to 936h, every other cycle stops at 384h."""
        def schedule(init):
            if init.hour == 0 and init.weekday() in (0, 3):
                return [0, 6, 12, 24]
            return [0, 6, 12]
        p = CMCProduct(name="x", model="gem", steps=schedule,
                       run_hours=[0, 12], source=None)
        # Monday 00Z (2026-05-18) -> extended
        assert p.steps_for(datetime(2026, 5, 18, 0)) == [0, 6, 12, 24]
        # Thursday 00Z (2026-05-21) -> extended
        assert p.steps_for(datetime(2026, 5, 21, 0)) == [0, 6, 12, 24]
        # Tuesday 00Z (2026-05-19) -> standard
        assert p.steps_for(datetime(2026, 5, 19, 0)) == [0, 6, 12]
        # Monday 12Z -> standard (extended only on 00Z)
        assert p.steps_for(datetime(2026, 5, 18, 12)) == [0, 6, 12]


@pytest.mark.asyncio
async def test_dispatch_submits_download_job_for_matching_path(tmp_path, mock_office):
    """The dispatch loop tries each product's source on each event, and
    submits a DownloadJob with the matched RemoteFile when one claims the
    path. Init_time comes from the path parser, not the event."""
    init_time = datetime(2026, 5, 20, 0)
    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    source = _make_source(mock_office(), _GEM_PARAMS)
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
    source = _make_source(mock_office(), _GEM_PARAMS)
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
async def test_dispatch_adds_analysis_slots_to_submitted_file(tmp_path, mock_office):
    """The product's ``analysis_steps`` flows onto the submitted file's
    expected_outputs as ("an", param, step) slots, so the worker copies
    the analysis-eligible OMs into the analysis dir. The dispatch augments
    the file matched by path_to_remote_file (which carries forecast slots
    only). Same contract DWD's dispatcher honours."""
    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    source = _make_source(mock_office(), _GEM_PARAMS)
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
    # Step 0 is in analysis_steps → the 2t file gains an "an" slot.
    assert ("an", "2t", 0) in submitted[0].file.expected_outputs
    store.close()


@pytest.mark.asyncio
async def test_dispatch_ignores_non_matching_paths(tmp_path, mock_office):
    """Citypage, observations, gibberish -- the dispatch loop tries each
    product source and silently moves on when no source claims the path.
    The Ingester must not see any submission for these."""
    store = Store(tmp_path / "test.db", tmp_path / "gribs")
    source = _make_source(mock_office(), _GEM_PARAMS)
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
