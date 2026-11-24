"""Tests for the scheduler module.

Pure scheduling functions are tested directly.
Scheduler class methods use an injectable clock and mocked HTTP/store.
"""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ecmwf_charts.ecmwf import AIFS_ENS
from ecmwf_charts.offices import expected_for_run
from ecmwf_charts.products import (
    ProductConfig,
    deadline_for,
    next_scheduled,
    startup_init_time,
)
from ecmwf_charts.scheduler import Scheduler
from ecmwf_charts.source import RemoteFile
from ecmwf_charts.store import Run


# -- Helpers --

HOURS = [0, 6, 12, 18]
DELAY = 300  # earliest_release_minutes


def dt(year=2026, month=4, day=10, hour=0, minute=0):
    return datetime(year, month, day, hour, minute)


def _frozen_now(instant: datetime):
    """Pin ``products.datetime.now()`` to ``instant`` for release-bounding
    tests. Subclassing datetime (rather than mocking the class) keeps
    construction, ``.replace`` and comparisons intact -- only ``now`` is
    overridden."""
    class _Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant
    return patch("ecmwf_charts.products.datetime", _Frozen)


# A test source that generates files like ECMWF: steps × member_types
class FakeSource:
    def __init__(self, member_types=None):
        self.member_types = member_types or ["cf", "pf"]

    params = ("2t",)

    def files_for_run(self, init_time, steps):
        files = []
        for step in steps:
            for mt in self.member_types:
                url = f"http://fake/{mt}_{step:03d}.grib2"
                files.append(RemoteFile(
                    url=url,
                    relative_path=f"{mt}_{step:03d}.grib2",
                    member_type=mt,
                    dedup_key=url,
                    expected_outputs=frozenset((mt, p, step) for p in self.params),
                ))
        return files

    def download(self, file, target):
        pass


def make_config(**overrides):
    defaults = dict(
        name="test-model",
        model="test-model",
        steps=[0, 6, 12],
        run_hours=[0, 12],
        earliest_release_minutes=300,
        initial_detect_interval_seconds=300,
        detect_interval_seconds=300,
        chase_file_timeout_seconds=180,
        source=FakeSource(),
    )
    defaults.update(overrides)
    return ProductConfig(**defaults)


# -- startup_init_time --

class TestStartupInitTime:
    def test_morning_picks_previous_day_18z(self):
        now = dt(hour=0, minute=30)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(day=9, hour=18)

    def test_after_00z_release(self):
        now = dt(hour=6)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(hour=0)

    def test_after_06z_release(self):
        now = dt(hour=12)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(hour=6)

    def test_after_12z_release(self):
        now = dt(hour=18)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(hour=12)

    def test_after_18z_release(self):
        now = dt(day=11, hour=0, minute=30)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(day=10, hour=18)

    def test_exactly_at_release_time(self):
        now = dt(hour=5)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(hour=0)

    def test_just_before_release(self):
        now = dt(hour=4, minute=59)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(day=9, hour=18)

    def test_nothing_released_returns_next_future(self):
        now = dt(day=9, hour=22, minute=59)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(day=9, hour=12)


# -- next_scheduled --

class TestNextScheduled:
    def test_00z_to_06z(self):
        assert next_scheduled(dt(hour=0), HOURS) == dt(hour=6)

    def test_06z_to_12z(self):
        assert next_scheduled(dt(hour=6), HOURS) == dt(hour=12)

    def test_12z_to_18z(self):
        assert next_scheduled(dt(hour=12), HOURS) == dt(hour=18)

    def test_18z_wraps_to_next_day_00z(self):
        assert next_scheduled(dt(hour=18), HOURS) == dt(day=11, hour=0)


# -- deadline_for --

class TestDeadlineFor:
    def test_00z_deadline_is_06z_release(self):
        result = deadline_for(dt(hour=0), make_config(run_hours=HOURS))
        assert result == dt(hour=11)

    def test_18z_deadline_wraps_to_next_day(self):
        result = deadline_for(dt(hour=18), make_config(run_hours=HOURS))
        assert result == dt(day=11, hour=5)


# -- AIFS_ENS URL generation (via its source) --

class TestAifsEnsUrls:
    def test_cf_at_step_0(self):
        files = AIFS_ENS.source.files_for_run(dt(hour=0), [0])
        cf = next(f for f in files if f.member_type == "cf")
        assert cf.url == (
            "https://data.ecmwf.int/forecasts/20260410/00z/aifs-ens/0p25/enfo/"
            "20260410000000-0h-enfo-cf.grib2"
        )

    def test_pf_at_step_24(self):
        files = AIFS_ENS.source.files_for_run(dt(hour=12), [24])
        pf = next(f for f in files if f.member_type == "pf")
        assert pf.url == (
            "https://data.ecmwf.int/forecasts/20260410/12z/aifs-ens/0p25/enfo/"
            "20260410120000-24h-enfo-pf.grib2"
        )


# -- Scheduler (async tests with mocked deps) --

@pytest.fixture
def mock_store():
    store = MagicMock()
    store.list_runs.return_value = []
    store.is_source_registered.return_value = False
    return store


@pytest.fixture
def mock_ingester():
    return MagicMock()


def make_scheduler(store, ingester, config=None, now=None):
    config = config or make_config()
    clock_time = now or dt(hour=7)
    scheduler = Scheduler(store, ingester, config, http=MagicMock(), clock=lambda: clock_time)
    return scheduler


def advancing_wait_for(scheduler, start, step_seconds=30):
    """Install a scheduler.clock that the returned function advances on each
    call. Use as `side_effect` for `patch("asyncio.wait_for", ...)` — each call
    advances the clock by `step_seconds` and raises TimeoutError (mimicking
    "30s elapsed, stop not set"). Lets the chase's per-file timeout actually
    expire in synchronous tests."""
    now = [start]
    scheduler.clock = lambda: now[0]

    def side_effect(awaitable, timeout=None):
        if hasattr(awaitable, "close"):
            awaitable.close()  # avoid "coroutine never awaited" warning
        now[0] += timedelta(seconds=step_seconds)
        raise asyncio.TimeoutError

    return side_effect


class TestHead:
    """``_head`` issues HEAD requests to detect file availability. Must
    follow redirects -- the storage backend for AROME's data.gouv.fr
    listing is a 302 to OVH S3, so an un-followed HEAD reports the
    redirect status (302) and the scheduler then waits forever for a
    200 that never arrives at the originally-requested URL."""

    @pytest.mark.asyncio
    async def test_head_follows_redirect_to_final_status(self, mock_store, mock_ingester):
        import httpx

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "redirect.test":
                return httpx.Response(302, headers={"location": "https://final.test/file"})
            if request.url.host == "final.test":
                return httpx.Response(200)
            return httpx.Response(404)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        scheduler = make_scheduler(mock_store, mock_ingester)
        scheduler._http = http

        status = await scheduler._head("https://redirect.test/file")
        assert status == 200
        await http.aclose()


class TestDetect:
    @pytest.mark.asyncio
    async def test_returns_true_on_200(self, mock_store, mock_ingester):
        scheduler = make_scheduler(mock_store, mock_ingester)
        scheduler._head = AsyncMock(return_value=200)

        stop = asyncio.Event()
        result = await scheduler._detect("http://fake/cf_000.grib2", dt(hour=11), stop)
        assert result is True

    @pytest.mark.asyncio
    async def test_returns_false_past_deadline(self, mock_store, mock_ingester):
        scheduler = make_scheduler(mock_store, mock_ingester, now=dt(hour=13))
        scheduler._head = AsyncMock(return_value=404)

        stop = asyncio.Event()
        result = await scheduler._detect("http://fake/cf_000.grib2", dt(hour=11), stop)
        assert result is False

    @pytest.mark.asyncio
    async def test_returns_false_on_stop(self, mock_store, mock_ingester):
        scheduler = make_scheduler(mock_store, mock_ingester)
        scheduler._head = AsyncMock(return_value=404)

        stop = asyncio.Event()
        stop.set()
        result = await scheduler._detect("http://fake/cf_000.grib2", dt(hour=11), stop)
        assert result is False

    @pytest.mark.asyncio
    async def test_exponential_backoff(self, mock_store, mock_ingester):
        """Interval doubles from initial until it hits detect_interval_seconds."""
        config = make_config(initial_detect_interval_seconds=30, detect_interval_seconds=300)
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)

        scheduler._head = AsyncMock(side_effect=[404, 404, 404, 404, 200])

        stop = asyncio.Event()
        with patch("asyncio.wait_for", side_effect=asyncio.TimeoutError) as mock_wait:
            result = await scheduler._detect("http://fake/cf_000.grib2", dt(hour=11), stop)

        assert result is True
        timeouts = [call.kwargs.get("timeout") or call.args[1] for call in mock_wait.call_args_list]
        assert timeouts == [30, 60, 120, 240]

    @pytest.mark.asyncio
    async def test_backoff_caps_at_detect_interval(self, mock_store, mock_ingester):
        config = make_config(initial_detect_interval_seconds=100, detect_interval_seconds=300)
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)

        scheduler._head = AsyncMock(side_effect=[404, 404, 404, 404, 200])

        stop = asyncio.Event()
        with patch("asyncio.wait_for", side_effect=asyncio.TimeoutError) as mock_wait:
            result = await scheduler._detect("http://fake/cf_000.grib2", dt(hour=11), stop)

        assert result is True
        timeouts = [call.kwargs.get("timeout") or call.args[1] for call in mock_wait.call_args_list]
        assert timeouts == [100, 200, 300, 300]

    @pytest.mark.asyncio
    async def test_flat_interval_when_initial_equals_max(self, mock_store, mock_ingester):
        """AIFS-style: initial == max means no backoff."""
        config = make_config(initial_detect_interval_seconds=300, detect_interval_seconds=300)
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)

        scheduler._head = AsyncMock(side_effect=[404, 404, 200])

        stop = asyncio.Event()
        with patch("asyncio.wait_for", side_effect=asyncio.TimeoutError) as mock_wait:
            result = await scheduler._detect("http://fake/cf_000.grib2", dt(hour=11), stop)

        assert result is True
        timeouts = [call.kwargs.get("timeout") or call.args[1] for call in mock_wait.call_args_list]
        assert timeouts == [300, 300]


class TestStepsFor:
    def test_list_returns_same_for_any_init_time(self):
        config = make_config(steps=[0, 6, 12])
        assert config.steps_for(datetime(2026, 5, 20, 0)) == [0, 6, 12]
        assert config.steps_for(datetime(2026, 5, 20, 12)) == [0, 6, 12]

    def test_dict_returns_per_init_hour(self):
        config = make_config(steps={0: [0, 6, 12], 6: [0, 6]})
        assert config.steps_for(datetime(2026, 5, 20, 0)) == [0, 6, 12]
        assert config.steps_for(datetime(2026, 5, 20, 6)) == [0, 6]


def _vts(slots):
    """The distinct valid times in an expected-slot set."""
    return sorted({vt for _, _, vt in slots})


def _mts(slots):
    """The distinct member types in an expected-slot set."""
    return sorted({mt for mt, _, _ in slots})


class TestExpectedForModel:
    """expected_for_run unions the slots every config sharing a model
    identifier publishes."""

    def test_aifs_unions_both_configs(self):
        """AIFS has aifs-ens (cf, pf) and aifs-single (fc) — both model='aifs'."""
        init = datetime(2026, 4, 10, 12)
        slots = expected_for_run(Run("aifs", init), since=init, until=None)
        vts, mts = _vts(slots), _mts(slots)
        assert len(vts) == len(range(0, 366, 6))
        assert vts[0] == "2026-04-10T12:00:00"
        assert vts[-1] == (init + timedelta(hours=360)).isoformat()
        assert sorted(mts) == ["cf", "fc", "pf"]

    def test_gem_does_not_expect_params_a_bucket_never_stores(self):
        """GDPS (fc) publishes 2d; GEPS (cf/pf) publish 2r instead. Pairing
        every param with every member type demands (pf, 2d) and (fc, 2r) --
        slots nothing ever writes, so sent never reaches expected and the
        stream polls on after the data has all arrived."""
        init = datetime(2026, 4, 10, 0)
        slots = expected_for_run(Run("gem", init), since=init, until=None)
        pairs = {(mt, param) for mt, param, _ in slots}
        assert ("fc", "2d") in pairs
        assert ("pf", "2r") in pairs
        assert ("pf", "2d") not in pairs
        assert ("fc", "2r") not in pairs

    def test_multi_config_model_unions_member_types(self):
        """IFS has ifs-ens (ef) and ifs-single (fc) — both model='ifs'."""
        init = datetime(2026, 4, 10, 12)
        mts = _mts(expected_for_run(Run("ifs", init), since=init, until=None))
        assert "pf" in mts
        assert "fc" in mts

    def test_multi_config_model_unions_valid_times(self):
        """ICON-D2 single and ens share the same steps, but the union
        should still work if they ever diverge."""
        init = datetime(2026, 4, 10, 12)
        slots = expected_for_run(Run("icon-d2", init), since=init, until=None)
        vts, mts = _vts(slots), _mts(slots)
        assert len(vts) == 49  # hourly 0-48
        assert vts[0] == init.isoformat()
        assert sorted(mts) == ["fc", "pf"]

    def test_hour_dependent_valid_times(self):
        """IFS 06z has shorter step list than 00z."""
        init_00 = datetime(2026, 4, 10, 0)
        init_06 = datetime(2026, 4, 10, 6)
        vts_00 = _vts(expected_for_run(Run("ifs", init_00), since=init_00, until=None))
        vts_06 = _vts(expected_for_run(Run("ifs", init_06), since=init_06, until=None))
        assert len(vts_00) > len(vts_06)

    def test_since_filters_early_valid_times(self):
        """Valid times before `since` are excluded."""
        init = datetime(2026, 4, 10, 12)
        since = datetime(2026, 4, 11, 12)  # 24h after init
        vts = _vts(expected_for_run(Run("aifs", init), since=since, until=None))
        assert init.isoformat() not in vts
        assert (init + timedelta(hours=18)).isoformat() not in vts
        assert since.isoformat() in vts  # exactly at since boundary (>=)

    def test_until_filters_late_valid_times(self):
        """Valid times after `until` are excluded."""
        init = datetime(2026, 4, 10, 12)
        until = datetime(2026, 4, 12, 12)  # 48h after init
        vts = _vts(expected_for_run(Run("aifs", init), since=init, until=until))
        assert until.isoformat() in vts  # exactly at until boundary (<=)
        assert (until + timedelta(hours=6)).isoformat() not in vts

    def test_since_and_until_together(self):
        """Only valid times within [since, until] are returned."""
        init = datetime(2026, 4, 10, 12)
        since = datetime(2026, 4, 11, 0)   # 12h after init
        until = datetime(2026, 4, 12, 0)   # 36h after init
        vts = _vts(expected_for_run(Run("aifs", init), since=since, until=until))
        expected = [(init + timedelta(hours=s)).isoformat() for s in [12, 18, 24, 30, 36]]
        assert vts == expected

    def test_since_equals_init_time_includes_first(self):
        """since=init_time includes the init_time itself (step 0)."""
        init = datetime(2026, 4, 10, 12)
        vts = _vts(expected_for_run(Run("aifs", init), since=init, until=None))
        assert vts[0] == init.isoformat()

    def test_analysis_run_enumerates_run_hours(self):
        """Analysis run produces one valid_time per run_hour -- each run's
        init time (step 0, the model analysis), not tiled forecast steps."""
        since = datetime(2026, 4, 10, 0)
        until = datetime(2026, 4, 10, 12)
        slots = expected_for_run(Run("ifs", None), since=since, until=until)
        vts, mts = _vts(slots), _mts(slots)
        # IFS_SINGLE has analysis=True, run_hours=[0, 6, 12, 18]. These April
        # runs released long ago, so in [00:00, 12:00] each run hour's init
        # contributes its step-0 analysis: 00:00, 06:00, 12:00 (18z is past
        # until). No intermediate steps (03:00, 09:00 are gone).
        assert "2026-04-10T00:00:00" in vts
        assert "2026-04-10T06:00:00" in vts
        assert "2026-04-10T12:00:00" in vts
        assert "2026-04-10T03:00:00" not in vts
        assert "2026-04-10T09:00:00" not in vts
        assert mts == ["an"]

    def test_analysis_run_excludes_ensemble_member_types(self):
        """Analysis expected set only includes member types from configs with
        ``analysis`` set."""
        mts = _mts(expected_for_run(
            Run("ifs", None),
            since=datetime(2026, 4, 10, 0),
            until=datetime(2026, 4, 10, 1),
        ))
        # IFS_ENS has analysis=False, so ef should not appear
        assert "ef" not in mts

    def test_analysis_excludes_runs_not_yet_released(self):
        """The analysis expected set must only include runs that have reached
        their release time. Otherwise the stream waits forever for analysis
        from a run that hasn't published yet (the perpetual-poll bug)."""
        # IFS release minutes: 00/12z → 453 (~7.5h), 06/18z → 386 (~6.4h).
        # Pin now to 14:00 on the 30th: 00z (rel 07:33) and 06z (rel 12:26)
        # have released; 12z (rel 19:33) and 18z (next-day) have not.
        with _frozen_now(datetime(2026, 5, 30, 14, 0)):
            slots = expected_for_run(
                Run("ifs", None), since=datetime(2026, 5, 30, 0), until=None,
            )
        vts, mts = _vts(slots), _mts(slots)
        assert "2026-05-30T00:00:00" in vts   # 00z released
        assert "2026-05-30T06:00:00" in vts   # 06z released
        assert "2026-05-30T12:00:00" not in vts   # 12z not released
        assert "2026-05-30T15:00:00" not in vts   # 12z step 3, not released
        assert mts == ["an"]

    def test_analysis_is_step_zero_only(self):
        """Analysis valid-times are run init times only -- the true model
        analysis -- not short-lead forecast steps tiled in. Tiling step 1/2/3
        produces a sawtooth (run N's step-3 != run N+1's step-0 at the same
        valid time), so analysis cadence is the run cadence, nothing finer."""
        # Pin now to 23:00 on the 30th: the 12z run (release 19:33) has long
        # since published, so any 12z analysis vt is purely a content choice.
        with _frozen_now(datetime(2026, 5, 30, 23, 0)):
            slots = expected_for_run(
                Run("ifs", None), since=datetime(2026, 5, 30, 0), until=None,
            )
        vts = _vts(slots)
        assert "2026-05-30T12:00:00" in vts       # 12z analysis (step 0)
        assert "2026-05-30T15:00:00" not in vts   # would be 12z step 3 -- gone

    def test_analysis_release_bound_for_reactive_dwd_product(self):
        """Reactive products (DWD, event-driven) carry no publish schedule,
        so the analysis release gate must still work for them -- bounded only
        by init <= now. Regression: the gate called release_minutes_for, which
        DWDProduct doesn't define, crashing every DWD analysis request."""
        # icon-d2 runs every 3h; at 10:00 the 00/03/06/09z runs are past,
        # 12z onward are future.
        with _frozen_now(datetime(2026, 5, 30, 10, 0)):
            slots = expected_for_run(
                Run("icon-d2", None), since=datetime(2026, 5, 30, 0), until=None,
            )
        vts, mts = _vts(slots), _mts(slots)
        assert "2026-05-30T09:00:00" in vts        # past init -> expected
        assert "2026-05-30T12:00:00" not in vts    # future init -> not expected
        assert mts == ["an"]

    def test_analysis_release_bound_for_reactive_cmc_product(self):
        """Same regression for CMCProduct (AMQP-driven, no release schedule)."""
        # gem runs 00/12z; at 10:00 only 00z is past.
        with _frozen_now(datetime(2026, 5, 30, 10, 0)):
            slots = expected_for_run(
                Run("gem", None), since=datetime(2026, 5, 30, 0), until=None,
            )
        vts, mts = _vts(slots), _mts(slots)
        assert "2026-05-30T00:00:00" in vts
        assert "2026-05-30T12:00:00" not in vts
        assert mts == ["an"]

    def test_mogreps_uk_control_cycle_expects_cf(self):
        """ukmo-uk on a control cycle (05/11/17/23z) expects the control
        member: cf from MOGREPS-UK plus fc from UKV and pf from the perturbed
        members."""
        init = datetime(2026, 7, 7, 5)
        mts = _mts(expected_for_run(Run("ukmo-uk", init), since=init, until=None))
        assert sorted(mts) == ["cf", "fc", "pf"]

    def test_mogreps_uk_non_control_cycle_omits_cf(self):
        """ukmo-uk on a non-control cycle has no control member, so cf is
        dropped from the expected set — otherwise the run never reaches
        sent==expected and polls forever. fc (UKV) and pf still expected."""
        init = datetime(2026, 7, 7, 0)
        mts = _mts(expected_for_run(Run("ukmo-uk", init), since=init, until=None))
        assert sorted(mts) == ["fc", "pf"]

    def test_icon_ensemble_runs_a_coarser_cadence_than_the_deterministic(self):
        """ICON's deterministic and ensemble share a model id but not a step
        list: 00z runs both to 180h, the deterministic hourly out to 78h and
        the ensemble 3-hourly past it. Taking the union of valid times and
        pairing it with both buckets expects the ensemble at deterministic-only
        steps."""
        init = datetime(2026, 5, 1, 0)
        slots = expected_for_run(Run("icon", init), since=init, until=None)

        def vt(step):
            return (init + timedelta(hours=step)).isoformat()

        fc = {v for mt, _, v in slots if mt == "fc"}
        pf = {v for mt, _, v in slots if mt == "pf"}
        assert vt(78) in fc and vt(78) in pf   # both, on the hourly stretch
        assert vt(81) in fc                    # deterministic keeps going
        assert vt(81) not in pf                # ensemble has skipped to 3-hourly
        assert vt(84) in pf                    # ensemble's next step
        assert pf < fc                         # ensemble steps are a strict subset

    def test_windowed_precip_only_where_the_step_gap_matches(self):
        """Met Office precip is gap-derived: the accumulation published at a
        step covers the gap back to the previous one. UM-det is hourly to 54,
        3-hourly to 144, then 6-hourly, so each window appears only on its own
        stretch. Expecting every window at every step demands files the bucket
        never publishes."""
        init = datetime(2026, 5, 1, 0)
        slots = expected_for_run(Run("ukmo-global", init), since=init, until=None)
        fc = {(param, vt) for mt, param, vt in slots if mt == "fc"}

        def vt(step):
            return (init + timedelta(hours=step)).isoformat()

        assert ("tp~1h", vt(1)) in fc      # hourly stretch
        assert ("tp~1h", vt(54)) in fc     # last hourly step
        assert ("tp~3h", vt(57)) in fc     # first 3-hourly gap (57 - 54)
        assert ("tp~6h", vt(150)) in fc    # first 6-hourly gap (150 - 144)
        # A window never appears off its own stretch.
        assert ("tp~3h", vt(30)) not in fc
        assert ("tp~1h", vt(57)) not in fc
        assert ("tp~6h", vt(60)) not in fc

    def test_no_precip_accumulation_at_step_zero(self):
        """An accumulation needs a predecessor, so no window exists at the
        init time. This is the step-0 slot that would never arrive."""
        init = datetime(2026, 5, 1, 0)
        slots = expected_for_run(Run("ukmo-global", init), since=init, until=None)
        at_init = {param for _, param, vt in slots if vt == init.isoformat()}
        assert "2t" in at_init
        assert not {p for p in at_init if p.startswith("tp~")}

    def test_six_hour_window_is_deterministic_only(self):
        """UM-det carries tp~6h; MOGREPS-G's 3-hourly tail never reaches a
        6 h gap, so it publishes no such file. Pairing the param with every
        bucket would demand one from the ensemble."""
        init = datetime(2026, 5, 1, 0)
        slots = expected_for_run(Run("ukmo-global", init), since=init, until=None)
        carrying = {mt for mt, param, _ in slots if param == "tp~6h"}
        assert carrying == {"fc"}

    def test_mogreps_uk_radiation_starts_at_step_one(self):
        """MOGREPS-UK omits the step-0 radiation snapshot; the fluxes and skin
        temperature start at step 1."""
        init = datetime(2026, 7, 7, 5)  # control cycle, so cf is published
        slots = expected_for_run(Run("ukmo-uk", init), since=init, until=None)
        step0 = {param for _, param, vt in slots if vt == init.isoformat()}
        step1 = {
            param for _, param, vt in slots
            if vt == (init + timedelta(hours=1)).isoformat()
        }
        for param in ["ssrd", "fdir", "ssr", "strd", "skt"]:
            assert param not in step0
            assert param in step1
        assert "2t" in step0  # instantaneous params are unaffected

    def test_each_known_model_has_expected_product_count(self):
        """Structural invariant: shared model identifiers map to the expected
        number of products within their owning office."""
        from ecmwf_charts.ecmwf import ECMWFOffice
        ifs = [p for p in ECMWFOffice.products if p.model == "ifs"]
        aifs = [p for p in ECMWFOffice.products if p.model == "aifs"]
        assert len(ifs) == 2
        assert len(aifs) == 2

    def test_unknown_model_raises(self):
        """No office claims the model → ValueError. The previous
        ``return [], []`` was silent and would let a typoed model name
        produce misleadingly-empty Reader output; raising surfaces it
        at the point of error."""
        init = datetime(2026, 5, 1, 0)
        with pytest.raises(ValueError, match="typo-model"):
            expected_for_run(Run("typo-model", init), since=init, until=None)
        with pytest.raises(ValueError, match="typo-model"):
            expected_for_run(Run("typo-model", None), since=init, until=init)


class TestNativeParams:
    """stored_params(model, member_type) returns the union of source.params
    across products that serve that (model, mt) bucket — i.e. products
    whose stored_member_types contain ``mt``. Per-mt because two products
    of the same model can publish different param sets per bucket (GDPS
    fc has 2d + q@PL; GEPS pf has 2r + r@PL instead)."""

    def test_dwd_icon_d2_homogeneous_across_mts(self):
        """icon-d2 has a single-fc and an eps-pf product; both publish
        _ICON_D2_PARAMS, so fc and pf natives equal that set."""
        from ecmwf_charts.offices import stored_params
        expected = {"2t", "2d", "10u", "10v", "tcc", "lsr", "cr", "lsfwe", "csfwe", "gp", "sdwe", "sden"}
        assert stored_params("icon-d2", "fc") == expected
        assert stored_params("icon-d2", "pf") == expected

    def test_cmc_gem_fc_has_2d_pf_has_2r(self):
        """GDPS (fc) publishes native 2d; GEPS (pf, stored from ef) has no
        native 2d but publishes 2r instead. Per-mt natives differ within
        the same model."""
        from ecmwf_charts.offices import stored_params
        fc = stored_params("gem", "fc")
        pf = stored_params("gem", "pf")
        assert "2d" in fc and "2d" not in pf
        assert "2r" in pf and "2r" not in fc
        # Shared params present in both buckets.
        assert {"2t", "10u", "10v", "tp", "tcc", "t@850hPa"} <= fc
        assert {"2t", "10u", "10v", "tp", "tcc", "t@850hPa"} <= pf

    def test_returns_empty_for_unserved_mt(self):
        """A model that has no product serving a given mt returns empty —
        e.g. ifs has fc + pf products but no cf, so cf is empty."""
        from ecmwf_charts.offices import stored_params
        assert stored_params("ifs", "cf") == set()

    def test_raises_for_unknown_model(self):
        from ecmwf_charts.offices import stored_params
        with pytest.raises(ValueError):
            stored_params("nonexistent-model", "fc")


class TestChase:
    """The chase iterates files in source order. Per file, it polls HEAD up to
    `chase_file_timeout_seconds`; submits on 200, backburns otherwise. No
    step-grouping, no leapfrog. Tests mock _sweep_backburner to inspect what
    got backburned."""

    @pytest.mark.asyncio
    async def test_skips_already_registered_urls(self, mock_store, mock_ingester):
        """Files whose source URL is already registered are skipped entirely —
        no HEAD, no submit. Saves network round-trips on restart."""
        config = make_config(steps=[0, 6])
        # Step 0 files already registered, step 6 not
        mock_store.is_source_registered = MagicMock(
            side_effect=lambda url: "_000." in url,
        )
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)
        scheduler._sweep_backburner = AsyncMock()

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.source.files_for_run(dt(hour=0), [0, 6])
        stop = asyncio.Event()

        await scheduler._chase(run, files, dt(hour=11), stop)

        # Only step 6 files submitted (step 0 skipped)
        submitted_paths = {
            c.args[0].file.relative_path for c in mock_ingester.submit.call_args_list
        }
        assert submitted_paths == {"cf_006.grib2", "pf_006.grib2"}

        # HEAD only called for step 6 files (not step 0)
        head_urls = [c.args[0] for c in scheduler._head.call_args_list]
        assert all("_006." in url for url in head_urls)

    @pytest.mark.asyncio
    async def test_all_available_files_submitted(self, mock_store, mock_ingester):
        """Happy path: every HEAD returns 200, every file submitted once."""
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)
        scheduler._sweep_backburner = AsyncMock()

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.source.files_for_run(dt(hour=0), [0, 6])
        stop = asyncio.Event()

        await scheduler._chase(run, files, dt(hour=11), stop)

        submitted = {c.args[0].file.relative_path for c in mock_ingester.submit.call_args_list}
        assert submitted == {"cf_000.grib2", "pf_000.grib2", "cf_006.grib2", "pf_006.grib2"}
        # No polling needed when all files are immediately available
        assert list(scheduler._sweep_backburner.call_args.args[1]) == []

    @pytest.mark.asyncio
    async def test_chase_carries_analysis_slots_on_submitted_files(
        self, mock_store, mock_ingester,
    ):
        """The files the chase submits carry ("an", param, 0) slots in their
        expected_outputs, so the worker copies the step-0 OM into the analysis
        dir. The product's ``files_for_run`` adds the slot (step 0 only, since
        analysis=True), and the chase submits those files unchanged."""
        config = make_config(
            steps=[0, 6],
            source=FakeSource(member_types=["fc"]),
            analysis=True,
        )
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)
        scheduler._sweep_backburner = AsyncMock()

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.files_for_run(dt(hour=0), [0, 6])
        stop = asyncio.Event()

        await scheduler._chase(run, files, dt(hour=11), stop)

        submitted = {c.args[0].file.relative_path: c.args[0].file
                     for c in mock_ingester.submit.call_args_list}
        assert submitted, "expected at least one submitted job"
        # step 0 is analysis-eligible → its file has an "an" slot
        assert ("an", "2t", 0) in submitted["fc_000.grib2"].expected_outputs
        # step 6 is not → no "an" slot
        assert not any(mt == "an"
                       for mt, _, _ in submitted["fc_006.grib2"].expected_outputs)

    @pytest.mark.asyncio
    async def test_files_iterated_in_source_order(self, mock_store, mock_ingester):
        """Files are HEADed in the exact order the source returned them."""
        config = make_config(steps=[0, 6, 12])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()

        head_urls: list[str] = []

        async def record_head(url):
            head_urls.append(url)
            return 200
        scheduler._head = record_head

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.source.files_for_run(dt(hour=0), [0, 6, 12])
        stop = asyncio.Event()

        await scheduler._chase(run, files, dt(hour=11), stop)

        # Expected order: exactly the order `files` gave us.
        assert head_urls == [f.url for f in files]

    @pytest.mark.asyncio
    async def test_file_404_times_out_and_is_backburned(
        self, mock_store, mock_ingester,
    ):
        """A persistently-404 file polls until its per-file timeout elapses,
        then goes to the backburner. Subsequent files are processed normally."""
        config = make_config(
            steps=[0, 6], source=FakeSource(member_types=["cf"]),
            chase_file_timeout_seconds=180,
        )
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()

        head_urls: list[str] = []

        async def fake_head(url):
            head_urls.append(url)
            return 404 if "cf_000" in url else 200
        scheduler._head = fake_head

        wait_side = advancing_wait_for(scheduler, start=dt(hour=7), step_seconds=30)

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.source.files_for_run(dt(hour=0), [0, 6])
        stop = asyncio.Event()

        with patch("asyncio.wait_for", side_effect=wait_side):
            await scheduler._chase(run, files, dt(hour=11), stop)

        # cf_000 never submitted (stayed 404); cf_006 submitted normally
        submitted = {c.args[0].file.relative_path for c in mock_ingester.submit.call_args_list}
        assert submitted == {"cf_006.grib2"}

        # cf_000 in the backburner
        backburned = {f.relative_path for f in scheduler._sweep_backburner.call_args.args[1]}
        assert backburned == {"cf_000.grib2"}

        # Polling budget = 180s / 30s = 6 iterations before timeout, all on cf_000
        assert sum(1 for u in head_urls if "cf_000" in u) == 6
        # Then one HEAD for cf_006 (200 → submit, no polling needed)
        assert sum(1 for u in head_urls if "cf_006" in u) == 1

    @pytest.mark.asyncio
    async def test_polls_until_file_becomes_available(
        self, mock_store, mock_ingester,
    ):
        """A file that's initially 404 but becomes 200 within the timeout is
        submitted and the chase moves on without backburning anything."""
        config = make_config(
            steps=[0], source=FakeSource(member_types=["cf"]),
            chase_file_timeout_seconds=180,
        )
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()

        call_count = 0
        async def becomes_available(url):
            nonlocal call_count
            call_count += 1
            return 200 if call_count >= 3 else 404
        scheduler._head = becomes_available

        wait_side = advancing_wait_for(scheduler, start=dt(hour=7), step_seconds=30)

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.source.files_for_run(dt(hour=0), [0])
        stop = asyncio.Event()

        with patch("asyncio.wait_for", side_effect=wait_side):
            await scheduler._chase(run, files, dt(hour=11), stop)

        submitted = {c.args[0].file.relative_path for c in mock_ingester.submit.call_args_list}
        assert submitted == {"cf_000.grib2"}
        assert list(scheduler._sweep_backburner.call_args.args[1]) == []
        # 3 HEADs: 404, 404, 200 (submit → break before polling again)
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_head_exception_isolates_to_one_file(self, mock_store, mock_ingester):
        """A HEAD exception on one file backburns that file only; other files
        are processed normally. Per-file iteration means file failures are
        independent."""
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()

        async def flaky_head(url):
            if "cf_000." in url:
                raise RuntimeError("boom")
            return 200
        scheduler._head = flaky_head

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.source.files_for_run(dt(hour=0), [0, 6])
        stop = asyncio.Event()

        await scheduler._chase(run, files, dt(hour=11), stop)

        submitted = {
            c.args[0].file.relative_path
            for c in mock_ingester.submit.call_args_list
        }
        # Siblings and later files are unaffected by cf_000's exception
        assert "pf_000.grib2" in submitted
        assert "cf_006.grib2" in submitted
        assert "pf_006.grib2" in submitted
        assert "cf_000.grib2" not in submitted

        backburned = {
            f.relative_path
            for f in scheduler._sweep_backburner.call_args.args[1]
        }
        assert backburned == {"cf_000.grib2"}

    @pytest.mark.asyncio
    async def test_429_treated_as_not_ready(self, mock_store, mock_ingester):
        """A 429 response is non-200, so the chase polls up to the per-file
        timeout and backburns."""
        config = make_config(
            steps=[0, 6], source=FakeSource(member_types=["cf"]),
            chase_file_timeout_seconds=180,
        )
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()

        async def rate_limited_head(url):
            return 429 if "cf_000" in url else 200
        scheduler._head = rate_limited_head

        wait_side = advancing_wait_for(scheduler, start=dt(hour=7), step_seconds=30)

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.source.files_for_run(dt(hour=0), [0, 6])
        stop = asyncio.Event()

        with patch("asyncio.wait_for", side_effect=wait_side):
            await scheduler._chase(run, files, dt(hour=11), stop)

        submitted = {c.args[0].file.relative_path for c in mock_ingester.submit.call_args_list}
        assert submitted == {"cf_006.grib2"}

        backburned = {f.relative_path for f in scheduler._sweep_backburner.call_args.args[1]}
        assert backburned == {"cf_000.grib2"}

    @pytest.mark.asyncio
    async def test_deadline_exits_without_submitting(self, mock_store, mock_ingester):
        """If the run deadline is already past when chase starts, nothing is
        submitted."""
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config, now=dt(hour=13))
        scheduler._head = AsyncMock(return_value=200)

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.source.files_for_run(dt(hour=0), [0, 6])
        stop = asyncio.Event()

        await scheduler._chase(run, files, dt(hour=11), stop)

        mock_ingester.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_stop_exits_polling_loop(self, mock_store, mock_ingester):
        """Setting stop during a per-file poll must terminate the chase."""
        config = make_config(
            steps=[0, 6], source=FakeSource(member_types=["cf"]),
            chase_file_timeout_seconds=600,  # long timeout; we rely on stop
        )
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()
        scheduler._head = AsyncMock(return_value=404)

        stop = asyncio.Event()

        # First wait_for: set stop (and report as such by returning without raising)
        async def stop_on_first_wait(awaitable, timeout=None):
            stop.set()
            # The real wait_for returns normally when the awaitable completes
            # (i.e. stop was set). Simulate that: just return.
            if hasattr(awaitable, "close"):
                awaitable.close()
            return None

        run = Run(model="test-model", init_time=dt(hour=0))
        files = config.source.files_for_run(dt(hour=0), [0, 6])

        with patch("asyncio.wait_for", side_effect=stop_on_first_wait):
            await scheduler._chase(run, files, dt(hour=11), stop)

        # No submissions; chase exited cleanly on stop
        mock_ingester.submit.assert_not_called()


class TestSweepBackburner:
    @pytest.mark.asyncio
    async def test_retries_and_submits_when_available(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        file = RemoteFile(
            url="http://fake/cf_000.grib2", relative_path="cf_000.grib2",
            member_type="cf", dedup_key="http://fake/cf_000.grib2",
        )
        await scheduler._sweep_backburner(run, [file], dt(hour=11), stop)

        submitted = [c.args[0].file.relative_path for c in mock_ingester.submit.call_args_list]
        assert "cf_000.grib2" in submitted

    @pytest.mark.asyncio
    async def test_exits_when_deadline_passed(self, mock_store, mock_ingester):
        config = make_config(steps=[0])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config, now=dt(hour=13))
        scheduler._head = AsyncMock(return_value=404)

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        file = RemoteFile(
            url="http://fake/cf_000.grib2", relative_path="cf_000.grib2",
            member_type="cf", dedup_key="http://fake/cf_000.grib2",
        )
        await scheduler._sweep_backburner(run, [file], dt(hour=11), stop)

        mock_ingester.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_backburner_is_noop(self, mock_store, mock_ingester):
        config = make_config(steps=[0])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        await scheduler._sweep_backburner(run, [], dt(hour=11), stop)

        mock_ingester.submit.assert_not_called()
