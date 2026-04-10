"""Tests for the scheduler module.

Pure scheduling functions are tested directly.
Scheduler class methods use an injectable clock and mocked HTTP/store.
"""

import asyncio
import math
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ecmwf_charts.scheduler import (
    AIFS_ENS,
    ProductConfig,
    Scheduler,
    build_url,
    deadline_for,
    log_backoff_interval,
    next_scheduled,
    startup_init_time,
    step_release_time,
)
from ecmwf_charts.store import MemberType, Run, Status


# -- Helpers --

HOURS = [0, 6, 12, 18]
DELAY = 400  # minutes


def dt(year=2026, month=4, day=10, hour=0, minute=0):
    return datetime(year, month, day, hour, minute)


# -- startup_init_time --

class TestStartupInitTime:
    def test_morning_picks_previous_day_18z(self):
        # 02:00 UTC — latest release is yesterday 18z (released 00:40 today)
        now = dt(hour=2)
        result = startup_init_time(now, HOURS, DELAY)
        assert result == dt(day=9, hour=18)

    def test_after_00z_release(self):
        # 07:00 UTC — 00z released at 06:40
        now = dt(hour=7)
        result = startup_init_time(now, HOURS, DELAY)
        assert result == dt(hour=0)

    def test_after_06z_release(self):
        # 13:00 UTC — 06z released at 12:40
        now = dt(hour=13)
        result = startup_init_time(now, HOURS, DELAY)
        assert result == dt(hour=6)

    def test_after_12z_release(self):
        # 19:00 UTC — 12z released at 18:40
        now = dt(hour=19)
        result = startup_init_time(now, HOURS, DELAY)
        assert result == dt(hour=12)

    def test_after_18z_release(self):
        # 01:15 next day — 18z released at 00:40
        now = dt(day=11, hour=1, minute=15)
        result = startup_init_time(now, HOURS, DELAY)
        assert result == dt(day=10, hour=18)

    def test_exactly_at_release_time(self):
        # 06:40 exactly — 00z just released
        now = dt(hour=6, minute=40)
        result = startup_init_time(now, HOURS, DELAY)
        assert result == dt(hour=0)

    def test_just_before_release(self):
        # 06:39 — 00z not yet released, falls back to yesterday 18z
        now = dt(hour=6, minute=39)
        result = startup_init_time(now, HOURS, DELAY)
        assert result == dt(day=9, hour=18)

    def test_nothing_released_returns_next_future(self):
        # Very early, nothing released yet (edge case: first run ever)
        now = dt(day=9, hour=0, minute=30)
        result = startup_init_time(now, HOURS, DELAY)
        # Yesterday 18z release = day 8 18:00 + 6h40m = day 9 00:40
        # 00:30 < 00:40 so not released yet
        # Yesterday 12z release = day 8 12:00 + 6h40m = day 8 18:40
        # 00:30 on day 9 > 18:40 on day 8 → released
        assert result == dt(day=8, hour=12)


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
        # 06z release = 06:00 + 6h40m = 12:40
        result = deadline_for(dt(hour=0), HOURS, DELAY)
        assert result == dt(hour=12, minute=40)

    def test_18z_deadline_wraps_to_next_day(self):
        # Next run is 00z next day, release = 00:00+1d + 6h40m = 06:40+1d
        result = deadline_for(dt(hour=18), HOURS, DELAY)
        assert result == dt(day=11, hour=6, minute=40)


# -- step_release_time --

class TestStepReleaseTime:
    def test_first_step(self):
        release = dt(hour=6, minute=40)
        assert step_release_time(release, 0, 60) == release

    def test_tenth_step(self):
        release = dt(hour=6, minute=40)
        result = step_release_time(release, 10, 60)
        assert result == dt(hour=6, minute=50)


# -- build_url --

class TestBuildUrl:
    def test_aifs_ens_cf(self):
        url = build_url(AIFS_ENS, dt(hour=0), step=0, url_type="cf")
        assert url == (
            "https://data.ecmwf.int/forecasts/20260410/00z/aifs-ens/0p25/enfo/"
            "20260410000000-0h-enfo-cf.grib2"
        )

    def test_aifs_ens_pf_step_24(self):
        url = build_url(AIFS_ENS, dt(hour=12), step=24, url_type="pf")
        assert url == (
            "https://data.ecmwf.int/forecasts/20260410/12z/aifs-ens/0p25/enfo/"
            "20260410120000-24h-enfo-pf.grib2"
        )


# -- log_backoff_interval --

class TestLogBackoffInterval:
    def test_first_attempt(self):
        assert log_backoff_interval(30, 1) == 30.0  # ln(1) = 0

    def test_grows_logarithmically(self):
        i5 = log_backoff_interval(30, 5)
        i10 = log_backoff_interval(30, 10)
        i50 = log_backoff_interval(30, 50)
        assert 30 < i5 < i10 < i50

    def test_never_exceeds_reasonable_bound(self):
        # Even at attempt 1000, interval should be well under 5 minutes
        assert log_backoff_interval(30, 1000) < 300


# -- Scheduler (async tests with mocked deps) --

def make_config(**overrides):
    defaults = dict(
        model="test-model",
        params=["2t"],
        steps=[0, 6, 12],
        run_hours=[0, 12],
        expected_delay_minutes=400,
        step_cadence_seconds=60,
        stream="enfo",
        member_types=["cf", "pf"],
    )
    defaults.update(overrides)
    return ProductConfig(**defaults)


@pytest.fixture
def mock_store():
    store = MagicMock()
    store.get_grib_files.return_value = []
    store.get_available_steps.return_value = []
    store.list_runs.return_value = []
    return store


@pytest.fixture
def mock_ingester():
    ingester = MagicMock()
    ingester.submit = AsyncMock()
    return ingester


def make_scheduler(store, ingester, config=None, now=None):
    config = config or make_config()
    clock_time = now or dt(hour=7)
    scheduler = Scheduler(store, ingester, config, clock=lambda: clock_time)
    scheduler._http = MagicMock()
    return scheduler


class TestDetect:
    @pytest.mark.asyncio
    async def test_returns_true_on_200(self, mock_store, mock_ingester):
        scheduler = make_scheduler(mock_store, mock_ingester)
        scheduler._head = AsyncMock(return_value=200)

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        dl = dt(hour=12, minute=40)
        stop = asyncio.Event()

        result = await scheduler._detect(run, dl, stop)
        assert result is True

    @pytest.mark.asyncio
    async def test_returns_false_past_deadline(self, mock_store, mock_ingester):
        # Clock is already past deadline
        scheduler = make_scheduler(mock_store, mock_ingester, now=dt(hour=13))
        scheduler._head = AsyncMock(return_value=404)

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        dl = dt(hour=12, minute=40)
        stop = asyncio.Event()

        result = await scheduler._detect(run, dl, stop)
        assert result is False

    @pytest.mark.asyncio
    async def test_returns_false_on_stop(self, mock_store, mock_ingester):
        scheduler = make_scheduler(mock_store, mock_ingester)
        scheduler._head = AsyncMock(return_value=404)

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        dl = dt(hour=12, minute=40)
        stop = asyncio.Event()
        stop.set()

        result = await scheduler._detect(run, dl, stop)
        assert result is False


class TestChase:
    """Chase tests mock _sweep_backburner to avoid real asyncio sleeps.
    The sweep is tested separately."""

    @pytest.mark.asyncio
    async def test_skips_already_downloaded(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)
        scheduler._sweep_backburner = AsyncMock()

        # Step 0 already downloaded (both cf and pf)
        def fake_get_grib_files(run, steps=None, **kwargs):
            if steps == [0]:
                return [MagicMock(), MagicMock()]  # 2 files = both member types
            return []
        mock_store.get_grib_files.side_effect = fake_get_grib_files
        mock_store.get_available_steps.return_value = [0, 6]

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=6, minute=40), dt(hour=12, minute=40), stop)

        # Only step 6 should have been submitted (step 0 skipped)
        submitted_steps = {call.args[0].step for call in mock_ingester.submit.call_args_list}
        assert 0 not in submitted_steps
        assert 6 in submitted_steps

    @pytest.mark.asyncio
    async def test_backburns_missing_step_when_next_exists(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6, 12])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config, now=dt(hour=8))
        scheduler._sweep_backburner = AsyncMock()
        mock_store.get_available_steps.return_value = [6, 12]

        async def fake_head(url):
            if "-0h-" in url:
                return 404
            return 200
        scheduler._head = fake_head

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=6, minute=40), dt(hour=12, minute=40), stop)

        # Steps 6 and 12 should have been submitted
        submitted_steps = {call.args[0].step for call in mock_ingester.submit.call_args_list}
        assert 6 in submitted_steps
        assert 12 in submitted_steps

        # Step 0 should have been passed to the sweep
        sweep_call = scheduler._sweep_backburner.call_args
        backburner_arg = sweep_call.args[1]
        assert 0 in backburner_arg

    @pytest.mark.asyncio
    async def test_step_exception_backburns(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()
        mock_store.get_available_steps.return_value = [6]

        async def flaky_head(url):
            if "-0h-" in url:
                raise RuntimeError("boom")
            return 200
        scheduler._head = flaky_head

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=6, minute=40), dt(hour=12, minute=40), stop)

        # Step 6 should still have been submitted
        submitted_steps = {call.args[0].step for call in mock_ingester.submit.call_args_list}
        assert 6 in submitted_steps

        # Step 0 should have been backburned
        sweep_call = scheduler._sweep_backburner.call_args
        assert 0 in sweep_call.args[1]

    @pytest.mark.asyncio
    async def test_submits_available_types_independently(self, mock_store, mock_ingester):
        config = make_config(steps=[0])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()
        mock_store.get_available_steps.return_value = []

        # cf available, pf not
        async def partial_head(url):
            if "-cf." in url:
                return 200
            return 404
        scheduler._head = partial_head

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        stop = asyncio.Event()

        # Set stop after a tiny delay to break the retry loop's wait_for
        async def stop_soon():
            await asyncio.sleep(0.01)
            stop.set()
        asyncio.create_task(stop_soon())

        await scheduler._chase(run, dt(hour=6, minute=40), dt(hour=12, minute=40), stop)

        # cf should have been submitted, pf should not
        submitted = [(c.args[0].step, c.args[0].member_type) for c in mock_ingester.submit.call_args_list]
        assert (0, MemberType.CF) in submitted
        assert (0, MemberType.PF) not in submitted

        # Step should be backburned (pf still missing)
        sweep_call = scheduler._sweep_backburner.call_args
        assert 0 in sweep_call.args[1]

    @pytest.mark.asyncio
    async def test_marks_failed_when_steps_missing(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        # Clock past deadline — main loop exits immediately, sweep is no-op
        scheduler = make_scheduler(mock_store, mock_ingester, config=config, now=dt(hour=13))
        scheduler._head = AsyncMock(return_value=404)
        mock_store.get_available_steps.return_value = []

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=6, minute=40), dt(hour=12, minute=40), stop)

        mock_store.update_run_status.assert_called_with(run, Status.FAILED)

    @pytest.mark.asyncio
    async def test_complete_when_all_present(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)
        scheduler._sweep_backburner = AsyncMock()
        mock_store.get_available_steps.return_value = [0, 6]

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=6, minute=40), dt(hour=12, minute=40), stop)

        # Should NOT be marked as failed
        for call in mock_store.update_run_status.call_args_list:
            assert call.args[1] != Status.FAILED


class TestSweepBackburner:
    @pytest.mark.asyncio
    async def test_retries_and_submits_when_available(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        stop = asyncio.Event()

        await scheduler._sweep_backburner(run, [0], dt(hour=12, minute=40), stop)

        submitted_steps = {call.args[0].step for call in mock_ingester.submit.call_args_list}
        assert 0 in submitted_steps

    @pytest.mark.asyncio
    async def test_exits_when_deadline_passed(self, mock_store, mock_ingester):
        config = make_config(steps=[0])
        # Clock is past deadline
        scheduler = make_scheduler(mock_store, mock_ingester, config=config, now=dt(hour=13))
        scheduler._head = AsyncMock(return_value=404)

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        stop = asyncio.Event()

        # Should return immediately since clock > deadline
        await scheduler._sweep_backburner(run, [0], dt(hour=12, minute=40), stop)

        mock_ingester.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_backburner_is_noop(self, mock_store, mock_ingester):
        config = make_config(steps=[0])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)

        run = Run(model="test-model", init_time=dt(hour=0), status=Status.PENDING)
        stop = asyncio.Event()

        await scheduler._sweep_backburner(run, [], dt(hour=12, minute=40), stop)

        mock_ingester.submit.assert_not_called()
