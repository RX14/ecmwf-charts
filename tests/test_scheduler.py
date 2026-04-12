"""Tests for the scheduler module.

Pure scheduling functions are tested directly.
Scheduler class methods use an injectable clock and mocked HTTP/store.
"""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ecmwf_charts.scheduler import (
    AIFS_ENS,
    ProductConfig,
    Scheduler,
    build_url,
    deadline_for,
    next_scheduled,
    startup_init_time,
)
from ecmwf_charts.store import MemberType, Run


# -- Helpers --

HOURS = [0, 6, 12, 18]
DELAY = 300  # earliest_release_minutes


def dt(year=2026, month=4, day=10, hour=0, minute=0):
    return datetime(year, month, day, hour, minute)


# -- startup_init_time --

class TestStartupInitTime:
    def test_morning_picks_previous_day_18z(self):
        # 00:30 UTC — yesterday 18z earliest release = 23:00 yesterday, past
        now = dt(hour=0, minute=30)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(day=9, hour=18)

    def test_after_00z_release(self):
        # 06:00 UTC — 00z earliest release at 05:00
        now = dt(hour=6)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(hour=0)

    def test_after_06z_release(self):
        # 12:00 UTC — 06z earliest release at 11:00
        now = dt(hour=12)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(hour=6)

    def test_after_12z_release(self):
        # 18:00 UTC — 12z earliest release at 17:00
        now = dt(hour=18)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(hour=12)

    def test_after_18z_release(self):
        # 00:30 next day — 18z earliest release at 23:00
        now = dt(day=11, hour=0, minute=30)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(day=10, hour=18)

    def test_exactly_at_release_time(self):
        # 05:00 exactly — 00z just released
        now = dt(hour=5)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(hour=0)

    def test_just_before_release(self):
        # 04:59 — 00z not released yet, falls back to yesterday 18z
        now = dt(hour=4, minute=59)
        result = startup_init_time(now, make_config(run_hours=HOURS))
        assert result == dt(day=9, hour=18)

    def test_nothing_released_returns_next_future(self):
        # Very early — yesterday 18z release = day 9 23:00
        # 22:59 on day 9 < 23:00 → not released
        # Yesterday 12z release = day 9 17:00 → released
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
        # 06z earliest release = 06:00 + 5h = 11:00
        result = deadline_for(dt(hour=0), make_config(run_hours=HOURS))
        assert result == dt(hour=11)

    def test_18z_deadline_wraps_to_next_day(self):
        # Next run is 00z next day, earliest release = 00:00+1d + 5h = 05:00+1d
        result = deadline_for(dt(hour=18), make_config(run_hours=HOURS))
        assert result == dt(day=11, hour=5)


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


# -- Scheduler (async tests with mocked deps) --

def make_config(**overrides):
    defaults = dict(
        name="test-model",
        model="test-model",
        params=["2t"],
        steps=[0, 6, 12],
        run_hours=[0, 12],
        earliest_release_minutes=300,
        initial_detect_interval_seconds=300,
        detect_interval_seconds=300,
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
    return MagicMock()


def make_scheduler(store, ingester, config=None, now=None):
    config = config or make_config()
    clock_time = now or dt(hour=7)
    scheduler = Scheduler(store, ingester, config, http=MagicMock(), clock=lambda: clock_time)
    return scheduler


class TestDetect:
    @pytest.mark.asyncio
    async def test_returns_true_on_200(self, mock_store, mock_ingester):
        scheduler = make_scheduler(mock_store, mock_ingester)
        scheduler._head = AsyncMock(return_value=200)

        run = Run(model="test-model", init_time=dt(hour=0))
        dl = dt(hour=11)
        stop = asyncio.Event()

        result = await scheduler._detect(run, dl, stop)
        assert result is True

    @pytest.mark.asyncio
    async def test_returns_false_past_deadline(self, mock_store, mock_ingester):
        scheduler = make_scheduler(mock_store, mock_ingester, now=dt(hour=13))
        scheduler._head = AsyncMock(return_value=404)

        run = Run(model="test-model", init_time=dt(hour=0))
        dl = dt(hour=11)
        stop = asyncio.Event()

        result = await scheduler._detect(run, dl, stop)
        assert result is False

    @pytest.mark.asyncio
    async def test_returns_false_on_stop(self, mock_store, mock_ingester):
        scheduler = make_scheduler(mock_store, mock_ingester)
        scheduler._head = AsyncMock(return_value=404)

        run = Run(model="test-model", init_time=dt(hour=0))
        dl = dt(hour=11)
        stop = asyncio.Event()
        stop.set()

        result = await scheduler._detect(run, dl, stop)
        assert result is False


    @pytest.mark.asyncio
    async def test_exponential_backoff(self, mock_store, mock_ingester):
        """Interval doubles from initial until it hits detect_interval_seconds."""
        config = make_config(initial_detect_interval_seconds=30, detect_interval_seconds=300)
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)

        # 404 four times, then 200 on the fifth
        scheduler._head = AsyncMock(side_effect=[404, 404, 404, 404, 200])

        run = Run(model="test-model", init_time=dt(hour=0))
        dl = dt(hour=11)
        stop = asyncio.Event()

        with patch("asyncio.wait_for", side_effect=asyncio.TimeoutError) as mock_wait:
            result = await scheduler._detect(run, dl, stop)

        assert result is True
        # Intervals: 30, 60, 120, 240 (four waits before the fifth HEAD returns 200)
        timeouts = [call.kwargs.get("timeout") or call.args[1] for call in mock_wait.call_args_list]
        assert timeouts == [30, 60, 120, 240]

    @pytest.mark.asyncio
    async def test_backoff_caps_at_detect_interval(self, mock_store, mock_ingester):
        """Once doubled past detect_interval_seconds, it stays capped."""
        config = make_config(initial_detect_interval_seconds=100, detect_interval_seconds=300)
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)

        scheduler._head = AsyncMock(side_effect=[404, 404, 404, 404, 200])

        run = Run(model="test-model", init_time=dt(hour=0))
        dl = dt(hour=11)
        stop = asyncio.Event()

        with patch("asyncio.wait_for", side_effect=asyncio.TimeoutError) as mock_wait:
            result = await scheduler._detect(run, dl, stop)

        assert result is True
        # 100, 200, 300 (capped), 300 (capped)
        timeouts = [call.kwargs.get("timeout") or call.args[1] for call in mock_wait.call_args_list]
        assert timeouts == [100, 200, 300, 300]

    @pytest.mark.asyncio
    async def test_flat_interval_when_initial_equals_max(self, mock_store, mock_ingester):
        """AIFS-style: initial == max means no backoff."""
        config = make_config(initial_detect_interval_seconds=300, detect_interval_seconds=300)
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)

        scheduler._head = AsyncMock(side_effect=[404, 404, 200])

        run = Run(model="test-model", init_time=dt(hour=0))
        dl = dt(hour=11)
        stop = asyncio.Event()

        with patch("asyncio.wait_for", side_effect=asyncio.TimeoutError) as mock_wait:
            result = await scheduler._detect(run, dl, stop)

        assert result is True
        timeouts = [call.kwargs.get("timeout") or call.args[1] for call in mock_wait.call_args_list]
        assert timeouts == [300, 300]


class TestStepsFor:
    def test_list_returns_same_for_any_hour(self):
        config = make_config(steps=[0, 6, 12])
        assert config.steps_for(0) == [0, 6, 12]
        assert config.steps_for(12) == [0, 6, 12]

    def test_dict_returns_per_hour(self):
        config = make_config(steps={0: [0, 6, 12], 6: [0, 6]})
        assert config.steps_for(0) == [0, 6, 12]
        assert config.steps_for(6) == [0, 6]


class TestChase:
    """Chase tests mock _sweep_backburner to avoid real asyncio sleeps.
    The sweep is tested separately."""

    @pytest.mark.asyncio
    async def test_skips_already_downloaded(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)
        scheduler._sweep_backburner = AsyncMock()

        def fake_get_grib_files(run, steps=None, **kwargs):
            if steps == [0]:
                return [MagicMock(), MagicMock()]
            return []
        mock_store.get_grib_files.side_effect = fake_get_grib_files

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=11), stop)

        submitted_steps = {call.args[0].step for call in mock_ingester.submit.call_args_list}
        assert 0 not in submitted_steps
        assert 6 in submitted_steps

    @pytest.mark.asyncio
    async def test_backburns_missing_step_when_next_exists(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6, 12])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config, now=dt(hour=8))
        scheduler._sweep_backburner = AsyncMock()

        async def fake_head(url):
            if "-0h-" in url:
                return 404
            return 200
        scheduler._head = fake_head

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=11), stop)

        submitted_steps = {call.args[0].step for call in mock_ingester.submit.call_args_list}
        assert 6 in submitted_steps
        assert 12 in submitted_steps

        sweep_call = scheduler._sweep_backburner.call_args
        assert 0 in sweep_call.args[1]

    @pytest.mark.asyncio
    async def test_step_exception_backburns(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()

        async def flaky_head(url):
            if "-0h-" in url:
                raise RuntimeError("boom")
            return 200
        scheduler._head = flaky_head

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=11), stop)

        submitted_steps = {call.args[0].step for call in mock_ingester.submit.call_args_list}
        assert 6 in submitted_steps

        sweep_call = scheduler._sweep_backburner.call_args
        assert 0 in sweep_call.args[1]

    @pytest.mark.asyncio
    async def test_submits_available_types_independently(self, mock_store, mock_ingester):
        config = make_config(steps=[0])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._sweep_backburner = AsyncMock()

        async def partial_head(url):
            if "-cf." in url:
                return 200
            return 404
        scheduler._head = partial_head

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        async def stop_soon():
            await asyncio.sleep(0.01)
            stop.set()
        asyncio.create_task(stop_soon())

        await scheduler._chase(run, dt(hour=11), stop)

        submitted = [(c.args[0].step, c.args[0].member_type) for c in mock_ingester.submit.call_args_list]
        assert (0, MemberType.CF) in submitted
        assert (0, MemberType.PF) not in submitted

        sweep_call = scheduler._sweep_backburner.call_args
        assert 0 in sweep_call.args[1]

    @pytest.mark.asyncio
    async def test_deadline_exits_without_submitting(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config, now=dt(hour=13))
        scheduler._head = AsyncMock(return_value=200)

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=11), stop)

        mock_ingester.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_all_available_steps_submitted(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)
        scheduler._sweep_backburner = AsyncMock()

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        await scheduler._chase(run, dt(hour=11), stop)

        submitted_steps = {call.args[0].step for call in mock_ingester.submit.call_args_list}
        assert submitted_steps == {0, 6}


class TestSweepBackburner:
    @pytest.mark.asyncio
    async def test_retries_and_submits_when_available(self, mock_store, mock_ingester):
        config = make_config(steps=[0, 6])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)
        scheduler._head = AsyncMock(return_value=200)

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        await scheduler._sweep_backburner(run, [0], dt(hour=11), stop)

        submitted_steps = {call.args[0].step for call in mock_ingester.submit.call_args_list}
        assert 0 in submitted_steps

    @pytest.mark.asyncio
    async def test_exits_when_deadline_passed(self, mock_store, mock_ingester):
        config = make_config(steps=[0])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config, now=dt(hour=13))
        scheduler._head = AsyncMock(return_value=404)

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        await scheduler._sweep_backburner(run, [0], dt(hour=11), stop)

        mock_ingester.submit.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_backburner_is_noop(self, mock_store, mock_ingester):
        config = make_config(steps=[0])
        scheduler = make_scheduler(mock_store, mock_ingester, config=config)

        run = Run(model="test-model", init_time=dt(hour=0))
        stop = asyncio.Event()

        await scheduler._sweep_backburner(run, [], dt(hour=11), stop)

        mock_ingester.submit.assert_not_called()
