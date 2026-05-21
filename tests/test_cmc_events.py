"""Tests for cmc/events.py: AMQP body parsing, partition hashing, and the
lazy-ack pipeline (per-cycle delivery-tag tracking + background drain)."""

import asyncio
import hashlib
import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from ecmwf_charts.cmc.events import (
    LogEvent,
    QUEUE_COUNT,
    _drain_stale_acks,
    _handle_message,
    _init_of_routing_key,
    _parse_body,
    queue_for_routing_key,
    queue_name,
)


# -- _parse_body --

class TestParseBody:
    """Sarracenia v02 body format: ``{pubtime} {base_url} {relative_path}``.
    pubtime is ``YYYYMMDDhhmmss.frac`` (UTC). Size, when present, comes
    from the ``parts`` header as the second comma-separated field."""

    def test_parses_valid_body(self):
        body = (
            b"20260520190421.402 https://dd1.weather.gc.ca/ "
            b"20260520/WXO-DD/citypage_weather/BC/19/something.xml"
        )
        ev = _parse_body(body)
        assert ev is not None
        assert ev.path == "20260520/WXO-DD/citypage_weather/BC/19/something.xml"
        # pubtime is interpreted as UTC, fraction dropped to whole seconds.
        expected = int(datetime(2026, 5, 20, 19, 4, 21, tzinfo=timezone.utc).timestamp())
        assert ev.epoch == expected
        assert ev.size == 0

    def test_extracts_size_from_parts_header(self):
        body = b"20260520190421.402 https://dd1.weather.gc.ca/ some/path.xml"
        headers = {"parts": "1,35484,1,0,0"}
        ev = _parse_body(body, headers)
        assert ev is not None
        assert ev.size == 35484

    def test_returns_none_for_too_few_fields(self):
        # Body missing the path or base_url
        assert _parse_body(b"20260520190421.402 only-two") is None
        assert _parse_body(b"") is None

    def test_returns_none_for_unparseable_pubtime(self):
        # pubtime in the wrong format would crash strptime; we return
        # None rather than propagating the exception.
        assert _parse_body(b"not_a_timestamp https://x/ some/path") is None

    def test_path_field_is_third_whitespace_token(self):
        # Spaces in URLs aren't a real case but be explicit about the
        # split semantics -- third token, not "rest of body".
        body = b"20260520190421.402 https://host/ some/path/with/slashes.xml"
        ev = _parse_body(body)
        assert ev is not None
        assert ev.path == "some/path/with/slashes.xml"

    def test_ignores_garbage_parts_header(self):
        body = b"20260520190421.402 https://x/ some/path"
        # If parts is malformed, we don't crash -- size stays 0.
        ev = _parse_body(body, {"parts": "garbage"})
        assert ev is not None and ev.size == 0
        ev = _parse_body(body, {"parts": "1,not_a_number,1,0,0"})
        assert ev is not None and ev.size == 0


# -- queue_for_routing_key --

class TestQueueForRoutingKey:
    """Partition by SHA-256 of the routing key, mod N. Stable across
    Python processes (unlike built-in ``hash``), so the broker queue
    a binding lands in doesn't change between restarts."""

    def test_returns_int_in_partition_range(self):
        rk = "v02.post.20260520.WXO-DD.model_gem_global.15km.grib2.lat_lon.00.003"
        idx = queue_for_routing_key(rk)
        assert 0 <= idx < QUEUE_COUNT

    def test_deterministic_for_same_input(self):
        # Stability across calls = stability across process restarts
        # (since we use sha256, not the randomised built-in hash).
        rk = "v02.post.20260520.WXO-DD.model_gem_global.15km.grib2.lat_lon.00.003"
        a = queue_for_routing_key(rk)
        b = queue_for_routing_key(rk)
        assert a == b

    def test_different_routing_keys_can_map_to_different_partitions(self):
        # Not a uniqueness guarantee (hash collisions are possible at
        # mod N); just that the mapping isn't a constant function.
        keys = [f"v02.post.{i}.x" for i in range(50)]
        partitions = {queue_for_routing_key(k) for k in keys}
        assert len(partitions) > 1

    def test_matches_explicit_sha256_computation(self):
        # Pinning the algorithm: if anyone "optimises" the hash later,
        # existing broker-side queues would silently mis-route.
        rk = "anything"
        expected = int.from_bytes(
            hashlib.sha256(rk.encode()).digest()[:4], "big",
        ) % QUEUE_COUNT
        assert queue_for_routing_key(rk) == expected


# -- queue_name --

class TestQueueName:
    def test_includes_hostname_and_index(self):
        """The hostname segment keeps multi-deployment queues from colliding
        on the same broker, and the index makes the per-partition names
        distinct."""
        name = queue_name("myhost", 3)
        assert "myhost" in name
        assert name.endswith(".3")
        assert name.startswith("q_anonymous.subscribe.ecmwf-charts.cmc.")


# -- LogEvent dataclass shape (sanity check) --

class TestLogEvent:
    def test_frozen_and_equal_by_value(self):
        a = LogEvent(epoch=100, size=200, path="foo")
        b = LogEvent(epoch=100, size=200, path="foo")
        assert a == b
        # Frozen: tests should fail loudly if someone makes it mutable
        # downstream and a worker mutates an event mid-dispatch.
        try:
            a.path = "bar"   # type: ignore[misc]
        except Exception:
            pass
        else:
            assert False, "LogEvent should be frozen"


# -- _init_of_routing_key --

class TestInitOfRoutingKey:
    """Sarracenia v02 routing keys carry the forecast init-time as
    ``v02.post.<YYYYMMDD>.WXO-DD.<endpoint>.<HH>.<step>`` -- date at
    index 2, cycle hour as the second-to-last segment. Combining them
    gives the UTC datetime of the cycle this message's file belongs to."""

    def test_parses_gdps_routing_key(self):
        rk = "v02.post.20260520.WXO-DD.model_gem_global.15km.grib2.lat_lon.00.003"
        assert _init_of_routing_key(rk) == datetime(2026, 5, 20, 0, tzinfo=timezone.utc)

    def test_parses_geps_routing_key(self):
        # GEPS endpoint is shorter (ensemble.geps.grib2.raw) -- the
        # index-from-end of HH/step keeps the parser endpoint-agnostic.
        rk = "v02.post.20260520.WXO-DD.ensemble.geps.grib2.raw.12.240"
        assert _init_of_routing_key(rk) == datetime(2026, 5, 20, 12, tzinfo=timezone.utc)

    def test_returned_datetime_is_utc_aware(self):
        # tzinfo must be set; naive datetimes silently mis-compare against
        # ``datetime.now(timezone.utc)`` in the drain task.
        dt = _init_of_routing_key("v02.post.20260520.WXO-DD.x.y.06.003")
        assert dt is not None and dt.tzinfo == timezone.utc

    def test_returns_none_for_non_v02_post_prefix(self):
        # Defensive: the broker only sends v02.post.* under our bindings,
        # but the function shouldn't crash on a stray non-conforming key.
        assert _init_of_routing_key("v01.post.20260520.x.y.00.003") is None
        assert _init_of_routing_key("v02.delete.20260520.x.y.00.003") is None

    def test_returns_none_for_too_few_segments(self):
        assert _init_of_routing_key("v02.post.20260520") is None
        assert _init_of_routing_key("v02.post.20260520.WXO-DD.x") is None

    def test_returns_none_for_invalid_date(self):
        assert _init_of_routing_key("v02.post.not_a_date.WXO-DD.x.y.00.003") is None
        # Out-of-range month
        assert _init_of_routing_key("v02.post.20261320.WXO-DD.x.y.00.003") is None

    def test_returns_none_for_invalid_hour(self):
        assert _init_of_routing_key("v02.post.20260520.WXO-DD.x.y.ZZ.003") is None
        assert _init_of_routing_key("v02.post.20260520.WXO-DD.x.y.25.003") is None

    def test_returns_none_for_empty_string(self):
        assert _init_of_routing_key("") is None


# -- _drain_stale_acks --

class TestDrainStaleAcks:
    """Background drain walks ``latest_per_init`` and acks every cycle
    whose init-time is older than ``max_age``. ``multiple=True`` sweeps
    all unacked tags up to that cycle's latest in a single broker op."""

    @pytest.mark.asyncio
    async def test_acks_cycle_older_than_max_age(self):
        channel = MagicMock()
        channel.basic_ack = AsyncMock()
        init = datetime(2026, 5, 20, 0, tzinfo=timezone.utc)
        latest = {init: 42}
        now = init + timedelta(hours=14)
        await _drain_stale_acks(channel, latest, now, timedelta(hours=13))
        channel.basic_ack.assert_awaited_once_with(delivery_tag=42, multiple=True)
        assert init not in latest

    @pytest.mark.asyncio
    async def test_leaves_cycle_younger_than_max_age(self):
        channel = MagicMock()
        channel.basic_ack = AsyncMock()
        init = datetime(2026, 5, 20, 0, tzinfo=timezone.utc)
        latest = {init: 42}
        now = init + timedelta(hours=12)
        await _drain_stale_acks(channel, latest, now, timedelta(hours=13))
        channel.basic_ack.assert_not_awaited()
        assert latest == {init: 42}

    @pytest.mark.asyncio
    async def test_acks_only_stale_when_mixed(self):
        channel = MagicMock()
        channel.basic_ack = AsyncMock()
        old = datetime(2026, 5, 19, 12, tzinfo=timezone.utc)
        new = datetime(2026, 5, 20, 0, tzinfo=timezone.utc)
        # old is 25h old, new is 13h old; max_age=13h means strictly older
        # than 13h gets acked, equal-to does not.
        latest = {old: 10, new: 50}
        now = new + timedelta(hours=13)
        await _drain_stale_acks(channel, latest, now, timedelta(hours=13))
        channel.basic_ack.assert_awaited_once_with(delivery_tag=10, multiple=True)
        assert new in latest and old not in latest

    @pytest.mark.asyncio
    async def test_acks_each_stale_cycle_independently(self):
        channel = MagicMock()
        channel.basic_ack = AsyncMock()
        c1 = datetime(2026, 5, 18, 0, tzinfo=timezone.utc)
        c2 = datetime(2026, 5, 18, 12, tzinfo=timezone.utc)
        latest = {c1: 100, c2: 200}
        now = c2 + timedelta(hours=14)
        await _drain_stale_acks(channel, latest, now, timedelta(hours=13))
        # Two separate cycles -> two ack calls, each multiple=True.
        # multiple=True on tag 200 alone would in principle subsume tag 100,
        # but we keep them separate so the log line names each cycle.
        assert channel.basic_ack.await_count == 2
        tags_acked = {c.kwargs["delivery_tag"] for c in channel.basic_ack.await_args_list}
        assert tags_acked == {100, 200}
        assert latest == {}

    @pytest.mark.asyncio
    async def test_logs_on_each_ack(self, caplog):
        """Operator visibility: every cycle we ack should log so it's
        traceable in journald why a forecast vanished from the broker."""
        channel = MagicMock()
        channel.basic_ack = AsyncMock()
        init = datetime(2026, 5, 20, 0, tzinfo=timezone.utc)
        latest = {init: 42}
        now = init + timedelta(hours=14)
        with caplog.at_level(logging.INFO, logger="ecmwf_charts.cmc.events"):
            await _drain_stale_acks(channel, latest, now, timedelta(hours=13))
        # Log line should mention the cycle so the operator can grep for it.
        assert any("2026-05-20" in r.getMessage() and "00" in r.getMessage()
                   for r in caplog.records)

    @pytest.mark.asyncio
    async def test_keeps_entry_when_ack_fails(self, caplog):
        """A broker hiccup mid-ack should not lose the entry -- the next
        drain pass will retry. Otherwise the messages stay forever
        unacked in the broker queue."""
        channel = MagicMock()
        channel.basic_ack = AsyncMock(side_effect=RuntimeError("broker hiccup"))
        init = datetime(2026, 5, 20, 0, tzinfo=timezone.utc)
        latest = {init: 42}
        now = init + timedelta(hours=14)
        with caplog.at_level(logging.WARNING, logger="ecmwf_charts.cmc.events"):
            await _drain_stale_acks(channel, latest, now, timedelta(hours=13))
        assert init in latest
        assert any("ack" in r.getMessage().lower() and "fail" in r.getMessage().lower()
                   for r in caplog.records)


# -- _handle_message --

def _fake_msg(*, body: bytes, routing_key: str, delivery_tag: int,
              headers: dict | None = None):
    """Construct a duck-typed aio-pika IncomingMessage for handler tests --
    we only need the fields ``_handle_message`` touches."""
    msg = MagicMock()
    msg.body = body
    msg.routing_key = routing_key
    msg.delivery_tag = delivery_tag
    msg.headers = headers or {}
    msg.ack = AsyncMock()
    return msg


_VALID_RK = "v02.post.20260520.WXO-DD.model_gem_global.15km.grib2.lat_lon.00.003"
_VALID_BODY = (
    b"20260520190421.402 https://dd1.weather.gc.ca/ "
    b"20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/003/CMC_glb_TMP_TGL_2_latlon.15x.15_2026052000_P003.grib2"
)


class TestHandleMessage:
    """``_handle_message`` is the per-message side of the lazy-ack
    pipeline: parse, identify the cycle, record the latest delivery_tag,
    enqueue the event for downstream consumption. Acks happen in the
    drain task; this handler only acks immediately for messages with no
    replay value (unparseable bodies or non-forecast routing shapes)."""

    @pytest.mark.asyncio
    async def test_records_latest_tag_in_per_init_dict(self):
        latest: dict[datetime, int] = {}
        inbox: asyncio.Queue = asyncio.Queue()
        stats = {"received": 0, "skipped": 0}
        msg = _fake_msg(body=_VALID_BODY, routing_key=_VALID_RK, delivery_tag=99)
        await _handle_message(msg, latest, inbox, stats)
        assert latest == {datetime(2026, 5, 20, 0, tzinfo=timezone.utc): 99}
        # Not acked individually -- the drain task owns acks for live data.
        msg.ack.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_overwrites_tag_for_same_cycle(self):
        """Successive messages from the same cycle keep advancing the
        recorded tag forward -- we only need the largest tag to issue
        a single ack(multiple=True) covering the whole cycle later."""
        latest: dict[datetime, int] = {}
        inbox: asyncio.Queue = asyncio.Queue()
        stats = {"received": 0, "skipped": 0}
        for tag in (10, 11, 17):
            await _handle_message(
                _fake_msg(body=_VALID_BODY, routing_key=_VALID_RK, delivery_tag=tag),
                latest, inbox, stats,
            )
        assert latest == {datetime(2026, 5, 20, 0, tzinfo=timezone.utc): 17}

    @pytest.mark.asyncio
    async def test_separate_cycles_tracked_separately(self):
        """Two distinct cycles get distinct entries; one's progression
        doesn't bump the other."""
        latest: dict[datetime, int] = {}
        inbox: asyncio.Queue = asyncio.Queue()
        stats = {"received": 0, "skipped": 0}
        rk_00 = "v02.post.20260520.WXO-DD.model_gem_global.15km.grib2.lat_lon.00.003"
        rk_12 = "v02.post.20260520.WXO-DD.model_gem_global.15km.grib2.lat_lon.12.003"
        body_12 = _VALID_BODY.replace(b"2026052000", b"2026052012")
        await _handle_message(_fake_msg(body=_VALID_BODY, routing_key=rk_00, delivery_tag=5),
                              latest, inbox, stats)
        await _handle_message(_fake_msg(body=body_12, routing_key=rk_12, delivery_tag=99),
                              latest, inbox, stats)
        assert latest == {
            datetime(2026, 5, 20, 0, tzinfo=timezone.utc): 5,
            datetime(2026, 5, 20, 12, tzinfo=timezone.utc): 99,
        }

    @pytest.mark.asyncio
    async def test_acks_immediately_unparseable_body(self):
        """Garbage bodies have no replay value -- ack on the spot and
        never enter the per-cycle tracker, so the drain task doesn't
        accumulate dict entries for messages that contribute nothing."""
        latest: dict[datetime, int] = {}
        inbox: asyncio.Queue = asyncio.Queue()
        stats = {"received": 0, "skipped": 0}
        msg = _fake_msg(body=b"garbage", routing_key=_VALID_RK, delivery_tag=99)
        await _handle_message(msg, latest, inbox, stats)
        msg.ack.assert_awaited_once()
        assert latest == {}
        assert stats["skipped"] == 1
        assert stats["received"] == 0

    @pytest.mark.asyncio
    async def test_acks_immediately_unrecognized_routing_key(self):
        """Status pings / non-forecast keys also have no cycle identity --
        same logic as unparseable bodies."""
        latest: dict[datetime, int] = {}
        inbox: asyncio.Queue = asyncio.Queue()
        stats = {"received": 0, "skipped": 0}
        msg = _fake_msg(body=_VALID_BODY, routing_key="v02.post.x", delivery_tag=99)
        await _handle_message(msg, latest, inbox, stats)
        msg.ack.assert_awaited_once()
        assert latest == {}

    @pytest.mark.asyncio
    async def test_enqueues_event_to_inbox(self):
        """The parsed LogEvent must reach the inbox so the dispatch loop
        sees it -- the ack pipeline is orthogonal to event delivery."""
        latest: dict[datetime, int] = {}
        inbox: asyncio.Queue = asyncio.Queue()
        stats = {"received": 0, "skipped": 0}
        msg = _fake_msg(body=_VALID_BODY, routing_key=_VALID_RK, delivery_tag=1)
        await _handle_message(msg, latest, inbox, stats)
        assert inbox.qsize() == 1
        ev = await inbox.get()
        assert isinstance(ev, LogEvent)
        assert ev.path.endswith(".grib2")

    @pytest.mark.asyncio
    async def test_increments_received_counter(self):
        latest: dict[datetime, int] = {}
        inbox: asyncio.Queue = asyncio.Queue()
        stats = {"received": 0, "skipped": 0}
        msg = _fake_msg(body=_VALID_BODY, routing_key=_VALID_RK, delivery_tag=1)
        await _handle_message(msg, latest, inbox, stats)
        assert stats["received"] == 1
        assert stats["skipped"] == 0
