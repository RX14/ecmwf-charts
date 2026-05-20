"""Tests for cmc/events.py: AMQP body parsing and partition hashing."""

import hashlib
from datetime import datetime, timezone

from ecmwf_charts.cmc.events import (
    LogEvent,
    QUEUE_COUNT,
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
