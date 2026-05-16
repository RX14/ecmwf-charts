"""Tests for dwd/events.py: alda.log line parsing and DWDEventSource."""

from datetime import datetime
from unittest.mock import patch

import httpx
import pytest

from ecmwf_charts.dwd.events import DWDEventSource, LogEvent, _parse_line


# -- _parse_line --

class TestParseLine:
    """alda.log line format: ``<epoch_seconds>|<size_bytes>|<path>``."""

    def test_parses_valid_line(self):
        line = (
            "1778775453|918553|nwp/icon-d2/grib/15/t_2m/"
            "icon-d2_germany_icosahedral_single-level_2026051415_043_2d_t_2m.grib2.bz2"
        )
        ev = _parse_line(line)
        assert ev == LogEvent(
            epoch=1778775453,
            size=918553,
            path=(
                "nwp/icon-d2/grib/15/t_2m/"
                "icon-d2_germany_icosahedral_single-level_2026051415_043_2d_t_2m.grib2.bz2"
            ),
        )

    def test_strips_trailing_whitespace(self):
        """Lines coming from .splitlines() are clean, but be defensive against
        stray CR/whitespace from a Range chunk boundary."""
        assert _parse_line("1|2|foo\r") == LogEvent(epoch=1, size=2, path="foo")
        assert _parse_line("  1|2|foo  ") == LogEvent(epoch=1, size=2, path="foo")

    def test_returns_none_for_empty_line(self):
        assert _parse_line("") is None
        assert _parse_line("   ") is None

    def test_returns_none_for_too_few_fields(self):
        assert _parse_line("1|2") is None
        assert _parse_line("just one field") is None

    def test_returns_none_for_non_integer_epoch(self):
        assert _parse_line("not_a_number|123|some/path") is None

    def test_returns_none_for_non_integer_size(self):
        assert _parse_line("1778775453|not_a_size|some/path") is None

    def test_path_field_keeps_any_pipes(self):
        """Paths don't contain pipes in practice, but split limit=2 means
        any pipes in the path are preserved verbatim rather than treated
        as field separators."""
        ev = _parse_line("1|2|foo|bar|baz")
        assert ev is not None
        assert ev.path == "foo|bar|baz"


# -- DWDEventSource.events --

class _MockAlda:
    """Test helper: tracks URLs requested, returns configurable bodies, and
    handles HTTP Range requests against an in-memory log body.

    The handler is closure-friendly: tests mutate ``self.alda_log`` and
    ``self.alda_log_1`` between assertions to simulate publication
    (new lines appended) or midnight rotation (alda.log truncated)."""

    def __init__(self, alda_log: bytes = b"", alda_log_1: bytes = b""):
        self.alda_log = alda_log
        self.alda_log_1 = alda_log_1
        self.requests: list[httpx.Request] = []

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if req.url.path == "/weather/alda.log":
            return self._respond(self.alda_log, req)
        if req.url.path == "/weather/alda.log.1":
            return self._respond(self.alda_log_1, req)
        return httpx.Response(404)

    def _respond(self, body: bytes, req: httpx.Request) -> httpx.Response:
        rng = req.headers.get("range")
        if rng is None:
            return httpx.Response(200, content=body)
        # "bytes=<start>-" or "bytes=<start>-<end>"
        spec = rng.removeprefix("bytes=")
        start_str, _, end_str = spec.partition("-")
        start = int(start_str)
        if start >= len(body):
            # Real nginx returns 416 in two cases that are easy to conflate:
            #  - start > len(body): file shrank (rotation)
            #  - start == len(body): no new content (caller fully caught up)
            # The Content-Range header carries the actual size so the
            # caller can tell them apart.
            return httpx.Response(
                416, headers={"content-range": f"bytes */{len(body)}"},
            )
        end = int(end_str) if end_str else len(body)
        return httpx.Response(206, content=body[start:end])


def _line(epoch: int, size: int, path: str) -> bytes:
    return f"{epoch}|{size}|{path}\n".encode()


@pytest.mark.asyncio
async def test_cold_start_past_6h_window_reads_alda_log_only():
    """Started well past midnight UTC -> the previous day's runs are
    outside our 6h backfill window, alda.log alone covers everything we
    care about. alda.log.1 must not be requested."""
    mock = _MockAlda(
        alda_log=_line(100, 1, "nwp/icon-d2/foo") + _line(200, 2, "nwp/icon-d2/bar"),
        alda_log_1=_line(50, 99, "nwp/icon-d2/yesterday"),
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(mock.handler))
    try:
        # 8h past midnight UTC -> past the 6h window
        src = DWDEventSource(http, clock=lambda: datetime(2026, 4, 13, 8))
        events = []
        async for ev in src.events():
            events.append(ev)
            if len(events) >= 2:
                break

        assert [ev.path for ev in events] == [
            "nwp/icon-d2/foo", "nwp/icon-d2/bar",
        ]
        urls = [str(r.url) for r in mock.requests]
        assert not any("alda.log.1" in u for u in urls), \
            f"alda.log.1 must not be fetched past the 6h window, got {urls}"
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_tail_emits_appended_lines_via_range_request():
    """After cold start, the source polls alda.log on the configured
    interval. When DWD appends new lines, the next poll's Range request
    starts at our last offset and the new lines are emitted as events."""
    mock = _MockAlda(
        alda_log=_line(100, 1, "nwp/icon-d2/first"),
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(mock.handler))
    try:
        src = DWDEventSource(http, clock=lambda: datetime(2026, 4, 13, 12))
        events = []

        # Use a real async-aware sleep mock so the tail loop doesn't block.
        async def instant(_):
            # On the first sleep, simulate DWD appending two new lines
            if not getattr(instant, "fired", False):
                instant.fired = True
                mock.alda_log = mock.alda_log + (
                    _line(200, 2, "nwp/icon-d2/second")
                    + _line(300, 3, "nwp/icon-d2/third")
                )

        with patch("ecmwf_charts.dwd.events.asyncio.sleep", new=instant):
            async for ev in src.events():
                events.append(ev)
                if len(events) >= 3:
                    break

        assert [ev.path for ev in events] == [
            "nwp/icon-d2/first",
            "nwp/icon-d2/second",
            "nwp/icon-d2/third",
        ]
        # The second alda.log request must carry a Range header starting at
        # the byte count of the first body (i.e. our last offset).
        alda_reqs = [r for r in mock.requests if r.url.path == "/weather/alda.log"]
        assert len(alda_reqs) == 2
        assert "range" not in {k.lower() for k in alda_reqs[0].headers}
        first_len = len(_line(100, 1, "nwp/icon-d2/first"))
        assert alda_reqs[1].headers.get("range") == f"bytes={first_len}-"
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_no_new_content_416_is_not_a_rotation():
    """nginx returns 416 in two cases: ``offset > size`` (rotation, the
    file shrank) AND ``offset == size`` (no new content since our last
    poll, caller fully caught up). Both produce the same status code so
    the Content-Range header is the disambiguator. We must NOT treat
    ``offset == size`` as rotation -- doing so would fetch yesterday's
    alda.log.1 tail on every quiet 10s poll where DWD didn't publish."""
    mock = _MockAlda(
        alda_log=_line(100, 1, "nwp/icon-d2/initial"),
        # alda.log.1 should never be touched. Fail loudly if it is.
        alda_log_1=_line(50, 1, "nwp/icon-d2/SHOULD_NOT_APPEAR"),
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(mock.handler))
    try:
        src = DWDEventSource(http, clock=lambda: datetime(2026, 4, 13, 12))
        events = []

        # On the first sleep (after cold-start emitted "initial" and offset
        # caught up to file size), simulate "DWD eventually publishes a new
        # line a few polls later". The intervening polls all hit 416 with
        # offset == size; none of them must be treated as rotation.
        sleep_count = 0

        async def on_sleep(_):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 3:
                # After 3 quiet polls (all hitting 416), DWD finally
                # appends a new line.
                mock.alda_log = mock.alda_log + _line(200, 1, "nwp/icon-d2/finally")

        with patch("ecmwf_charts.dwd.events.asyncio.sleep", new=on_sleep):
            async for ev in src.events():
                events.append(ev)
                if len(events) >= 2:
                    break

        assert [ev.path for ev in events] == [
            "nwp/icon-d2/initial",
            "nwp/icon-d2/finally",
        ]
        # alda.log.1 must not have been fetched at all -- those quiet
        # 416s are not rotation events.
        urls = [r.url.path for r in mock.requests]
        assert "/weather/alda.log.1" not in urls, \
            f"alda.log.1 was fetched on a non-rotation 416, got requests: {urls}"
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_transient_5xx_does_not_exit_loop():
    """A non-416 error response (5xx, weird 4xx) from alda.log must not
    kill events() permanently. The poll loop logs the error and retries
    on the next iteration -- DWD's nginx occasionally hiccups, the
    server-side resilience should ride that out instead of going dark
    until the next restart."""
    initial = _line(100, 1, "nwp/icon-d2/first")
    later = _line(200, 1, "nwp/icon-d2/second")

    class _Flaky:
        def __init__(self):
            self.alda_log = initial
            self.alda_log_1 = b""
            self.fail_next = False
            self.requests: list[httpx.Request] = []

        def handler(self, req):
            self.requests.append(req)
            if req.url.path != "/weather/alda.log":
                return httpx.Response(200, content=self.alda_log_1)
            if self.fail_next:
                self.fail_next = False
                return httpx.Response(503, text="temporarily unavailable")
            rng = req.headers.get("range")
            if rng is None:
                return httpx.Response(200, content=self.alda_log)
            start = int(rng.removeprefix("bytes=").partition("-")[0])
            if start >= len(self.alda_log):
                return httpx.Response(416, headers={"content-range": f"bytes */{len(self.alda_log)}"})
            return httpx.Response(206, content=self.alda_log[start:])

    mock = _Flaky()
    http = httpx.AsyncClient(transport=httpx.MockTransport(mock.handler))
    try:
        src = DWDEventSource(http, clock=lambda: datetime(2026, 4, 13, 12))
        events = []
        sleep_count = 0

        async def on_sleep(_):
            nonlocal sleep_count
            sleep_count += 1
            if sleep_count == 1:
                mock.fail_next = True  # next poll returns 503
            elif sleep_count == 2:
                # 503 happened; on the poll AFTER that, append new content
                mock.alda_log = mock.alda_log + later

        with patch("ecmwf_charts.dwd.events.asyncio.sleep", new=on_sleep):
            async for ev in src.events():
                events.append(ev)
                if len(events) >= 2:
                    break

        # The 503 didn't kill the loop; we still got both events.
        assert [ev.path for ev in events] == [
            "nwp/icon-d2/first",
            "nwp/icon-d2/second",
        ]
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_rotation_fetches_alda_log_1_tail_then_resets_offset():
    """At midnight UTC alda.log rotates: yesterday's content moves to
    alda.log.1, alda.log starts fresh. If our last poll left
    offset=N (large), the next Range-GET against the now-tiny alda.log
    returns 416. We must then fetch alda.log.1 from offset N to capture
    entries that landed after our last poll but before rotation, then
    reset to 0 and continue with the new alda.log."""
    # Initial path is intentionally long so the offset after cold start
    # is greater than the fresh alda.log's body, ensuring the next
    # Range-GET hits 416 (the rotation signal).
    initial = _line(100, 1, "nwp/icon-d2/early_entry_with_a_long_path_segment_for_offset")
    late = _line(150, 1, "nwp/icon-d2/late_before_rotation")
    today = _line(200, 1, "nwp/icon-d2/aft")

    mock = _MockAlda(alda_log=initial)
    http = httpx.AsyncClient(transport=httpx.MockTransport(mock.handler))
    try:
        # Past 6h window so cold start doesn't pre-fetch alda.log.1.
        src = DWDEventSource(http, clock=lambda: datetime(2026, 4, 13, 12))
        events = []

        async def on_sleep(_):
            # Fire rotation exactly once, after the first cold-start fetch.
            if not getattr(on_sleep, "fired", False):
                on_sleep.fired = True
                mock.alda_log_1 = initial + late
                mock.alda_log = today

        with patch("ecmwf_charts.dwd.events.asyncio.sleep", new=on_sleep):
            async for ev in src.events():
                events.append(ev)
                if len(events) >= 3:
                    break

        assert [ev.path for ev in events] == [
            "nwp/icon-d2/early_entry_with_a_long_path_segment_for_offset",
            "nwp/icon-d2/late_before_rotation",    # alda.log.1 tail from old offset
            "nwp/icon-d2/aft",                     # fresh alda.log
        ]
    finally:
        await http.aclose()


@pytest.mark.asyncio
async def test_cold_start_within_6h_window_reads_alda_log_1_then_alda_log():
    """Started shortly after midnight UTC -> runs from yesterday's late
    init times are in alda.log.1, today's are in alda.log. Both must be
    read in order to backfill across the rotation boundary."""
    mock = _MockAlda(
        alda_log=_line(300, 1, "nwp/icon-d2/today"),
        alda_log_1=_line(200, 1, "nwp/icon-d2/yesterday"),
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(mock.handler))
    try:
        # 2h past midnight UTC -> within the 6h window
        src = DWDEventSource(http, clock=lambda: datetime(2026, 4, 13, 2))
        events = []
        async for ev in src.events():
            events.append(ev)
            if len(events) >= 2:
                break

        # alda.log.1 must be emitted before alda.log so older entries land
        # first; the office's path matcher and store dedup don't care
        # about ordering, but ordered emission keeps logs readable.
        assert [ev.path for ev in events] == [
            "nwp/icon-d2/yesterday", "nwp/icon-d2/today",
        ]
        urls = [r.url.path for r in mock.requests]
        # alda.log.1 fetched before alda.log
        assert urls.index("/weather/alda.log.1") < urls.index("/weather/alda.log")
    finally:
        await http.aclose()
