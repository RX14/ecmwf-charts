"""DWD alda.log event source.

The DWDEventSource tails ``https://opendata.dwd.de/weather/alda.log``
using HTTP Range requests, yielding a ``LogEvent`` per parsed line
forever. The log is DWD's full publication firehose -- every file
published by the open-data system shows up here, so subscribers
filter for the paths they care about via ``Source.path_to_remote_file``.

Lifecycle:

* **Cold start.** Full GET of ``alda.log``. If we're within
  ``ALDA1_WINDOW_HOURS`` of midnight UTC, we *also* fetch ``alda.log.1``
  first -- the previous day's log -- because runs straddling midnight
  have their early entries in the rotated file.

* **Tail.** Every ``POLL_INTERVAL`` seconds, Range-GET the bytes after
  the last offset. New lines are emitted as events.

* **Rotation.** When the next poll finds ``Content-Length < last_offset``
  the file has rotated at midnight. Fetch the tail of ``alda.log.1``
  from ``last_offset`` to capture entries that landed after our last
  poll but before rotation, then reset offset to 0 and continue with
  the new ``alda.log``.

The event source is HTTP-only -- it does not know about RemoteFiles or
products. Translating a published path into a downloadable file is the
Source classes' job (``path_to_remote_file``).
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import AsyncIterator, Callable

import httpx

log = logging.getLogger(__name__)


_ALDA_LOG_URL = "https://opendata.dwd.de/weather/alda.log"
_ALDA_LOG_1_URL = "https://opendata.dwd.de/weather/alda.log.1"


def _parse_content_range_total(header: str) -> int | None:
    """Parse the total-size suffix of a Content-Range header. For 416
    responses nginx returns ``bytes */<size>``. Returns None on any
    parse failure (caller falls back to treating the 416 as rotation).
    """
    if not header.startswith("bytes "):
        return None
    try:
        return int(header.rsplit("/", 1)[1].strip())
    except (IndexError, ValueError):
        return None


@dataclass(frozen=True)
class LogEvent:
    """One parsed line from alda.log: a published file's epoch, size, and path."""
    epoch: int
    size: int
    path: str


def _parse_line(line: str) -> LogEvent | None:
    """Parse one alda.log line of the form ``epoch|size|path``. Returns
    None for malformed lines (wrong field count, non-integer epoch/size).
    Empty lines and trailing whitespace are tolerated."""
    line = line.strip()
    if not line:
        return None
    parts = line.split("|", 2)
    if len(parts) != 3:
        return None
    try:
        return LogEvent(epoch=int(parts[0]), size=int(parts[1]), path=parts[2])
    except ValueError:
        return None


class DWDEventSource:
    """Tails DWD's alda.log via HTTP Range requests and yields LogEvents.

    Constructed with an httpx.AsyncClient (owned by DWDOffice.run for
    lifecycle); the clock callable is for testability of the
    midnight-window cold-start branch.
    """

    POLL_INTERVAL: float = 10.0           # seconds between tail polls
    ALDA1_WINDOW_HOURS: int = 6           # read alda.log.1 if within this many hours of midnight UTC

    def __init__(
        self,
        http: httpx.AsyncClient,
        clock: Callable[[], datetime] | None = None,
    ):
        self._http = http
        self._clock = clock or (lambda: datetime.utcnow())
        self._offset = 0

    async def events(self) -> AsyncIterator[LogEvent]:
        """Yield LogEvents forever: cold-start backfill, then tail."""
        # One-shot: if we restarted within ALDA1_WINDOW_HOURS of midnight,
        # yesterday's late runs are in alda.log.1. Read it before alda.log
        # so old entries land first. After this point alda.log.1 is only
        # touched again on midnight rotation.
        now = self._clock()
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if now - midnight < timedelta(hours=self.ALDA1_WINDOW_HOURS):
            log.info("DWDEventSource: backfilling alda.log.1 (within %dh of midnight UTC)",
                     self.ALDA1_WINDOW_HOURS)
            t0 = time.monotonic()
            count = 0
            async for line, _ in self._stream_lines(_ALDA_LOG_1_URL, 0):
                ev = _parse_line(line.decode())
                if ev is not None:
                    count += 1
                    yield ev
            log.info("DWDEventSource: alda.log.1 backfill complete (%d events in %.1fs)",
                     count, time.monotonic() - t0)
        # Poll alda.log forever. The first iteration has offset=0 -- a
        # full GET that backfills today's entries. Subsequent iterations
        # Range-fetch only the bytes appended since our last poll. A 416
        # on the Range request means alda.log rotated at midnight: fetch
        # the tail of yesterday's log from our last offset, then reset
        # and continue against the fresh alda.log. Steady-state polls
        # (no new content, no errors) are silent -- this loop only logs
        # things the operator should notice.
        while True:
            iter_start_offset = self._offset
            iter_events = 0
            iter_t0 = time.monotonic()
            last_heartbeat = iter_t0
            try:
                async for line, n in self._stream_lines(_ALDA_LOG_URL, self._offset):
                    self._offset += n
                    ev = _parse_line(line.decode())
                    if ev is not None:
                        iter_events += 1
                        yield ev
                    # Heartbeat every 10s while an iteration is still
                    # consuming lines -- almost always the cold-start
                    # parse, but any long iteration (catch-up burst,
                    # rotation backfill) gets the same treatment.
                    now = time.monotonic()
                    if now - last_heartbeat >= 10:
                        log.info(
                            "DWDEventSource: poll in progress "
                            "(%.0fs, %.1f MiB, %d events so far)",
                            now - iter_t0, self._offset / (1 << 20), iter_events,
                        )
                        last_heartbeat = now
            except httpx.HTTPStatusError as e:
                if e.response.status_code != 416:
                    log.warning("DWDEventSource: unexpected status %d on alda.log; "
                                "retrying after %.0fs",
                                e.response.status_code, self.POLL_INTERVAL)
                    await asyncio.sleep(self.POLL_INTERVAL)
                    continue
                # nginx returns 416 for both "no new content since last
                # poll" (offset == size) and real rotation (offset >
                # size). The Content-Range header carries the actual
                # size; we use it to disambiguate so a quiet 10s window
                # doesn't fire a spurious rotation.
                actual_size = _parse_content_range_total(
                    e.response.headers.get("content-range", ""),
                )
                if actual_size is not None and self._offset <= actual_size:
                    # Steady state: caught up, no new content. Silent.
                    await asyncio.sleep(self.POLL_INTERVAL)
                    continue
                log.info("DWDEventSource: alda.log rotated (offset=%d > size=%s); "
                         "reading alda.log.1 tail",
                         self._offset, actual_size)
                try:
                    async for line, _ in self._stream_lines(_ALDA_LOG_1_URL, self._offset):
                        ev = _parse_line(line.decode())
                        if ev is not None:
                            yield ev
                except (httpx.HTTPStatusError, httpx.HTTPError) as e2:
                    log.warning("DWDEventSource: rotation tail fetch failed: %r; "
                                "skipping yesterday's tail, will continue with fresh alda.log",
                                e2)
                self._offset = 0
                continue
            except httpx.HTTPError as e:
                log.warning("DWDEventSource: alda.log GET failed: %r; retrying after %.0fs",
                            e, self.POLL_INTERVAL)
                await asyncio.sleep(self.POLL_INTERVAL)
                continue
            elapsed = time.monotonic() - iter_t0
            # An iteration is "interesting" if it took long enough that a
            # heartbeat fired -- typically the cold-start parse, but the
            # same applies to any long catch-up burst. Log a single
            # completion line so the operator sees the iteration ended.
            if elapsed >= 10:
                log.info("DWDEventSource: poll complete "
                         "(%.1f MiB, %d events in %.1fs; offset=%d)",
                         (self._offset - iter_start_offset) / (1 << 20), iter_events,
                         elapsed, self._offset)
            # Routine polls (sub-10s, low volume) are silent on the happy
            # path. The operator-visible signal for new activity comes from
            # the per-product dispatch log in the office loop plus the
            # ingester's per-file "Ingested" line.
            await asyncio.sleep(self.POLL_INTERVAL)

    async def _stream_lines(self, url: str, offset: int) -> AsyncIterator[tuple[bytes, int]]:
        """Stream a GET, yielding (line_bytes, bytes_consumed) per line as
        bytes arrive. ``bytes_consumed`` is ``len(line)+1`` for a normally
        terminated line and ``len(line)`` for the last unterminated line
        (only happens on a Range-fetch ending mid-line, which alda.log
        does not produce in practice). The caller threads this into its
        own offset tracking; the helper itself is stateless except for
        the buffered partial-line carryover between chunks.

        ``offset=0`` issues no Range header so the response is 200; nonzero
        issues ``Range: bytes=<offset>-`` and expects 206, with 416 (offset
        past EOF) propagating to the caller as ``HTTPStatusError``."""
        headers = {} if offset == 0 else {"Range": f"bytes={offset}-"}
        async with self._http.stream("GET", url, headers=headers) as r:
            r.raise_for_status()
            buf = b""
            async for chunk in r.aiter_bytes():
                # Split per chunk rather than per line. With ~7M lines a
                # per-line ``buf = buf[idx+1:]`` slice would copy the
                # tail of the buffer that many times; split-then-pop
                # keeps the work proportional to chunk count instead.
                parts = (buf + chunk).split(b"\n")
                buf = parts.pop()  # last element is the partial trailing line
                for line in parts:
                    yield line, len(line) + 1
            if buf:
                yield buf, len(buf)
