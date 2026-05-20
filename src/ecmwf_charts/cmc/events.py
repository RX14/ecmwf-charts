"""CMC AMQP event source.

The CMCEventSource subscribes to the MSC Datamart's AMQP feed at
``dd.weather.gc.ca`` and yields a ``LogEvent`` per file announcement,
forever. Subscribers (the CMCOffice dispatch loop) filter for the
paths they care about via ``Source.path_to_remote_file``.

Mechanics:

* **Ring-buffer queues, per-partition.** ``QUEUE_COUNT`` named durable
  queues are declared on the broker, each with ``x-max-length=10000``
  and ``x-overflow=drop-head``. Routing-key bindings are sharded across
  the queues via SHA-256(routing_key) mod N, so adding a model only
  affects a subset of queues -- existing assignments stay stable. The
  ring-buffer behaviour means the broker drops the oldest message when
  a queue fills; we trade absolute completeness for bounded memory and
  zero-state recovery (ingester dedup absorbs any redelivery).

* **No application-level ack tracking.** Messages are auto-acked at
  handler exit via ``msg.process()``; prefetch_count limits in-flight
  to bound crash loss. Recovery on disconnect: aio-pika ``connect_robust``
  reconnects, broker redelivers anything we hadn't acked, dedup catches
  the repeats.

The event source is broker-only -- it does not know about RemoteFiles
or products. Translating a published path into a downloadable file is
the Source classes' job (``path_to_remote_file``).
"""

import asyncio
import hashlib
import logging
import socket
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import AsyncIterator, Awaitable, Callable

log = logging.getLogger(__name__)

# How often to emit a steady-state traffic heartbeat. The aio-pika consumer
# is callback-driven so there's no natural poll-loop tick like DWD has --
# we count events and log a rate summary every N to give the operator
# visibility that the listener is alive and absorbing the firehose.
_HEARTBEAT_EVENT_COUNT = 1000


# Broker connection parameters. MSC Datamart's AMQPS endpoint accepts
# anonymous credentials per https://eccc-msc.github.io/open-data/msc-datamart/amqp_en/.
BROKER_URL = "amqps://anonymous:anonymous@dd.weather.gc.ca/"
EXCHANGE = "xpublic"

# Partition count: 10 queues of x-max-length=10000 gives ~100k events
# of buffered ring tail across the partition. CMC's anonymous-queue cap
# is 10k per queue (per the MSC docs); partitioning across 10 keeps any
# single queue well under cap even during a publish burst.
QUEUE_COUNT = 10

# Per-queue idle timeout. Long enough to survive plausible outages,
# short enough that abandoned queues from old hostnames get reaped by
# the broker rather than accumulating forever. 24h matches the upper
# end of what's reasonable to recover from without a manual backfill.
QUEUE_EXPIRES_MS = 24 * 3600 * 1000

# Drop-head ring buffer per queue. The hard cap matches the broker's
# anonymous-queue policy; setting it explicitly makes the policy local
# to our code rather than implicit from the broker.
QUEUE_MAX_LENGTH = 10000


def queue_name(host: str, idx: int) -> str:
    """Stable per-host, per-partition queue name. Including hostname keeps
    multiple deployments from colliding on the same broker queue."""
    return f"q_anonymous.subscribe.ecmwf-charts.cmc.{host}.{idx}"


def queue_for_routing_key(routing_key: str, n: int = QUEUE_COUNT) -> int:
    """Stable hash partition: SHA-256 of the routing-key pattern, mod N.
    Stable across restarts (Python's built-in hash() is randomised per
    process, so we use sha256 explicitly). Same routing key always maps
    to the same partition -- adding a new model only affects queues
    whose routing-key hashes land on them."""
    digest = hashlib.sha256(routing_key.encode()).digest()
    return int.from_bytes(digest[:4], "big") % n


@dataclass(frozen=True)
class LogEvent:
    """One AMQP message announcing a file available on the MSC Datamart.

    The body's space-separated form is ``{pubtime} {base_url} {relative_path}``.
    We carry the parsed parts as their own fields so the dispatcher and
    Source.path_to_remote_file don't need to re-parse.

    Shape mirrors DWD's LogEvent so the dispatch contract stays uniform
    -- intentionally copied (not shared) so each office's event shape
    can diverge as different upstream protocols demand.
    """
    epoch: int           # pubtime, seconds since epoch
    size: int            # bytes (from headers' parts field; 0 when absent)
    path: str            # relative path on the datamart (third body field)


def _parse_body(body: bytes, headers: dict | None = None) -> LogEvent | None:
    """Parse a Sarracenia v02 AMQP message body. Format is whitespace-
    separated: ``{pubtime} {base_url} {relative_path}``. ``pubtime`` is
    ``YYYYMMDDhhmmss.frac`` (UTC, no ``T`` separator).

    Size, when present, comes from the ``parts`` header in the form
    ``"1,<bytes>,1,0,0"``. Returns None on any parse failure -- the
    caller should skip the message rather than raise."""
    try:
        text = body.decode(errors="replace")
    except Exception:
        return None
    parts = text.split()
    if len(parts) < 3:
        return None
    pubtime_str, _base, path = parts[0], parts[1], parts[2]
    try:
        dt = datetime.strptime(pubtime_str[:14], "%Y%m%d%H%M%S").replace(
            tzinfo=timezone.utc)
        epoch = int(dt.timestamp())
    except ValueError:
        return None
    size = 0
    if headers and isinstance(headers.get("parts"), str):
        parts_field = headers["parts"].split(",")
        if len(parts_field) >= 2:
            try:
                size = int(parts_field[1])
            except ValueError:
                pass
    return LogEvent(epoch=epoch, size=size, path=path)


class CMCEventSource:
    """Connects to dd.weather.gc.ca AMQPS, declares the partitioned queues,
    binds them to the registered topic patterns, and yields LogEvents as
    messages arrive.

    Constructed with a connect callable for testability -- production
    leaves it None and the events() loop uses ``aio_pika.connect_robust``;
    tests pass a stub returning a mock connection.
    """

    def __init__(
        self,
        host: str | None = None,
        *,
        connect: Callable[[str], Awaitable] | None = None,
        broker_url: str = BROKER_URL,
    ):
        self._host = host or socket.gethostname()
        self._connect = connect
        self._broker_url = broker_url
        self._routing_keys: list[str] = []

    def add_bindings(self, routing_keys: list[str]) -> None:
        """Register the routing-key patterns this source should subscribe
        to. The CMCOffice calls this once per product at startup with
        the patterns extracted from that product's CMCSource."""
        self._routing_keys.extend(routing_keys)

    async def events(self) -> AsyncIterator[LogEvent]:
        """Open the AMQP connection, declare + bind the partitioned queues,
        start consumers on all of them, and yield LogEvents from any
        queue as they arrive. Runs forever; the caller controls
        termination by breaking out of the async-for.

        Drains all queues into a single internal asyncio.Queue so the
        dispatch loop sees one unified stream regardless of which
        partition a message landed in.
        """
        if self._connect is None:
            import aio_pika
            connect = aio_pika.connect_robust
        else:
            connect = self._connect

        log.info("CMCEventSource: connecting to %s", self._broker_url)
        conn = await connect(self._broker_url)
        log.info("CMCEventSource: connected as host=%s", self._host)
        # aio-pika RobustConnection reconnects automatically on network
        # failure; the callback gives the operator a log line they can
        # grep for when investigating ingest gaps.
        if hasattr(conn, "reconnect_callbacks"):
            conn.reconnect_callbacks.add(
                lambda c: log.warning("CMCEventSource: reconnected to broker"),
            )
        if hasattr(conn, "close_callbacks"):
            conn.close_callbacks.add(
                lambda c, exc: log.warning(
                    "CMCEventSource: connection closed (exc=%r)", exc),
            )
        try:
            channel = await conn.channel()
            # prefetch_count=0 means unlimited. We never ack messages
            # so the broker considers everything we receive as still
            # in-flight; any non-zero cap would choke at that point and
            # the broker would stop delivering forever. Combined with
            # x-max-length=10000 per partition (drop-head when full),
            # in-flight is bounded by the broker -- never-acked messages
            # stay in the broker's queue and are redelivered on every
            # reconnect, giving us full run replay on restart while
            # the ingester's dedup absorbs anything we already wrote.
            await channel.set_qos(prefetch_count=0)
            exchange = await channel.get_exchange(EXCHANGE)

            queues = []
            for i in range(QUEUE_COUNT):
                q = await channel.declare_queue(
                    queue_name(self._host, i),
                    durable=True, auto_delete=False,
                    arguments={
                        "x-max-length": QUEUE_MAX_LENGTH,
                        "x-overflow": "drop-head",
                        "x-expires": QUEUE_EXPIRES_MS,
                    },
                )
                queues.append(q)

            log.info(
                "CMCEventSource: declared %d queues (cap=%d, expire=%ds), "
                "binding %d routing keys",
                QUEUE_COUNT, QUEUE_MAX_LENGTH, QUEUE_EXPIRES_MS // 1000,
                len(self._routing_keys),
            )
            for rk in self._routing_keys:
                idx = queue_for_routing_key(rk)
                await queues[idx].bind(exchange, routing_key=rk)

            inbox: asyncio.Queue[LogEvent] = asyncio.Queue()
            stats = {"received": 0, "skipped": 0, "t0": time.monotonic()}

            async def on_message(msg):
                # No ack -- we want messages to stay in the broker's
                # ring buffer so a restart replays everything in the
                # last ~10k events per partition. The ingester's dedup
                # absorbs the messages we already converted on first
                # delivery; only genuinely new ones produce work.
                ev = _parse_body(msg.body, dict(msg.headers or {}))
                if ev is None:
                    stats["skipped"] += 1
                    return
                stats["received"] += 1
                if stats["received"] % _HEARTBEAT_EVENT_COUNT == 0:
                    elapsed = time.monotonic() - stats["t0"]
                    rate = stats["received"] / elapsed if elapsed else 0
                    log.info(
                        "CMCEventSource: %d events in %.0fs (%.1f/s, "
                        "%d skipped unparseable)",
                        stats["received"], elapsed, rate, stats["skipped"],
                    )
                await inbox.put(ev)

            for q in queues:
                await q.consume(on_message)
            log.info("CMCEventSource: consumers attached to %d queues, "
                     "yielding events", len(queues))

            while True:
                ev = await inbox.get()
                yield ev
        finally:
            log.info("CMCEventSource: closing connection")
            await conn.close()
