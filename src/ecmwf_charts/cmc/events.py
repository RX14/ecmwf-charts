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

* **Lazy ack per forecast cycle.** Each received message's
  delivery_tag is recorded against the cycle's init_time (parsed off
  the routing key) and held un-acked. A background drain task runs
  every ``ACK_POLL_INTERVAL_S`` and acks any cycle whose init_time is
  older than ``ACK_AGE`` (18h), using ``multiple=True`` so one broker
  op clears the whole cycle's outstanding tags. On disconnect /
  reconnect the broker redelivers everything still un-acked, which
  is always the cycle currently being served plus a tail of the
  previous one -- enough to restore the live serving state on
  restart without needing per-message state on our side. Ingester
  dedup absorbs the replay.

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
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Awaitable, Callable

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

# Lazy-ack window: a cycle's messages stay un-acked on the broker for
# 18h after that cycle's init-time. CMC's first file of a cycle lands
# ~5h post-init (GEPS, the slower of the two products), and we hold
# for a further 13h past that -- by then the next cycle's first
# messages have arrived (next cycle starts publishing at init+17h, we
# ack at init+18h), so the broker's un-acked tail always carries the
# cycle currently being served. On restart, broker redelivery of that
# tail gives us live data without per-message state on our side.
ACK_AGE = timedelta(hours=18)

# Cadence for the background drain task. 10 minutes keeps the broker
# queue trimmed promptly without spamming ack ops; misses by up to
# this interval just delay acks slightly, the invariant holds.
ACK_POLL_INTERVAL_S = 600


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


def _init_of_routing_key(rk: str) -> datetime | None:
    """Extract the forecast cycle's init-time from a Sarracenia v02
    routing key.

    Topic shape: ``v02.post.<YYYYMMDD>.WXO-DD.<endpoint>.<HH>.<step>``
    -- date sits at segment 2, cycle hour is the second-to-last
    segment (regardless of how many segments the endpoint adds). The
    combination uniquely names the cycle this message's file belongs
    to. Returns None when the routing key isn't a forecast-file shape
    (status pings, unparseable strings).
    """
    parts = rk.split(".")
    if len(parts) < 6 or parts[0] != "v02" or parts[1] != "post":
        return None
    try:
        return datetime.strptime(
            parts[2] + parts[-2], "%Y%m%d%H",
        ).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


async def _handle_message(
    msg,
    latest_per_init: dict,
    inbox: asyncio.Queue,
    stats: dict,
) -> None:
    """Per-message side of the lazy-ack pipeline.

    For messages with no replay value (unparseable body, or routing
    key that doesn't name a cycle) we ack immediately and drop -- no
    entry in the per-cycle tracker, no event into the inbox. For
    real cycle-carrying messages we record the latest message against
    the cycle's init_time (overwriting any previous one for the same
    cycle) and enqueue the parsed LogEvent for the dispatch loop.

    Acks for cycle-carrying messages happen later in the drain task
    once the cycle ages out; this handler never acks them.
    """
    ev = _parse_body(msg.body, dict(msg.headers or {}))
    if ev is None:
        await msg.ack()
        stats["skipped"] += 1
        return
    init = _init_of_routing_key(msg.routing_key or "")
    if init is None:
        await msg.ack()
        return
    # AMQP delivery tags are monotonic per channel, so successive
    # messages of the same cycle always assign a larger tag than the
    # previous one -- overwriting keeps the largest, which is what
    # ``ack(multiple=True)`` sweeps to. We hold the msg itself rather
    # than just the tag because aio-pika's RobustChannel doesn't
    # expose ``basic_ack``; ``msg.ack(multiple=True)`` is the public
    # path. Only one msg per active cycle is retained (~2 at a time).
    latest_per_init[init] = msg
    stats["received"] += 1
    await inbox.put(ev)


async def _drain_stale_acks(
    latest_per_init: dict,
    now: datetime,
    max_age: timedelta,
) -> None:
    """Ack every cycle in ``latest_per_init`` whose init_time is more
    than ``max_age`` behind ``now``. ``multiple=True`` on each cycle's
    latest message acks every unacked tag <= that one in a single
    broker op -- one round-trip clears the whole cycle.

    Logs each ack so the operator can grep journald for the cycle's
    init_time when investigating why a forecast vanished from the
    broker. On ack failure (broker hiccup mid-call) we leave the
    entry in the dict so the next drain pass retries; dropping it
    would silently leave messages un-acked forever.
    """
    for init_dt in list(latest_per_init):
        if now - init_dt > max_age:
            msg = latest_per_init[init_dt]
            try:
                await msg.ack(multiple=True)
            except Exception as e:
                log.warning(
                    "CMCEventSource: ack(multiple=True) for cycle %s failed: %r",
                    init_dt.isoformat(), e,
                )
                continue
            log.info(
                "CMCEventSource: acked cycle %s (up to delivery_tag=%d)",
                init_dt.isoformat(), msg.delivery_tag,
            )
            del latest_per_init[init_dt]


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
            # prefetch_count=0 means unlimited. Messages stay un-acked
            # until the background drain task crosses ACK_AGE on the
            # cycle they belong to; any non-zero cap would choke long
            # before that and the broker would stop delivering. The
            # broker's own x-max-length=10000 per partition bounds
            # in-flight from the broker side, so unbounded prefetch is
            # safe.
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
            latest_per_init: dict[datetime, int] = {}

            async def on_message(msg):
                await _handle_message(msg, latest_per_init, inbox, stats)
                if stats["received"] and stats["received"] % _HEARTBEAT_EVENT_COUNT == 0:
                    elapsed = time.monotonic() - stats["t0"]
                    rate = stats["received"] / elapsed if elapsed else 0
                    log.info(
                        "CMCEventSource: %d events in %.0fs (%.1f/s, "
                        "%d skipped unparseable, %d cycles pending ack)",
                        stats["received"], elapsed, rate, stats["skipped"],
                        len(latest_per_init),
                    )

            async def ack_drain():
                while True:
                    await asyncio.sleep(ACK_POLL_INTERVAL_S)
                    await _drain_stale_acks(
                        latest_per_init,
                        datetime.now(timezone.utc), ACK_AGE,
                    )

            for q in queues:
                await q.consume(on_message)
            log.info("CMCEventSource: consumers attached to %d queues, "
                     "yielding events", len(queues))

            ack_task = asyncio.create_task(ack_drain())
            try:
                while True:
                    ev = await inbox.get()
                    yield ev
            finally:
                ack_task.cancel()
        finally:
            log.info("CMCEventSource: closing connection")
            await conn.close()
