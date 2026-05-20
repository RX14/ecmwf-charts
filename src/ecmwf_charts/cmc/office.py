"""CMC office runtime, CMCProduct dataclass, and product instances.

CMC runs reactive: ``run()`` consumes AMQP events from
``CMCEventSource`` and dispatches matched paths to the Ingester, in
the same shape as DWD's alda.log-driven office. No scheduler, no
detect-poll -- the broker queue is the state machine.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime

import httpx

from ecmwf_charts.cmc.events import CMCEventSource
from ecmwf_charts.cmc.sources import CMCSource
from ecmwf_charts.products import Office
from ecmwf_charts.store import Store

log = logging.getLogger(__name__)


@dataclass
class CMCProduct:
    """A CMC data stream, reactive-flavoured.

    Mirrors DWDProduct: carries only the fields the Reader's
    expected_for_run and the AMQP dispatch loop need. No detect-poll
    fields (CMC is event-driven via AMQP).

    Structurally satisfies the default ``Office.expected_for_run``
    duck-typing (``model``, ``steps_for(init_time)``, ``run_hours``,
    ``analysis_steps``, ``source.stored_member_types``).
    """
    name: str
    model: str
    steps: list[int] | dict[int, list[int]]
    run_hours: list[int]
    source: CMCSource
    analysis_steps: list[int] = field(default_factory=list)

    def steps_for(self, init_time: datetime) -> list[int]:
        if isinstance(self.steps, dict):
            return self.steps[init_time.hour]
        return self.steps


class _CMCOffice(Office):
    """CMC runtime entrypoint -- AMQP-event-driven, no Scheduler.

    Inherits Office's lazy http property + the downloader pool config.
    Overrides run() entirely: opens a CMCEventSource, dispatches matched
    paths to the Ingester. No detect phase, no chase, no backburner --
    the broker queue is the state machine.
    """

    name = "cmc"
    downloader_limits = httpx.Limits(max_connections=8)
    ingester_workers = 8

    async def run(self, store: Store) -> None:
        # Lazy import: ingester pulls reader which imports back into
        # offices.py via the OFFICES list -- deferring keeps the
        # module-import graph acyclic.
        from ecmwf_charts.ingester import Ingester

        event_source = CMCEventSource()
        for product in self.products:
            event_source.add_bindings(product.source.routing_key_patterns())

        ingester = Ingester(store, max_workers=self.ingester_workers)
        ingester.start()
        try:
            await self._dispatch_events(event_source, ingester, store)
        finally:
            ingester.stop()
            if self._http is not None:
                self._http.close()
                self._http = None

    async def _dispatch_events(
        self, event_source: CMCEventSource, ingester, store: Store,
    ) -> None:
        """Pump events from the source through the path matchers and
        dispatch matches to the Ingester. Each event tries each product
        in turn; the first source that claims the path wins (paths are
        uniquely owned by one product).

        Dedup is checked upstream of the queue: AMQP redelivery on
        reconnect replays anything we hadn't acked, and most of those
        paths are files we've already downloaded earlier. Skipping
        already-registered URLs here keeps the Ingester queue free of
        no-op jobs that workers would otherwise have to round-trip
        through SQLite per file.
        """
        from ecmwf_charts.ingester import DownloadJob

        async for event in event_source.events():
            for product in self.products:
                match = product.source.path_to_remote_file(event.path)
                if match is None:
                    continue
                if store.is_source_registered(product.source.dedup_url(match.file.url)):
                    break  # already ingested earlier; don't submit
                run = store.create_run(product.model, match.init_time)
                ingester.submit(DownloadJob(
                    run=run, file=match.file, source=product.source,
                    analysis_steps=frozenset(product.analysis_steps),
                ))
                break


CMCOffice = _CMCOffice()


# -- CMCProducts --

# Day-1 params: surface + PL@850 and @700. The PL coverage exists for
# both 850 and 700 in GDPS even though the dashboard currently only
# consumes 850; the synoptic tab is configured against 850 today and
# the 700 ingest is the cheap part of the future 700 tab.
_GEM_PARAMS = [
    "2t", "2d", "10u", "10v", "tp", "tcc",
    "t@850hPa", "u@850hPa", "v@850hPa", "q@850hPa", "r@850hPa",
    "t@700hPa", "u@700hPa", "v@700hPa", "q@700hPa", "r@700hPa",
]

# GDPS publishes 0..240h by 3h on both 00 and 12 cycles. The schedule
# is uniform across cycles for the deterministic product, so a flat
# list suffices (vs the dict-per-cycle shape DWD's ICON uses).
_GDPS_STEPS = list(range(0, 241, 3))


GEM_DET = CMCProduct(
    name="gdps",
    model="gem",
    steps=_GDPS_STEPS,
    run_hours=[0, 12],
    source=CMCSource(
        office=CMCOffice,
        params=_GEM_PARAMS,
        member_type="fc",
    ),
    analysis_steps=[0, 3],
)


CMCOffice.products = [GEM_DET]
