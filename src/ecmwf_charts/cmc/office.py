"""CMC office runtime, CMCProduct dataclass, and product instances.

CMC runs reactive: ``run()`` consumes AMQP events from
``CMCEventSource`` and dispatches matched paths to the Ingester, in
the same shape as DWD's alda.log-driven office. No scheduler, no
detect-poll -- the broker queue is the state machine.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import httpx

from ecmwf_charts.cmc.events import CMCEventSource
from ecmwf_charts.cmc.sources import CMCSource
from ecmwf_charts.products import Office, augment_with_analysis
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

    ``steps`` accepts three shapes: a flat list (uniform schedule), a
    dict keyed by run hour (DWD ICON-style per-cycle), or a callable
    taking init_time -- the callable form is what lets GEM_ENS encode
    its weekday-dependent extended runs (Mon/Thu 00Z out to 936h).
    """
    name: str
    model: str
    steps: list[int] | dict[int, list[int]] | Callable[[datetime], list[int]]
    run_hours: list[int]
    source: CMCSource
    analysis_steps: list[int] = field(default_factory=list)

    def steps_for(self, init_time: datetime) -> list[int]:
        if callable(self.steps):
            return self.steps(init_time)
        if isinstance(self.steps, dict):
            return self.steps[init_time.hour]
        return self.steps

    def files_for_run(self, init_time: datetime, steps: list[int]):
        return augment_with_analysis(
            self.source.files_for_run(init_time, steps), self.analysis_steps,
        )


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
                if store.is_source_registered(match.file.dedup_key):
                    break  # already ingested earlier; don't submit
                # path_to_remote_file builds the file with forecast slots
                # only; add the product's analysis slots so the ingester
                # copies the analysis-eligible steps into the analysis dir.
                (file,) = augment_with_analysis([match.file], product.analysis_steps)
                run = store.create_run(product.model, match.init_time)
                ingester.submit(DownloadJob(
                    run=run, file=file, source=product.source,
                ))
                break


CMCOffice = _CMCOffice()


# -- CMCProducts --

# Day-1 params: surface + PL@850 and @700. The PL coverage exists for
# both 850 and 700 in GDPS even though the dashboard currently only
# consumes 850; the synoptic tab is configured against 850 today and
# the 700 ingest is the cheap part of the future 700 tab.
# Params both GDPS and GEPS use AND publish identically. Each product
# extends this base with what's specific to its dpt derivation path.
_GEM_PARAMS = [
    "2t", "10u", "10v", "tp", "tcc",
    "t@850hPa", "u@850hPa", "v@850hPa",
    "t@700hPa", "u@700hPa", "v@700hPa",
]

# GDPS adds native 2m dewpoint and SPFH at PL -- the q+t variant of the
# dpt@PL recipe is preferred for accuracy when q is native.
_GDPS_PARAMS = _GEM_PARAMS + ["2d", "q@850hPa", "q@700hPa"]

# GEPS has no native 2m dewpoint and no SPFH at PL, so it takes the
# r+t derivation path: 2r feeds _bolton_2d for 2d, r@PL feeds the
# r+t variant of dpt@PL.
_GEPS_PARAMS = _GEM_PARAMS + ["2r", "r@850hPa", "r@700hPa"]

# GDPS publishes 0..240h by 3h on both 00 and 12 cycles. The schedule
# is uniform across cycles for the deterministic product, so a flat
# list suffices (vs the dict-per-cycle shape DWD's ICON uses).
_GDPS_STEPS = list(range(0, 241, 3))

# GEPS publishes 0..240 by 3h + 246..384 by 6h on every cycle, and
# extends on Monday/Thursday 00Z to 0..192 by 3h + 198..936 by 6h.
# Bindings target the extended union so all step folders that might
# publish are subscribed; the schedule callable picks the right list
# per init_time for the Reader's expected-set calculation.
_GEPS_STD_STEPS = list(range(0, 241, 3)) + list(range(246, 385, 6))
_GEPS_EXT_STEPS = list(range(0, 193, 3)) + list(range(198, 937, 6))


def _geps_steps(init_time):
    # Monday=0, Thursday=3 at 00Z extend out to 936h; every other cycle
    # is the standard 384h horizon. Encoded here rather than as a dict
    # because the schedule branches on weekday, not just run hour.
    if init_time.hour == 0 and init_time.weekday() in (0, 3):
        return _GEPS_EXT_STEPS
    return _GEPS_STD_STEPS


GEM_DET = CMCProduct(
    name="gdps",
    model="gem",
    steps=_GDPS_STEPS,
    run_hours=[0, 12],
    source=CMCSource(
        office=CMCOffice,
        params=_GDPS_PARAMS,
        endpoint="model_gem_global/15km/grib2/lat_lon",
        filename_prefix="CMC_glb",
        grid_string="latlon.15x.15",
        binding_steps=_GDPS_STEPS,
        member_type="fc",
    ),
    analysis_steps=[0, 3],
)


# GEPS ingests at 0.5° with all 21 members in one ``_allmbrs`` GRIB
# per (param, step). member_type=ef triggers the ingester's existing
# strip-member-0 + remap-to-pf path (member 0 is the unperturbed
# control; CMC's GDPS already provides our fc trace).
GEM_ENS = CMCProduct(
    name="geps",
    model="gem",
    steps=_geps_steps,
    run_hours=[0, 12],
    source=CMCSource(
        office=CMCOffice,
        params=_GEPS_PARAMS,
        endpoint="ensemble/geps/grib2/raw",
        filename_prefix="CMC_geps-raw",
        grid_string="latlon0p5x0p5",
        binding_steps=_GEPS_EXT_STEPS,
        filename_suffix="_allmbrs",
        member_type="ef",
    ),
)


CMCOffice.products = [GEM_DET, GEM_ENS]
