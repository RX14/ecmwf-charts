"""CMC office runtime, CMCProduct dataclass, and product instances.

CMC runs reactive: ``run()`` consumes AMQP events from
``CMCEventSource`` and dispatches matched paths to the Ingester, in
the same shape as DWD's alda.log-driven office. No scheduler, no
detect-poll -- the broker queue is the state machine.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import httpx

from ecmwf_charts.cmc.events import CMCEventSource
from ecmwf_charts.cmc.sources import CMCGdpsSource, CMCGepsSource, _CMCSourceBase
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
    ``analysis``, ``source.stored_member_types``).

    ``steps`` accepts three shapes: a flat list (uniform schedule), a
    dict keyed by run hour (DWD ICON-style per-cycle), or a callable
    taking init_time -- the callable form is what lets GEM_ENS encode
    its weekday-dependent extended runs (Mon/Thu 00Z out to 936h).
    """
    name: str
    model: str
    steps: list[int] | dict[int, list[int]] | Callable[[datetime], list[int]]
    run_hours: list[int]
    source: _CMCSourceBase
    analysis: bool = False

    def steps_for(self, init_time: datetime) -> list[int]:
        if callable(self.steps):
            return self.steps(init_time)
        if isinstance(self.steps, dict):
            return self.steps[init_time.hour]
        return self.steps

    def release_minutes_for(self, hour: int) -> int:
        # Reactive (AMQP-driven): no publish schedule to bound against,
        # so the analysis release gate is just init <= now (zero lag).
        return 0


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
                # only; add the product's analysis slot so the ingester
                # copies the step-0 field into the analysis dir.
                (file,) = augment_with_analysis([match.file], product.analysis)
                run = store.create_run(product.model, match.init_time)
                ingester.submit(DownloadJob(
                    run=run, file=file, source=product.source,
                ))
                break


CMCOffice = _CMCOffice()


# -- CMCProducts --

# Params both GDPS and GEPS use AND publish identically: surface plus
# t@850 (the single-plume 850 tab) and the precip phase family. Each
# product extends this base with what its own paths need.
_GEM_PARAMS = ["2t", "10u", "10v", "tcc", "t@850hPa",
               "arain", "sfwe", "fp", "ip", "sd"]

# GDPS publishes native 2m dewpoint, convective precipitation,
# precipitation type, and the snowpack pair.
_GDPS_PARAMS = _GEM_PARAMS + ["2d", "cp", "ptype", "sden"]

# GEPS has no native 2m dewpoint; 2r feeds _bolton_2d to derive it. It
# publishes snowpack water equivalent rather than density.
_GEPS_PARAMS = _GEM_PARAMS + ["2r", "sdwe"]

# GDPS publishes hourly steps to 84h then 3-hourly to 240h, and params
# run at different cadences: the surface set at every published step,
# t@850 only at 3-hourly steps, accumulations not at step 0 (an
# accumulation has no predecessor), sden at 3-hourly steps thinning to
# 6-hourly past 144h, and ptype likewise past 168h.
_GDPS_HOURLY = list(range(0, 85))
_GDPS_3HOURLY = list(range(3, 241, 3))
_GDPS_STEPS = sorted(set(_GDPS_HOURLY) | set(_GDPS_3HOURLY))
_GDPS_PARAM_STEPS = {
    **{p: frozenset(_GDPS_STEPS) for p in ("2t", "2d", "10u", "10v", "tcc", "cp", "sd")},
    **{p: frozenset(s for s in _GDPS_STEPS if s != 0)
       for p in ("arain", "sfwe", "fp", "ip")},
    "sden": frozenset(range(0, 145, 3)) | frozenset(range(150, 241, 6)),
    "ptype": frozenset(range(0, 169, 3)) | frozenset(range(174, 241, 6)),
    "t@850hPa": frozenset(_GDPS_3HOURLY),
}

# GEPS publishes 0..192 by 3h then 198..384 by 6h on every cycle, and
# extends on Monday/Thursday 00Z with the same shape out to 936h. Bindings
# target the extended union so all step folders that might publish are
# subscribed; the schedule callable picks the right list per init_time for
# the Reader's expected-set calculation.
_GEPS_STD_STEPS = list(range(0, 193, 3)) + list(range(198, 385, 6))
_GEPS_EXT_STEPS = list(range(0, 193, 3)) + list(range(198, 937, 6))

# Accumulations skip step 0 -- an accumulation has no predecessor.
_GEPS_ACCUM_PARAMS = ("arain", "sfwe", "fp", "ip")
_GEPS_PARAM_STEPS = {
    p: frozenset(s for s in _GEPS_EXT_STEPS if s != 0)
    for p in _GEPS_ACCUM_PARAMS
}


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
    source=CMCGdpsSource(
        office=CMCOffice,
        params=_GDPS_PARAMS,
        endpoint="model_gdps/15km",
        binding_steps=_GDPS_STEPS,
        member_type="fc",
        param_steps=_GDPS_PARAM_STEPS,
    ),
    analysis=True,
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
    source=CMCGepsSource(
        office=CMCOffice,
        params=_GEPS_PARAMS,
        endpoint="ensemble/geps/grib2/raw",
        filename_prefix="CMC_geps-raw",
        grid_string="latlon0p5x0p5",
        binding_steps=_GEPS_EXT_STEPS,
        filename_suffix="_allmbrs",
        member_type="ef",
        param_steps=_GEPS_PARAM_STEPS,
    ),
)


CMCOffice.products = [GEM_DET, GEM_ENS]
