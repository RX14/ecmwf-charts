"""DWD office runtime, DWDProduct dataclass, and product instances.

DWD runs entirely reactive: its ``run()`` tails alda.log and dispatches
RemoteFiles as they appear, instead of HEAD-polling each expected file.
The DWDProduct dataclass carries only the fields the Reader and the
event loop actually need -- no detect-poll fields, since DWD doesn't
have a detect-poll phase.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime

import httpx

from ecmwf_charts.dwd.events import DWDEventSource
from ecmwf_charts.dwd.sources import DWDSource, DWDV1Source
from ecmwf_charts.products import Office, augment_with_analysis
from ecmwf_charts.store import Store

log = logging.getLogger(__name__)


@dataclass
class DWDProduct:
    """A DWD data stream, reactive-flavoured.

    Carries only the fields the Reader's expected_for_run and the
    alda.log event loop need. Notably absent vs ProductConfig:
    ``earliest_release_minutes``, ``initial_detect_interval_seconds``,
    ``detect_interval_seconds``, ``chase_file_timeout_seconds`` -- DWD
    has no detect-poll phase.

    Structurally satisfies the default ``Office.expected_for_run``
    duck-typing (``model``, ``steps_for(hour)``, ``run_hours``,
    ``analysis_steps``, ``source.stored_member_types``).

    ``steps`` is a list when the same step set fires for every run hour,
    or a dict keyed by run hour when the run hour varies the coverage
    (ICON 00/12z runs go to 180h, 06/18z runs stop at 120h; ICON-EU's
    03/09/15/21z runs are short-range only).
    """
    name: str
    model: str
    steps: list[int] | dict[int, list[int]]
    run_hours: list[int]
    source: DWDSource | DWDV1Source
    analysis_steps: list[int] = field(default_factory=list)

    def steps_for(self, init_time: datetime) -> list[int]:
        if isinstance(self.steps, dict):
            return self.steps[init_time.hour]
        return self.steps

    def files_for_run(self, init_time: datetime, steps: list[int]):
        return augment_with_analysis(
            self.source.files_for_run(init_time, steps), self.analysis_steps,
        )


class _DWDOffice(Office):
    """DWD runtime entrypoint -- alda.log-driven, no Scheduler.

    Inherits Office's lazy http property + the downloader pool config.
    Overrides run() entirely: builds a DWDEventSource against an async
    HTTP client and dispatches matched paths to the Ingester. No detect
    phase, no chase, no backburner -- the log is the state machine.
    """

    name = "dwd"
    downloader_limits = httpx.Limits(max_connections=8)
    ingester_workers = 12

    async def run(self, store: Store) -> None:
        from ecmwf_charts.ingester import Ingester

        async_http = httpx.AsyncClient(
            limits=self.scheduler_limits, timeout=self.scheduler_timeout,
        )
        event_source = DWDEventSource(async_http)
        ingester = Ingester(store, max_workers=self.ingester_workers)
        ingester.start()
        try:
            await self._dispatch_events(event_source, ingester, store)
        finally:
            ingester.stop()
            if self._http is not None:
                self._http.close()
                self._http = None
            await async_http.aclose()

    async def _dispatch_events(
        self, event_source: DWDEventSource, ingester, store: Store,
    ) -> None:
        """Pump events from the source through the path matchers and
        dispatch matches to the Ingester. Each event tries each product
        in turn; the first source that claims the path wins (paths are
        uniquely owned by one product). Extracted from run() so tests
        can drive it with hand-built components.

        Dedup is checked upstream of the queue: cold-start backfill
        replays the entire day's alda.log and most of those paths are
        files we've already downloaded earlier today. Skipping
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


DWDOffice = _DWDOffice()


# -- DWDProducts --

_ICON_D2_PARAMS = ["2t", "2d", "10u", "10v", "tp", "tcc"]  # same WMO shortNames; DWDSource translates at URL boundary
_ICON_D2_STEPS = list(range(0, 49))           # hourly, 0-48h
_ICON_D2_RUN_HOURS = [0, 3, 6, 9, 12, 15, 18, 21]

ICON_D2_SINGLE = DWDProduct(
    name="icon-d2-single",
    model="icon-d2",
    steps=_ICON_D2_STEPS,
    run_hours=_ICON_D2_RUN_HOURS,
    source=DWDSource(
        office=DWDOffice,
        endpoint="icon-d2", member_type="fc", params=_ICON_D2_PARAMS,
    ),
    analysis_steps=[0, 1, 2],
)

ICON_D2_ENS = DWDProduct(
    name="icon-d2-ens",
    model="icon-d2",
    steps=_ICON_D2_STEPS,
    run_hours=_ICON_D2_RUN_HOURS,
    source=DWDSource(
        office=DWDOffice,
        endpoint="icon-d2-eps", member_type="pf", params=_ICON_D2_PARAMS,
    ),
)

ICON_D2_RUC = DWDProduct(
    name="icon-d2-ruc",
    model="icon-d2-ruc",
    steps=list(range(0, 15)),             # hourly, 0-14h
    run_hours=list(range(0, 24)),         # every hour
    source=DWDV1Source(
        office=DWDOffice,
        endpoint="icon-d2-ruc", member_type="fc", params=_ICON_D2_PARAMS,
    ),
    analysis_steps=[0],
)

ICON_D2_RUC_EPS = DWDProduct(
    name="icon-d2-ruc-eps",
    model="icon-d2-ruc",
    steps=list(range(0, 15)),             # hourly, 0-14h
    run_hours=list(range(0, 24)),         # every hour
    source=DWDV1Source(
        office=DWDOffice,
        endpoint="icon-d2-ruc-eps", member_type="pf", params=_ICON_D2_PARAMS,
        n_members=20,
    ),
)

_ICON_PARAMS = _ICON_D2_PARAMS    # same chart-relevant WMO shortNames

# Step patterns derived from alda.log:
# - ICON 00/12z: hourly to 78 + 3h to 180; 06/18z: hourly to 78 + 3h to 120
# - ICON-EPS 00/12z: hourly to 48 + 3h to 72 + 6h to 120 + 12h to 180;
#                06/18z: 6h only to 120
# - ICON-EU 00/06/12/18z: hourly to 78 + 3h to 120;
#               03/09/15/21z: hourly to 51 (short range)
# - ICON-EU-EPS: hourly to 48 + 3h to 72 + 6h to 120 (every run)
_ICON_STEPS = {
    0: list(range(0, 79)) + list(range(81, 181, 3)),
    6: list(range(0, 79)) + list(range(81, 121, 3)),
    12: list(range(0, 79)) + list(range(81, 181, 3)),
    18: list(range(0, 79)) + list(range(81, 121, 3)),
}
_ICON_EPS_STEPS = {
    0: list(range(0, 49)) + list(range(51, 73, 3)) + list(range(78, 121, 6)) + [132, 144, 156, 168, 180],
    6: list(range(0, 121, 6)),
    12: list(range(0, 49)) + list(range(51, 73, 3)) + list(range(78, 121, 6)) + [132, 144, 156, 168, 180],
    18: list(range(0, 121, 6)),
}
_ICON_EU_LONG = list(range(0, 79)) + list(range(81, 121, 3))
_ICON_EU_SHORT = list(range(0, 52))
_ICON_EU_STEPS = {0: _ICON_EU_LONG, 3: _ICON_EU_SHORT, 6: _ICON_EU_LONG, 9: _ICON_EU_SHORT,
                  12: _ICON_EU_LONG, 15: _ICON_EU_SHORT, 18: _ICON_EU_LONG, 21: _ICON_EU_SHORT}
_ICON_EU_EPS_STEPS = list(range(0, 49)) + list(range(51, 73, 3)) + list(range(78, 121, 6))

ICON_SINGLE = DWDProduct(
    name="icon-single",
    model="icon",
    steps=_ICON_STEPS,
    run_hours=[0, 6, 12, 18],
    source=DWDSource(
        office=DWDOffice,
        endpoint="icon", member_type="fc", params=_ICON_PARAMS,
        domain="global", filename_param_case="upper",
        legacy_d2_infix=False,
    ),
    analysis_steps=[0],
)

ICON_ENS = DWDProduct(
    name="icon-ens",
    model="icon",
    steps=_ICON_EPS_STEPS,
    run_hours=[0, 6, 12, 18],
    source=DWDSource(
        office=DWDOffice,
        endpoint="icon-eps", member_type="pf", params=_ICON_PARAMS,
        domain="global", legacy_d2_infix=False,
    ),
)

ICON_EU_SINGLE = DWDProduct(
    name="icon-eu-single",
    model="icon-eu",
    steps=_ICON_EU_STEPS,
    run_hours=[0, 3, 6, 9, 12, 15, 18, 21],
    source=DWDSource(
        office=DWDOffice,
        endpoint="icon-eu", member_type="fc", params=_ICON_PARAMS,
        domain="europe", grid_layout="regular-lat-lon",
        filename_param_case="upper", legacy_d2_infix=False,
    ),
    analysis_steps=[0, 1, 2],
)

ICON_EU_ENS = DWDProduct(
    name="icon-eu-ens",
    model="icon-eu",
    steps=_ICON_EU_EPS_STEPS,
    run_hours=[0, 6, 12, 18],
    source=DWDSource(
        office=DWDOffice,
        endpoint="icon-eu-eps", member_type="pf", params=_ICON_PARAMS,
        domain="europe", legacy_d2_infix=False,
    ),
)

DWDOffice.products = [
    ICON_D2_SINGLE, ICON_D2_ENS,
    ICON_D2_RUC, ICON_D2_RUC_EPS,
    ICON_SINGLE, ICON_ENS,
    ICON_EU_SINGLE, ICON_EU_ENS,
]
