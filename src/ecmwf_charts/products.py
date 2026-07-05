"""ProductConfig + Office, plus pure scheduling helpers.

ProductConfig describes one data stream: which model, which steps, when
it's released, and how to download it.

``Office`` is each met office's runtime entrypoint — lazy downloader
client, scheduler HEAD client, per-office Ingester, schedulers in a
nested TaskGroup. Per-office subclasses override class-level
``downloader_*`` / ``scheduler_*`` knobs where they need to diverge;
future schedulers (DWD's ``alda.log``) can override ``run()`` wholesale
while keeping the ``http`` plumbing.

Concrete ProductConfig instances and Office singletons live in their
per-office modules (``ecmwf.py``, ``dwd/``, ``cmc/``, ``metoffice.py``);
``offices.py`` aggregates them.
"""

import asyncio
import dataclasses
from dataclasses import dataclass
from datetime import datetime, timedelta

import httpx
from httpx_retries import Retry, RetryTransport

from ecmwf_charts.source import Source
from ecmwf_charts.store import Run, Store


def augment_with_analysis(files, analysis):
    """Add ("an", param, 0) slots to each file's ``expected_outputs`` when
    ``analysis`` is set. The source builds the forecast slots (it knows the
    per-file param/step layout); the product layer knows whether this model's
    step-0 field is its true analysis, so it adds the analysis slots here. The
    ingester then drives both the forecast write and the analysis copy off the
    one ``expected_outputs`` manifest.

    Analysis is the model analysis at init time -- step 0 only. Tiling later
    forecast steps in as analysis produces a sawtooth (run N's step-3 differs
    from run N+1's step-0 at the same valid time), so the analysis trace
    advances at the run cadence, nothing finer."""
    if not analysis:
        return list(files)
    out = []
    for f in files:
        an = frozenset(
            ("an", param, step)
            for _, param, step in f.expected_outputs
            if step == 0
        )
        if an:
            f = dataclasses.replace(f, expected_outputs=f.expected_outputs | an)
        out.append(f)
    return out


@dataclass
class ProductConfig:
    name: str    # display name for logging
    model: str   # model identifier (used in the store)
    steps: list[int] | dict[int, list[int]]  # plain list or keyed by run hour
    run_hours: list[int]
    earliest_release_minutes: int | dict[int, int]  # init time → sleep until this, then start polling
    initial_detect_interval_seconds: int  # starting interval, doubles until detect_interval_seconds
    detect_interval_seconds: int          # max polling interval during detect phase
    chase_file_timeout_seconds: int       # per-file polling budget in _chase before backburning
    source: Source   # the Source protocol from source.py
    analysis: bool = False  # store this model's step-0 field as analysis

    def files_for_run(self, init_time: datetime, steps: list[int]):
        return augment_with_analysis(
            self.source.files_for_run(init_time, steps), self.analysis,
        )

    def steps_for(self, init_time: datetime) -> list[int]:
        if isinstance(self.steps, dict):
            return self.steps[init_time.hour]
        return self.steps

    def release_minutes_for(self, hour: int) -> int:
        if isinstance(self.earliest_release_minutes, dict):
            return self.earliest_release_minutes[hour]
        return self.earliest_release_minutes


# Shared defaults that have proven to work across all three offices so far.
# Per-office subclasses override only what genuinely differs (e.g. ECMWF's
# tighter downloader pool and shorter scheduler keepalive).
_DEFAULT_DOWNLOADER_RETRY = Retry(
    total=5, backoff_factor=15, max_backoff_wait=600,
    status_forcelist=frozenset([429, 500, 502, 503, 504]),
)
_DEFAULT_DOWNLOADER_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=10.0, pool=600.0)
_DEFAULT_SCHEDULER_TIMEOUT = httpx.Timeout(10.0)


class Office:
    """Canonical Office implementation — lazy downloader client + the
    default detect-poll Scheduler topology.

    Subclasses set ``name`` and override the ``downloader_*`` /
    ``scheduler_*`` class attributes where they need different pool
    shapes. Sources reference their office via ``source._office`` set
    at construction; the downloader Client is built on first read of
    ``self.http`` (typically by a worker thread calling
    ``Source.download``) and torn down by ``run()`` on exit.
    """

    name: str = ""

    downloader_limits: httpx.Limits = httpx.Limits(max_connections=4)
    downloader_retry: Retry = _DEFAULT_DOWNLOADER_RETRY
    downloader_timeout: httpx.Timeout = _DEFAULT_DOWNLOADER_TIMEOUT
    scheduler_limits: httpx.Limits = httpx.Limits(max_connections=1, keepalive_expiry=5.0)
    scheduler_timeout: httpx.Timeout = _DEFAULT_SCHEDULER_TIMEOUT
    ingester_workers: int = 4

    def __init__(self):
        self._http: httpx.Client | None = None
        self.products: list[ProductConfig] = []

    def handles(self, model: str) -> bool:
        """True if any product in this office serves the given model."""
        return any(p.model == model for p in self.products)

    def source_for_model(self, model: str) -> Source | None:
        """Return the Source for the first product matching ``model``,
        or ``None`` if no product in this office serves it. Used by CLI
        rebuild for URL reconstruction."""
        for product in self.products:
            if product.model == model:
                return product.source
        return None

    def expected_for_run(
        self, run: Run, since: datetime, until: datetime | None,
    ) -> tuple[list[str], list[str]]:
        """The Reader contract: given a Run, return (valid_times, member_types)
        that should exist for that run within [since, until].

        Default implementation walks ``self.products`` reading ProductConfig
        fields. Works structurally for any product shape exposing ``model``,
        ``steps_for(hour)``, ``run_hours``, ``analysis``,
        ``release_minutes_for(hour)``, and ``source.stored_member_types``.
        Subclasses can override for offices whose product shape or
        expectations differ.
        """
        relevant = [p for p in self.products if p.model == run.model]

        if run.init_time is None:
            # Analysis: each run contributes its init time (step 0 -- the true
            # analysis), but only for runs that have reached their release
            # time. Without the release gate the set projects off the schedule
            # and expects analysis from runs that haven't published yet -- vts
            # that never arrive, so the stream never reaches sent == expected
            # and polls forever.
            now = datetime.now()
            all_vts: set[datetime] = set()
            for p in relevant:
                if not p.analysis:
                    continue
                day = since.replace(hour=0, minute=0, second=0, microsecond=0)
                end = until or now
                while day <= end:
                    for h in p.run_hours:
                        init = day.replace(hour=h)
                        if init + timedelta(minutes=p.release_minutes_for(h)) > now:
                            continue  # run not released yet -- don't expect it
                        all_vts.add(init)
                    day += timedelta(days=1)
            valid_times = sorted(
                vt.isoformat() for vt in all_vts
                if vt >= since and (until is None or vt <= until)
            )
            return valid_times, ["an"]

        # Forecast: enumerate steps for this init_time. Step lists may
        # depend on (date, hour) -- e.g. CMC GEPS extended runs on
        # Mon/Thu 00Z -- so we pass init_time, not just the hour.
        all_steps = sorted({s for p in relevant for s in p.steps_for(run.init_time)})
        valid_times = [
            (run.init_time + timedelta(hours=s)).isoformat()
            for s in all_steps
            if run.init_time + timedelta(hours=s) >= since
            and (until is None or run.init_time + timedelta(hours=s) <= until)
        ]
        member_types = sorted({mt for p in relevant for mt in p.source.stored_member_types})
        return valid_times, member_types

    @property
    def http(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(
                transport=RetryTransport(
                    transport=httpx.HTTPTransport(limits=self.downloader_limits),
                    retry=self.downloader_retry,
                ),
                timeout=self.downloader_timeout,
            )
        return self._http

    async def run(self, store: Store) -> None:
        # Lazy imports — Ingester/Scheduler pull in reader.py which imports
        # back into offices.py; deferring keeps module-import acyclic.
        from ecmwf_charts.ingester import Ingester
        from ecmwf_charts.scheduler import Scheduler

        async_http = httpx.AsyncClient(
            limits=self.scheduler_limits, timeout=self.scheduler_timeout,
        )
        ingester = Ingester(store, max_workers=self.ingester_workers)
        ingester.start()
        try:
            async with asyncio.TaskGroup() as tg:
                for product in self.products:
                    scheduler = Scheduler(store, ingester, product, http=async_http)
                    tg.create_task(scheduler.run())
        finally:
            ingester.stop()
            if self._http is not None:
                self._http.close()
                self._http = None
            await async_http.aclose()


# -- Pure scheduling functions --

def startup_init_time(now: datetime, config: ProductConfig) -> datetime:
    """Latest init time whose earliest release time is in the past."""
    hours = sorted(config.run_hours, reverse=True)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)

    for day in [today, today - timedelta(days=1)]:
        for h in hours:
            init = day.replace(hour=h)
            delay = timedelta(minutes=config.release_minutes_for(h))
            if init + delay <= now:
                return init

    # Nothing released yet — return the next future run
    return next_scheduled(today - timedelta(days=1), config.run_hours)


def next_scheduled(current_init: datetime, run_hours: list[int]) -> datetime:
    """Next run after current_init in the schedule."""
    hours = sorted(run_hours)
    for h in hours:
        if h > current_init.hour:
            return current_init.replace(hour=h, minute=0, second=0, microsecond=0)
    return current_init.replace(
        hour=hours[0], minute=0, second=0, microsecond=0,
    ) + timedelta(days=1)


def deadline_for(init_time: datetime, config: ProductConfig) -> datetime:
    """Next run's earliest release time — the hard deadline for this run."""
    nxt = next_scheduled(init_time, config.run_hours)
    return nxt + timedelta(minutes=config.release_minutes_for(nxt.hour))
