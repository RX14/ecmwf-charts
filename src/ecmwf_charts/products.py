"""Product configurations — static descriptions of each forecast product.

Each ProductConfig describes one data stream: which model, which steps,
when it's released, and how to download it. These are shared across the
scheduler (which drives downloads), the reader (which needs expected steps
and member types for streaming), and the CLI tools.

Scheduling pure functions (startup_init_time, next_scheduled, deadline_for)
also live here since they operate on ProductConfig and have no I/O.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from ecmwf_charts.store import Run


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
    source: Any   # has .files_for_run(init_time, steps) and .download(http, file, target)
    analysis_steps: list[int] = ()  # steps to store as analysis (empty = no analysis)

    def steps_for(self, hour: int) -> list[int]:
        if isinstance(self.steps, dict):
            return self.steps[hour]
        return self.steps

    def release_minutes_for(self, hour: int) -> int:
        if isinstance(self.earliest_release_minutes, dict):
            return self.earliest_release_minutes[hour]
        return self.earliest_release_minutes


# -- Source imports (needed to instantiate configs) --

from ecmwf_charts.dwd import DwdSource, DwdV1Source
from ecmwf_charts.ecmwf import EcmwfSource
from ecmwf_charts.meteofrance import MeteoFranceDataGouvSource

# -- Param and step constants --

_ECMWF_PARAMS = ["2t", "2d", "10u", "10v", "tp", "tcc"]

AIFS_ENS = ProductConfig(
    name="aifs-ens",
    model="aifs",
    steps=list(range(0, 366, 6)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=325,       # observed min ~330m
    initial_detect_interval_seconds=60,
    detect_interval_seconds=180,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=EcmwfSource(
        model="aifs-ens", stream="enfo",
        member_types=["cf", "pf"], params=_ECMWF_PARAMS,
    ),
)

_IFS_STEPS_LONG = list(range(0, 147, 3)) + list(range(150, 366, 6))
_IFS_STEPS_SHORT = list(range(0, 147, 3))

IFS_ENS = ProductConfig(
    name="ifs-ens",
    model="ifs",
    steps={0: _IFS_STEPS_LONG, 6: _IFS_STEPS_SHORT,
           12: _IFS_STEPS_LONG, 18: _IFS_STEPS_SHORT},
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 461, 6: 423, 12: 461, 18: 423},
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=EcmwfSource(
        model="ifs", stream="enfo",
        member_types=["ef"], params=_ECMWF_PARAMS,
    ),
)

IFS_SINGLE = ProductConfig(
    name="ifs-single",
    model="ifs",
    steps={0: _IFS_STEPS_LONG, 6: _IFS_STEPS_SHORT,
           12: _IFS_STEPS_LONG, 18: _IFS_STEPS_SHORT},
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 453, 6: 386, 12: 453, 18: 386},
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=EcmwfSource(
        model="ifs", stream="oper",
        member_types=["fc"], params=_ECMWF_PARAMS,
    ),
    analysis_steps=[0, 3],
)

AIFS_SINGLE = ProductConfig(
    name="aifs-single",
    model="aifs",
    steps=list(range(0, 366, 6)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=305,       # observed min ~308m
    initial_detect_interval_seconds=60,
    detect_interval_seconds=180,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=EcmwfSource(
        model="aifs-single", stream="oper",
        member_types=["fc"], params=_ECMWF_PARAMS,
    ),
)


_ICON_D2_PARAMS = _ECMWF_PARAMS  # same WMO shortNames; DwdSource translates at URL boundary
_ICON_D2_STEPS = list(range(0, 49))           # hourly, 0-48h
_ICON_D2_RUN_HOURS = [0, 3, 6, 9, 12, 15, 18, 21]

ICON_D2_SINGLE = ProductConfig(
    name="icon-d2-single",
    model="icon-d2",
    steps=_ICON_D2_STEPS,
    run_hours=_ICON_D2_RUN_HOURS,
    earliest_release_minutes=43,         # empirical: step 0 publishes ~44m after init
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=300,      # step 1 drops ~3min after step 0
    source=DwdSource(
        endpoint="icon-d2", member_type="fc", params=_ICON_D2_PARAMS,
    ),
    analysis_steps=[0, 1, 2],
)

ICON_D2_ENS = ProductConfig(
    name="icon-d2-ens",
    model="icon-d2",
    steps=_ICON_D2_STEPS,
    run_hours=_ICON_D2_RUN_HOURS,
    earliest_release_minutes=91,         # empirical: EPS step 0 publishes ~92m after init
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=300,      # step 1 drops ~3min after step 0
    source=DwdSource(
        endpoint="icon-d2-eps", member_type="pf", params=_ICON_D2_PARAMS,
    ),
)


ICON_D2_RUC = ProductConfig(
    name="icon-d2-ruc",
    model="icon-d2-ruc",
    steps=list(range(0, 15)),             # hourly, 0-14h
    run_hours=list(range(0, 24)),         # every hour
    earliest_release_minutes=29,          # empirical: median 30m, min 30m
    initial_detect_interval_seconds=30,
    detect_interval_seconds=60,
    chase_file_timeout_seconds=150,
    source=DwdV1Source(
        endpoint="icon-d2-ruc", member_type="fc", params=_ICON_D2_PARAMS,
    ),
    analysis_steps=[0],
)

ICON_D2_RUC_EPS = ProductConfig(
    name="icon-d2-ruc-eps",
    model="icon-d2-ruc",
    steps=list(range(0, 15)),             # hourly, 0-14h
    run_hours=list(range(0, 24)),         # every hour
    earliest_release_minutes=29,          # empirical: same as RUC det
    initial_detect_interval_seconds=30,
    detect_interval_seconds=60,
    chase_file_timeout_seconds=150,
    source=DwdV1Source(
        endpoint="icon-d2-ruc-eps", member_type="pf", params=_ICON_D2_PARAMS,
        n_members=20,
    ),
)

AROME_FRANCE = ProductConfig(
    name="arome-france",
    model="arome-france",
    steps=list(range(0, 52)),             # hourly, 0-51h
    run_hours=[0, 3, 6, 9, 12, 15, 18, 21],
    earliest_release_minutes=245,         # observed: full run published init+245m..init+300m
    initial_detect_interval_seconds=60,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=300,
    source=MeteoFranceDataGouvSource(
        endpoint="arome", subgroup="001", member_type="fc",
        packages=["SP1", "SP2"],
    ),
    analysis_steps=[0, 1, 2],
)

ALL_CONFIGS = [AIFS_ENS, AIFS_SINGLE, IFS_ENS, IFS_SINGLE, ICON_D2_SINGLE, ICON_D2_ENS, ICON_D2_RUC, ICON_D2_RUC_EPS, AROME_FRANCE]


# -- Helpers --

def configs_for_model(model: str) -> list[ProductConfig]:
    """All ProductConfigs that share the given model identifier."""
    return [c for c in ALL_CONFIGS if c.model == model]


def expected_for_run(
    run: Run,
    since: datetime,
    until: datetime | None,
) -> tuple[list[str], list[str]]:
    """Union of (valid_times, member_types) across all configs for a run.

    For forecast runs: valid_times from init_time + config steps.
    For analysis runs (init_time=None): valid_times from all run_hours × analysis_steps.
    Only valid times within [since, until] are included.
    """
    configs = configs_for_model(run.model)

    if run.init_time is None:
        # Analysis: enumerate all run_hour × analysis_step combinations
        all_vts: set[datetime] = set()
        for c in configs:
            if not c.analysis_steps:
                continue
            day = since.replace(hour=0, minute=0, second=0, microsecond=0)
            end = until or datetime.now()
            while day <= end:
                for h in c.run_hours:
                    init = day.replace(hour=h)
                    for s in c.analysis_steps:
                        all_vts.add(init + timedelta(hours=s))
                day += timedelta(days=1)
        valid_times = sorted(
            vt.isoformat() for vt in all_vts
            if vt >= since and (until is None or vt <= until)
        )
        return valid_times, ["an"]

    # Forecast: existing logic
    hour = run.init_time.hour
    all_steps = sorted({s for c in configs for s in c.steps_for(hour)})
    valid_times = [
        (run.init_time + timedelta(hours=s)).isoformat()
        for s in all_steps
        if run.init_time + timedelta(hours=s) >= since
        and (until is None or run.init_time + timedelta(hours=s) <= until)
    ]
    member_types = sorted({mt for c in configs for mt in c.source.stored_member_types})
    return valid_times, member_types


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
