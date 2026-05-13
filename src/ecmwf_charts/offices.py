"""Office registry — aggregates the three per-office configs.

Imports the Office singletons from each per-office module and provides
flat views (OFFICES list, ALL_CONFIGS list of every ProductConfig).
Used by app.py, the CLI, and the reader to enumerate runs and route
work per office.
"""

from datetime import datetime, timedelta

from ecmwf_charts.dwd import DWDOffice
from ecmwf_charts.ecmwf import ECMWFOffice
from ecmwf_charts.meteofrance import METEOFRANCEOffice
from ecmwf_charts.products import ProductConfig
from ecmwf_charts.store import Run


OFFICES = [ECMWFOffice, DWDOffice, METEOFRANCEOffice]
ALL_CONFIGS = [p for o in OFFICES for p in o.products]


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
