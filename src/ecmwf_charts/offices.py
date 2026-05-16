"""Office registry — aggregates the three per-office singletons.

This module is the Reader / API / CLI's entry point into the office
layer. Its public surface is intentionally tiny: ``OFFICES`` (the list
of singletons, for app.py to launch and for the CLI to look up sources)
and ``expected_for_run`` (the Reader contract — what valid_times and
member_types should exist for a given Run).

Per-office shapes diverge internally (DWD's alda.log-driven runtime vs
ECMWF/MF's detect-poll). The dispatcher below is the only thing the
Reader needs to know about — everything else lives inside each Office.
"""

from datetime import datetime

from ecmwf_charts.dwd import DWDOffice
from ecmwf_charts.ecmwf import ECMWFOffice
from ecmwf_charts.meteofrance import MeteoFranceOffice
from ecmwf_charts.store import Run


OFFICES = [ECMWFOffice, DWDOffice, MeteoFranceOffice]


def expected_for_run(
    run: Run,
    since: datetime,
    until: datetime | None,
) -> tuple[list[str], list[str]]:
    """Reader-facing dispatcher: delegate to the office that handles
    ``run.model``. Raises ``ValueError`` if no office claims the model
    -- a typoed model name should surface loudly, not produce silently
    empty Reader output."""
    for office in OFFICES:
        if office.handles(run.model):
            return office.expected_for_run(run, since, until)
    raise ValueError(f"no office handles model {run.model!r}")
