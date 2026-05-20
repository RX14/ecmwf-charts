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

from ecmwf_charts.cmc import CMCOffice
from ecmwf_charts.dwd import DWDOffice
from ecmwf_charts.ecmwf import ECMWFOffice
from ecmwf_charts.meteofrance import MeteoFranceOffice
from ecmwf_charts.store import Run


OFFICES = [ECMWFOffice, DWDOffice, MeteoFranceOffice, CMCOffice]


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


def native_params(model: str) -> set[str]:
    """The params a model produces natively, unioned across all products
    that serve it. The Reader uses this to filter (run, param) pairs out
    of the expected set when a model can't satisfy a requested param --
    without the filter, the stream would poll forever for files that
    will never arrive. Raises like ``expected_for_run`` so model typos
    surface loudly."""
    for office in OFFICES:
        if office.handles(model):
            return {
                p
                for product in office.products if product.model == model
                for p in product.source.params
            }
    raise ValueError(f"no office handles model {model!r}")
