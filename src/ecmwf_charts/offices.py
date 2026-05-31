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
from ecmwf_charts.metoffice import MetOfficeOffice
from ecmwf_charts.store import Run


OFFICES = [ECMWFOffice, DWDOffice, MeteoFranceOffice, CMCOffice, MetOfficeOffice]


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


def stored_params(model: str, member_type: str) -> set[str]:
    """The params present on disk in the (model, mt) OM files.

    Mirrors ``Source.stored_member_types`` -- both name storage-side
    facts (what the ingester wrote) rather than producer-side ones
    (what the source publishes upstream).

    For source-declared mts (fc, cf, pf, ef): union of source.params
    across products of ``model`` whose ``stored_member_types`` contains
    ``mt``. Per-mt because two products of the same model can store
    different param sets in their files -- GDPS (fc) writes 2d and
    q@PL OMs, GEPS (pf) writes 2r and r@PL OMs instead -- which the
    derivation layer needs to disambiguate.

    For the analysis mt (``an``): the ingester copies the step-0 forecast
    OM into the analysis dir for products with ``analysis`` set, regardless
    of which source produced it, so the analysis files can hold any of the
    model's source params.

    Returns the empty set when no product of ``model`` serves ``mt``
    (a real answer, not an error). Raises like ``expected_for_run``
    only when the model name itself is unknown."""
    for office in OFFICES:
        if office.handles(model):
            return {
                p
                for product in office.products if product.model == model
                if member_type in product.source.stored_member_types
                or (member_type == "an" and product.analysis)
                for p in product.source.params
            }
    raise ValueError(f"no office handles model {model!r}")
