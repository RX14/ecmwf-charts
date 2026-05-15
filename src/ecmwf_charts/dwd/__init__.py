"""DWD ICON open data — sources, products, and office runtime.

Public surface re-exported here for back-compat with existing importers
(offices.py, tests). New code should import from the submodule it
naturally lives in: ``dwd.sources``, ``dwd.office``.
"""

from ecmwf_charts.dwd.office import (
    DWDOffice,
    ICON_D2_ENS,
    ICON_D2_RUC,
    ICON_D2_RUC_EPS,
    ICON_D2_SINGLE,
)
from ecmwf_charts.dwd.sources import DwdSource, DwdV1Source, _fetch_bz2

__all__ = [
    "DWDOffice",
    "DwdSource",
    "DwdV1Source",
    "ICON_D2_ENS",
    "ICON_D2_RUC",
    "ICON_D2_RUC_EPS",
    "ICON_D2_SINGLE",
    "_fetch_bz2",
]
