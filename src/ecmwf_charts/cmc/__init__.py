"""CMC (Canadian Meteorological Centre) open data — sources, products,
and office runtime.

Public surface re-exported here for back-compat with existing importers
(offices.py, tests). New code should import from the submodule it
naturally lives in: ``cmc.sources``, ``cmc.office``, ``cmc.events``.
"""

from ecmwf_charts.cmc.office import CMCOffice, GEM_DET
from ecmwf_charts.cmc.sources import CMCGdpsSource, CMCGepsSource

__all__ = ["CMCOffice", "CMCGdpsSource", "CMCGepsSource", "GEM_DET"]
