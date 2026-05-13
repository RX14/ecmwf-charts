"""Tests for the per-office Office configuration bundles.

Each Office is a declarative config object — it names a met office, lists
its products, and carries the HTTP pool/retry/timeout settings used by
the downloader and scheduler. Office.__init__ has no side effects: live
runtime (httpx.Client, Ingester) is constructed by the orchestrator
later (commit 3 introduces Office.run).
"""


def test_ecmwf_office_lists_four_products_by_name():
    from ecmwf_charts.ecmwf import ECMWFOffice
    names = sorted(p.name for p in ECMWFOffice.products)
    assert names == ["aifs-ens", "aifs-single", "ifs-ens", "ifs-single"]


def test_dwd_office_lists_four_products_by_name():
    from ecmwf_charts.dwd import DWDOffice
    names = sorted(p.name for p in DWDOffice.products)
    assert names == ["icon-d2-ens", "icon-d2-ruc", "icon-d2-ruc-eps", "icon-d2-single"]


def test_meteofrance_office_lists_one_product_by_name():
    from ecmwf_charts.meteofrance import METEOFRANCEOffice
    names = [p.name for p in METEOFRANCEOffice.products]
    assert names == ["arome-france"]


def test_ecmwf_office_scheduler_keepalive_is_2s():
    """ECMWF is rate-limit sensitive — its scheduler HEAD client drops idle
    connections after 2s to avoid hogging a pool slot for the next poll."""
    from ecmwf_charts.ecmwf import ECMWFOffice
    assert ECMWFOffice.scheduler_limits.keepalive_expiry == 2.0


def test_non_ecmwf_offices_use_default_keepalive():
    """The 2s keepalive is ECMWF-specific. Other offices stay on httpx's
    default (5.0s)."""
    from ecmwf_charts.dwd import DWDOffice
    from ecmwf_charts.meteofrance import METEOFRANCEOffice
    assert DWDOffice.scheduler_limits.keepalive_expiry == 5.0
    assert METEOFRANCEOffice.scheduler_limits.keepalive_expiry == 5.0


def test_offices_module_aggregates_all_three():
    """offices.OFFICES collects every office; ALL_CONFIGS is a flat product view."""
    from ecmwf_charts.offices import ALL_CONFIGS, OFFICES
    assert len(OFFICES) == 3
    assert sorted(o.name for o in OFFICES) == ["dwd", "ecmwf", "meteofrance"]
    assert len(ALL_CONFIGS) == 9  # 4 ECMWF + 4 DWD + 1 MF
