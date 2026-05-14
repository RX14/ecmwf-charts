"""Tests for the per-office runtime entrypoints.

Each met office module (ecmwf.py, dwd.py, meteofrance.py) exposes a
module-level singleton (ECMWFOffice, DWDOffice, METEOFRANCEOffice) that
inherits Office: a `products` list and an async `run(store)` method.
Office internals are expected to diverge (DWD's alda.log scheduler,
ECMWF's S3 fallback, etc.), so the shared surface stays narrow.

Sources are constructed with a reference to their owning Office and read
``office.http`` (lazy-built) when downloading — so there's no tombstone
``self.http = None`` state and no `run()`-time injection step.
"""

import inspect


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


def test_offices_module_aggregates_all_three():
    """offices.OFFICES collects every office; ALL_CONFIGS is a flat product view."""
    from ecmwf_charts.offices import ALL_CONFIGS, OFFICES
    assert len(OFFICES) == 3
    assert sorted(o.name for o in OFFICES) == ["dwd", "ecmwf", "meteofrance"]
    assert len(ALL_CONFIGS) == 9  # 4 ECMWF + 4 DWD + 1 MF


def test_each_office_satisfies_office_protocol():
    """Every Office singleton has a `products` list and an `async run(store)`
    method — the only shape app.py and the Reader rely on."""
    from ecmwf_charts.offices import OFFICES
    for office in OFFICES:
        assert isinstance(office.products, list)
        assert all(hasattr(p, "name") and hasattr(p, "source") for p in office.products)
        assert inspect.iscoroutinefunction(office.run), \
            f"{office.name}: run() must be an async function"


def test_each_source_references_its_owning_office():
    """Every product's source is constructed with ``office=<its office>``,
    so ``source._office`` round-trips back to the container. This is the
    static wiring contract — no run()-time injection required."""
    from ecmwf_charts.offices import OFFICES
    for office in OFFICES:
        for product in office.products:
            assert product.source._office is office, \
                f"{office.name}/{product.name}: source._office must be its office"
