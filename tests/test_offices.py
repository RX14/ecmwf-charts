"""Tests for the per-office runtime entrypoints.

Each met office module (ecmwf.py, dwd/, cmc/, metoffice.py) exposes a
module-level singleton (ECMWFOffice, DWDOffice, CMCOffice, MetOfficeOffice) that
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


def test_dwd_office_lists_all_icon_products_by_name():
    from ecmwf_charts.dwd import DWDOffice
    names = sorted(p.name for p in DWDOffice.products)
    assert names == [
        "icon-art-eu-ens", "icon-art-eu-single",
        "icon-d2-ens", "icon-d2-ruc", "icon-d2-ruc-eps", "icon-d2-single",
        "icon-ens", "icon-single",
    ]


def test_icon_d2_ruc_expected_slots_cover_the_full_27h_lead_time():
    """DWD publishes ICON-D2-RUC and its EPS hourly to PT027H00M. The
    Reader's expected-slot contract must cover the full lead time for
    both member types so served valid_times extend to +27h."""
    from datetime import datetime, timedelta
    from ecmwf_charts.dwd import DWDOffice
    from ecmwf_charts.store import Run
    init = datetime(2026, 10, 21, 6)
    slots = DWDOffice.expected_for_run(
        Run("icon-d2-ruc", init), since=init, until=None,
    )
    for mt in ("fc", "pf"):
        vts = sorted({vt for m, _, vt in slots if m == mt})
        assert vts[0] == init.isoformat()
        assert vts[-1] == (init + timedelta(hours=27)).isoformat()
        assert len(vts) == 28


def test_offices_module_aggregates_every_office():
    """offices.OFFICES collects every office singleton."""
    from ecmwf_charts.offices import OFFICES
    assert sorted(o.name for o in OFFICES) == ["cmc", "dwd", "ecmwf", "metoffice"]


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


def test_office_handles_returns_true_for_own_models():
    """Office.handles(model) is True for any model its products serve."""
    from ecmwf_charts.dwd import DWDOffice
    from ecmwf_charts.ecmwf import ECMWFOffice
    assert ECMWFOffice.handles("ifs")
    assert ECMWFOffice.handles("aifs")
    assert DWDOffice.handles("icon-d2")
    assert DWDOffice.handles("icon-d2-ruc")


def test_office_handles_returns_false_for_other_models():
    """Office.handles(model) is False for models served by another office
    or by no office at all."""
    from ecmwf_charts.dwd import DWDOffice
    from ecmwf_charts.ecmwf import ECMWFOffice
    assert not ECMWFOffice.handles("icon-d2")
    assert not DWDOffice.handles("ifs")
    assert not DWDOffice.handles("aifs")
    assert not ECMWFOffice.handles("nonexistent-model")
