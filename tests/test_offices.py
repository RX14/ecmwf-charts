"""Tests for the per-office runtime entrypoints.

Each met office module (ecmwf.py, dwd.py, meteofrance.py) exposes a
module-level singleton (ECMWFOffice, DWDOffice, MeteoFranceOffice) that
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
        "icon-d2-ens", "icon-d2-ruc", "icon-d2-ruc-eps", "icon-d2-single",
        "icon-ens", "icon-eu-ens", "icon-eu-single", "icon-single",
    ]


def test_meteofrance_office_lists_three_products_by_name():
    from ecmwf_charts.meteofrance import MeteoFranceOffice
    names = sorted(p.name for p in MeteoFranceOffice.products)
    assert names == ["arome-france", "arpege-eurat01", "pe-arpege-eurat01"]


def test_meteofrance_office_handles_arpege_eurat01_model():
    from ecmwf_charts.meteofrance import MeteoFranceOffice
    assert MeteoFranceOffice.handles("arpege-eurat01")
    src = MeteoFranceOffice.source_for_model("arpege-eurat01")
    assert src is not None
    # ARPEGE-EURAT01 config declares the surface-package native set.
    assert {"2t", "2r", "10u", "10v", "crr", "lsrr", "csfwe", "lsfwe",
            "lcc", "mcc", "hcc"}.issubset(set(src.params))


def test_meteofrance_office_serves_arpege_eurat01_with_pf_member_type():
    """PE_ARPEGE_EURAT01 contributes pf data under the shared
    ``arpege-eurat01`` model. Both configs sit under one model name so
    the chart shows a single ARPEGE-EU trace that bundles fc (from the
    deterministic config) and pf (from PE) -- AIFS/IFS pattern."""
    from ecmwf_charts.meteofrance import MeteoFranceOffice
    member_types = sorted({
        mt for p in MeteoFranceOffice.products
        if p.model == "arpege-eurat01"
        for mt in p.source.stored_member_types
    })
    assert member_types == ["fc", "pf"]


def test_offices_module_aggregates_all_three():
    """offices.OFFICES collects every office singleton."""
    from ecmwf_charts.offices import OFFICES
    assert len(OFFICES) == 3
    assert sorted(o.name for o in OFFICES) == ["dwd", "ecmwf", "meteofrance"]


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
    from ecmwf_charts.meteofrance import MeteoFranceOffice
    assert ECMWFOffice.handles("ifs")
    assert ECMWFOffice.handles("aifs")
    assert DWDOffice.handles("icon-d2")
    assert DWDOffice.handles("icon-d2-ruc")
    assert MeteoFranceOffice.handles("arome-france")


def test_office_handles_returns_false_for_other_models():
    """Office.handles(model) is False for models served by another office
    or by no office at all."""
    from ecmwf_charts.dwd import DWDOffice
    from ecmwf_charts.ecmwf import ECMWFOffice
    from ecmwf_charts.meteofrance import MeteoFranceOffice
    assert not ECMWFOffice.handles("icon-d2")
    assert not DWDOffice.handles("ifs")
    assert not MeteoFranceOffice.handles("aifs")
    assert not ECMWFOffice.handles("nonexistent-model")


def test_office_source_for_model_returns_matching_source():
    """source_for_model(model) returns the first product's Source for the
    given model. Used by CLI rebuild for URL reconstruction."""
    from ecmwf_charts.dwd import DWDOffice
    from ecmwf_charts.ecmwf import ECMWFOffice
    aifs_source = ECMWFOffice.source_for_model("aifs")
    assert aifs_source is not None
    assert aifs_source in {p.source for p in ECMWFOffice.products if p.model == "aifs"}
    icon_source = DWDOffice.source_for_model("icon-d2")
    assert icon_source is not None
    assert icon_source in {p.source for p in DWDOffice.products if p.model == "icon-d2"}


def test_office_source_for_model_returns_none_for_unknown():
    """source_for_model returns None when no product in this office serves
    the model."""
    from ecmwf_charts.ecmwf import ECMWFOffice
    assert ECMWFOffice.source_for_model("icon-d2") is None
    assert ECMWFOffice.source_for_model("nonexistent") is None
