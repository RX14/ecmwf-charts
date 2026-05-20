"""Param identity tests.

Two flavours of identifier need to round-trip cleanly through the API:
flat WMO IDs (``2t``, ``tcwv``, ...) and pressure-level ``@``-codes
(``t@850hPa``, ``r@850hPa``, ...). The tests below exercise the branches
of ``from_grib`` / ``from_code`` / the ``code`` property; they do not
re-enumerate the canonical tables (that would just be the dict
asserting it equals itself).
"""

import pytest

from ecmwf_charts.param import Param, resolve_unknown_triplet


class TestFromCode:
    """``from_code`` is the inverse of ``code``: parse our canonical
    string back to a Param."""

    def test_pressure_level_splits_short_level_and_unit_suffix(self):
        p = Param.from_code("t@850hPa")
        assert p.wmo_short == "t"
        assert p.level == 850
        assert p.leveltype == "isobaricInhPa"
        assert p.display_unit == "°C"

    def test_pressure_level_extracts_level_as_int(self):
        # The level is parsed as int; a 4-digit level still works.
        assert Param.from_code("t@1000hPa").level == 1000

    def test_pressure_level_unit_comes_from_pressure_params_table(self):
        # The display unit is looked up by short, not derived from the
        # @-suffix — verifies the table is consulted.
        assert Param.from_code("u@850hPa").display_unit == "m/s"

    def test_flat_wmo_id_pulls_full_metadata_from_table(self):
        # No @, so the whole code is the lookup key. Verifies the
        # leveltype/level/unit triple gets unpacked into the Param.
        p = Param.from_code("2t")
        assert p == Param("2t", "heightAboveGround", 2, "°C")

    def test_unknown_flat_id_raises(self):
        with pytest.raises(ValueError):
            Param.from_code("not_a_param")

    def test_unknown_pressure_short_raises(self):
        with pytest.raises(ValueError):
            Param.from_code("xxx@850hPa")

    def test_malformed_level_suffix_raises(self):
        with pytest.raises(ValueError):
            Param.from_code("t@850")  # missing unit
        with pytest.raises(ValueError):
            Param.from_code("t@850mb")  # unknown unit


class TestFromGrib:
    """``from_grib`` constructs a Param from raw eccodes metadata. The
    key behaviors: provider-alias normalization, flat-WMO leveltype
    canonicalization (table beats GRIB report), pressure-level
    pass-through with leveltype validation, and error on unknown."""

    def test_flat_wmo_short_uses_table_values_not_grib_values(self):
        # GRIB reports its own leveltype/level for 2t, but the WMO
        # shortName is authoritative — the table values win. The
        # provider could even disagree (e.g. report 2t at the wrong
        # level) and we'd still produce the canonical Param.
        p = Param.from_grib("2t", "someBogusLeveltype", 999)
        assert p == Param("2t", "heightAboveGround", 2, "°C")

    def test_provider_shortname_alias(self):
        # DWD reports CLCT in its GRIB; canonical is tcc.
        assert Param.from_grib("CLCT", "entireAtmosphere", 0).wmo_short == "tcc"

    def test_provider_shortname_alias_then_table_lookup(self):
        # MeteoFrance's CAPE_INS aliases to cape, and cape is in
        # _FLAT_PARAMS — full canonical Param comes back.
        assert Param.from_grib("CAPE_INS", "entireAtmosphere", 0) == Param(
            "cape", "entireAtmosphere", 0, "J/kg",
        )

    def test_pressure_level_carries_grib_level_through(self):
        # Unlike flat WMO IDs, the level varies per message for
        # pressure-level params; from_grib must carry it through, not
        # override from a table.
        p = Param.from_grib("t", "isobaricInhPa", 850)
        assert p.level == 850
        p2 = Param.from_grib("t", "isobaricInhPa", 500)
        assert p2.level == 500

    def test_pressure_short_rejects_non_isobaric_leveltype(self):
        # ``t`` at heightAboveGround=2 would mean 2m T, which has its
        # own canonical WMO shortName (2t). A generic t arriving with
        # any leveltype other than isobaricInhPa is unrecognized.
        with pytest.raises(ValueError):
            Param.from_grib("t", "heightAboveGround", 2)

    def test_unknown_short_raises(self):
        with pytest.raises(ValueError):
            Param.from_grib("not_a_param", "isobaricInhPa", 850)


class TestCode:
    """The ``code`` property is the canonical string identifier — the
    inverse of from_code. Branches on leveltype."""

    def test_isobaric_short_renders_at_form(self):
        p = Param("t", "isobaricInhPa", 850, "°C")
        assert p.code == "t@850hPa"

    def test_non_isobaric_returns_wmo_short_unchanged(self):
        # All non-pressure-level Params are flat WMO IDs where the
        # shortName already encodes everything; the code is the short.
        assert Param("tcwv", "entireAtmosphere", 0, "mm").code == "tcwv"


class TestResolveUnknownTriplet:
    """``resolve_unknown_triplet`` is the bridge for centres that publish
    strict WMO codes (CMC, NCEP) whose triplets ECMWF's local-table-favouring
    eccodes default install reports as shortName='unknown'. Callers feed
    the (discipline, category, parameter) triplet from the message and
    get back (canonical_short, GRIB_units) for entries we know."""

    def test_total_precipitation_triplet_resolves_to_tp(self):
        # (0, 1, 8) is WMO standard for Total Precipitation. eccodes
        # bundles only (0, 1, 52) tprate, so this triplet needs our
        # explicit mapping for CMC to work.
        assert resolve_unknown_triplet(0, 1, 8) == ("tp", "kg m**-2")

    def test_total_cloud_cover_triplet_resolves_to_tcc(self):
        # CMC publishes total cloud cover at (0, 6, 1) with 0-100% values.
        assert resolve_unknown_triplet(0, 6, 1) == ("tcc", "%")

    def test_unknown_triplet_returns_none(self):
        # Triplets we haven't surfaced from a real GRIB return None;
        # the caller skips the message rather than raising. Adding
        # support for a new param means adding the triplet to the
        # table, never silently inferring.
        assert resolve_unknown_triplet(0, 0, 99) is None
        assert resolve_unknown_triplet(99, 99, 99) is None


class TestRoundTrip:
    """``from_code(x).code == x`` for representative codes from each
    shape — a real behavior assertion (two functions must agree), not a
    dict-equals-itself test."""

    @pytest.mark.parametrize("code", [
        "2t",          # flat WMO with embedded height level
        "tcwv",        # flat WMO with column leveltype
        "tp",          # flat WMO with surface leveltype
        "t@850hPa",    # pressure level
        "u@250hPa",    # pressure level, different short + level
    ])
    def test_from_code_then_code(self, code):
        assert Param.from_code(code).code == code
