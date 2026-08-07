"""Param identity tests.

Two flavours of identifier need to round-trip cleanly through the API:
flat WMO IDs (``2t``, ``tcc``, ...) and pressure-level ``@``-codes
(``t@850hPa``, ...). The tests below exercise the branches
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
        assert Param.from_code("t@850hPa").display_unit == "°C"

    @pytest.mark.parametrize("height", [5, 10, 100, 500, 1500, 6000])
    def test_cloud_volume_fraction_height_level_code(self, height):
        p = Param.from_code(f"cc@{height}m")
        assert p.wmo_short == "cc"
        assert p.leveltype == "heightAboveGround"
        assert p.level == height
        assert p.display_unit == "%"
        assert p.code == f"cc@{height}m"

    def test_cloud_volume_fraction_rejects_missing_or_malformed_unit(self):
        with pytest.raises(ValueError):
            Param.from_code("cc")
        with pytest.raises(ValueError):
            Param.from_code("cc@500")

    def test_cloud_volume_fraction_accepts_pressure_qualifier(self):
        assert Param.from_code("cc@500hPa").code == "cc@500hPa"

    def test_cloud_volume_fraction_accepts_arbitrary_height(self):
        # Like pressure-level params, the identifier parser represents the
        # level axis; source availability determines which levels are native.
        assert Param.from_code("cc@15m").level == 15

    def test_flat_wmo_id_pulls_full_metadata_from_table(self):
        # No @, so the whole code is the lookup key. Verifies the
        # leveltype/level/unit triple gets unpacked into the Param.
        p = Param.from_code("2t")
        assert p == Param("2t", "heightAboveGround", 2, "°C")

    def test_unknown_flat_id_raises(self):
        with pytest.raises(ValueError):
            Param.from_code("not_a_param")

    @pytest.mark.parametrize("code,unit", [
        ("ssrd", "W/m²"), ("ssr", "W/m²"), ("strd", "W/m²"), ("fdir", "W/m²"),
        ("str", "W/m²"), ("utci", "°C"), ("mrt", "°C"), ("cossza", ""),
    ])
    def test_utci_chain_params_are_registered(self, code, unit):
        # Every param the reader serves -- radiation natives (including net LW
        # str) and the derived cossza/mrt/utci -- must resolve through the
        # table, or from_code raises at the boundary. This pins their
        # registration and display unit.
        assert Param.from_code(code).display_unit == unit

    @pytest.mark.parametrize("code", ["ssrd_acc", "ssr_acc", "str_acc", "strd_acc"])
    def test_accumulated_radiation_codes_are_joules(self, code):
        # The internal accumulated-energy forms (J/m², since-init) some centres
        # publish are distinct codes from the bare W/m² flux they deaccumulate
        # into, so the two never share a unit under one name.
        assert Param.from_code(code).display_unit == "J/m²"
        assert Param.from_code(code).leveltype == "surface"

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
        # DWD's CLCT aliases to tcc, and tcc is in _FLAT_PARAMS — the
        # full canonical Param (leveltype/level/unit) comes back.
        assert Param.from_grib("CLCT", "entireAtmosphere", 0) == Param(
            "tcc", "entireAtmosphere", 0, "%",
        )

    def test_icon_art_cloud_layer_aliases(self):
        # DWD's CLCL/CLCM/CLCH alias to lcc/mcc/hcc; table values win.
        assert Param.from_grib("CLCL", "unknown", 800).wmo_short == "lcc"
        assert Param.from_grib("CLCM", "isobaricLayer", 400).wmo_short == "mcc"
        assert Param.from_grib("CLCH", "isobaricLayer", 0).wmo_short == "hcc"

    def test_icon_art_cloud_layer_canonical_params(self):
        # Full canonical Param from GRIB metadata.
        assert Param.from_grib("CLCL", "unknown", 800) == Param(
            "lcc", "isobaricLayer", 800, "%",
        )
        assert Param.from_grib("CLCM", "isobaricLayer", 400) == Param(
            "mcc", "isobaricLayer", 400, "%",
        )
        assert Param.from_grib("CLCH", "isobaricLayer", 0) == Param(
            "hcc", "isobaricLayer", 0, "%",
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

    def test_accumulated_radiation_routes_to_acc_code(self):
        # A radiation flux short arriving with accumulation metadata (GRIB
        # stepType=accum, J/m²) resolves to its distinct *_acc code, so the
        # accumulated energy stays separate from the instantaneous W/m² flux
        # published under the bare name. The ingester supplies accumulated=
        # from typeOfStatisticalProcessing, mirroring from_netcdf's period.
        p = Param.from_grib("ssrd", "surface", 0, accumulated=True)
        assert p.code == "ssrd_acc"
        assert p.display_unit == "J/m²"

    def test_net_longwave_accumulated_routes_to_str_acc(self):
        assert Param.from_grib("str", "surface", 0, accumulated=True).code == "str_acc"

    def test_instantaneous_radiation_stays_bare_flux(self):
        # Without accumulation metadata the same short is the bare W/m² flux --
        # a centre publishing instantaneous ssrd is not misrouted to _acc.
        p = Param.from_grib("ssrd", "surface", 0)
        assert p.code == "ssrd"
        assert p.display_unit == "W/m²"

    def test_non_radiation_accumulated_short_is_not_remapped(self):
        # The _acc remap covers only the radiation fluxes whose bare name is
        # the instantaneous form. tp accumulates too, but its bare name already
        # means the accumulation -- no instantaneous tp to collide with -- so
        # accumulated=True leaves it bare tp.
        assert Param.from_grib("tp", "surface", 0, accumulated=True).code == "tp"


class TestFromNetcdf:
    """``from_netcdf`` constructs a Param from a Met Office NetCDF file's
    CF metadata: the variable's ``standard_name`` plus the value of its
    ``height`` coordinate (1.5 m screen, 10 m) and, for accumulations, the
    window in hours. CF standard names are coarser than GRIB shortNames —
    ``air_temperature`` is screen *or* pressure-level temperature — so the
    height coordinate disambiguates, mirroring how ``from_grib`` combines
    shortName with typeOfLevel + level. The resolved short then resolves
    through the same flat-param table."""

    def test_screen_temperature_maps_to_2t(self):
        # air_temperature at the 1.5 m screen height is our 2t.
        p = Param.from_netcdf("air_temperature", height=1.5)
        assert p == Param("2t", "heightAboveGround", 2, "°C")

    def test_dewpoint_maps_to_2d(self):
        p = Param.from_netcdf("dew_point_temperature", height=1.5)
        assert p.wmo_short == "2d"
        assert p.display_unit == "°C"

    def test_10m_wind_speed_maps_to_10si(self):
        p = Param.from_netcdf("wind_speed", height=10.0)
        assert p.wmo_short == "10si"
        assert p.display_unit == "m/s"

    def test_10m_wind_direction_maps_to_10wdir(self):
        p = Param.from_netcdf("wind_from_direction", height=10.0)
        assert p.wmo_short == "10wdir"
        assert p.display_unit == "degrees"

    def test_total_cloud_maps_to_tcc(self):
        # cloud_area_fraction (total cloud) has no height coordinate.
        p = Param.from_netcdf("cloud_area_fraction")
        assert p.wmo_short == "tcc"

    def test_vertical_cloud_fraction_maps_to_height_qualified_cc(self):
        p = Param.from_netcdf(
            "cloud_volume_fraction_in_atmosphere_layer", height=500.0,
        )
        assert p == Param("cc", "heightAboveGround", 500, "%")
        assert p.code == "cc@500m"

    def test_typed_cloud_standard_name_is_unrecognised(self):
        # Low cloud is a distinct standard_name we don't ingest -- it must
        # not collide with total cloud. Proves disambiguation is by name,
        # not a substring match.
        with pytest.raises(ValueError):
            Param.from_netcdf("low_type_cloud_area_fraction")

    def test_generic_height_qualified_cc_accepts_arbitrary_level(self):
        # Source availability, not Param syntax, constrains MOGREPS-G levels.
        assert Param.from_code("cc@15m").code == "cc@15m"

    def test_pressure_qualified_cc_is_a_valid_generic_param(self):
        # Pressure-coordinate NetCDF support is future work, but the canonical
        # Param syntax is shared with existing pressure-level parameters.
        assert Param.from_code("cc@500hPa").code == "cc@500hPa"

    def test_generic_height_qualified_cc_requires_height_units(self):
        with pytest.raises(ValueError):
            Param.from_code("cc")
        with pytest.raises(ValueError):
            Param.from_code("cc@500")

    def test_precip_accumulation_window_becomes_period_code(self):
        # The accumulation window (hours, from forecast_period_bnds) is the
        # period qualifier: a 1 h window is tp~1h, a 3 h window tp~3h.
        assert Param.from_netcdf(
            "lwe_thickness_of_precipitation_amount", period=1,
        ).code == "tp~1h"
        assert Param.from_netcdf(
            "lwe_thickness_of_precipitation_amount", period=3,
        ).code == "tp~3h"

    def test_pressure_level_cloud_fraction_maps_to_cc(self):
        param = Param.from_netcdf(
            "cloud_volume_fraction_in_atmosphere_layer", pressure=50000.0,
        )
        assert param.code == "cc@500hPa"
        assert param.display_unit == "%"

    def test_pressure_level_geopotential_height_maps_to_z(self):
        param = Param.from_netcdf("geopotential_height", pressure=50000.0)
        assert param.code == "z@500hPa"
        assert param.display_unit == "m"

    def test_pressure_level_temperature_without_height_is_unrecognised(self):
        # A *_on_pressure_levels temperature file's data var carries no
        # height coordinate; (air_temperature, None) isn't in the table, so
        # it raises and the reader skips it. This is how PL files self-skip
        # without a dedicated guard -- we don't ingest Met Office PL.
        with pytest.raises(ValueError):
            Param.from_netcdf("air_temperature")

    def test_screen_temperature_at_wrong_height_is_unrecognised(self):
        # The (name, height) pair must match exactly: air_temperature at
        # 10 m is not a thing we map.
        with pytest.raises(ValueError):
            Param.from_netcdf("air_temperature", height=10.0)

    def test_unknown_standard_name_raises(self):
        with pytest.raises(ValueError):
            Param.from_netcdf("sea_surface_temperature", height=1.5)

    @pytest.mark.parametrize("standard_name,short", [
        ("surface_downwelling_shortwave_flux_in_air",        "ssrd"),
        ("surface_direct_downwelling_shortwave_flux_in_air", "fdir"),
        ("net_downward_shortwave_flux_in_air",               "ssr"),
        ("surface_downwelling_longwave_flux_in_air",         "strd"),
    ])
    def test_surface_radiation_flux_maps_to_wmo_short(self, standard_name, short):
        # MOGREPS surface radiation fluxes have no height coordinate, so the
        # (name, None) key resolves them; all are W/m² surface fields.
        p = Param.from_netcdf(standard_name)
        assert p.wmo_short == short
        assert p.display_unit == "W/m²"
        assert p.leveltype == "surface"

    def test_surface_temperature_maps_to_skt(self):
        # The radiative skin temperature (distinct from soil temperature); no
        # height coordinate, displayed in °C like the other temperatures.
        p = Param.from_netcdf("surface_temperature")
        assert p.wmo_short == "skt"
        assert p.display_unit == "°C"


class TestCode:
    """The ``code`` property is the canonical string identifier — the
    inverse of from_code. Branches on leveltype."""

    def test_isobaric_short_renders_at_form(self):
        p = Param("t", "isobaricInhPa", 850, "°C")
        assert p.code == "t@850hPa"

    def test_non_isobaric_returns_wmo_short_unchanged(self):
        # All non-pressure-level Params are flat WMO IDs where the
        # shortName already encodes everything; the code is the short.
        assert Param("tcc", "entireAtmosphere", 0, "%").code == "tcc"


class TestGribParam:
    """``grib_param`` is the GRIB shortName a param appears under in a
    message/index: wmo_short for everything except the accumulated radiation
    codes, which appear under their bare short (the inverse of from_grib's
    accumulated remap). The ECMWF index downloader matches on this so a
    requested ssrd_acc selects the index's 'ssrd' entry."""

    def test_accumulated_code_maps_back_to_bare_short(self):
        assert Param.from_code("ssrd_acc").grib_param == "ssrd"
        assert Param.from_code("str_acc").grib_param == "str"

    def test_flat_param_grib_param_is_wmo_short(self):
        assert Param.from_code("2t").grib_param == "2t"
        assert Param.from_code("ssrd").grib_param == "ssrd"

    def test_pressure_param_grib_param_is_bare_short(self):
        # Never accumulated, so it's just the wmo_short (the @level is matched
        # separately, by levelist).
        assert Param.from_code("t@850hPa").grib_param == "t"


class TestPeriod:
    """Period-qualified codes (``tp~1h``, ``tp~3h``, ``tp~6h``): a base
    param plus an accumulation/statistic window via the ``~`` separator,
    distinct from the ``@`` level axis. The window is part of the param
    identity (we store the raw windowed datum, never normalising it away
    at import), so ``tp~1h`` and ``tp~3h`` are different params."""

    def test_period_parsed_from_suffix(self):
        p = Param.from_code("tp~1h")
        assert p.wmo_short == "tp"
        assert p.period == 1
        # base metadata still comes from the flat table
        assert p.leveltype == "surface"
        assert p.level == 0
        assert p.display_unit == "mm"

    def test_distinct_windows_are_distinct_params(self):
        assert Param.from_code("tp~1h") != Param.from_code("tp~3h")
        assert Param.from_code("tp~6h").period == 6

    def test_non_windowed_param_has_none_period(self):
        assert Param.from_code("2t").period is None
        assert Param.from_code("tp").period is None

    def test_code_renders_period_suffix(self):
        assert Param("tp", "surface", 0, "mm", period=1).code == "tp~1h"

    def test_period_and_level_combine(self):
        # Both axes on one code: level first, period trailing.
        p = Param.from_code("t@850hPa~1h")
        assert p.wmo_short == "t" and p.period == 1 and p.level == 850
        assert p.code == "t@850hPa~1h"

    def test_malformed_period_raises(self):
        with pytest.raises(ValueError):
            Param.from_code("tp~1")    # missing unit
        with pytest.raises(ValueError):
            Param.from_code("tp~xh")   # non-numeric

    def test_unknown_base_with_period_raises(self):
        with pytest.raises(ValueError):
            Param.from_code("zz~1h")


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
        "tcc",         # flat WMO with column leveltype
        "tp",          # flat WMO with surface leveltype
        "lcc",         # ICON-ART low cloud layer
        "mcc",         # ICON-ART mid cloud layer
        "hcc",         # ICON-ART high cloud layer
        "t@850hPa",    # pressure level
        "t@250hPa",    # pressure level, different level
        "tp~1h",       # period-qualified accumulation
        "tp~6h",       # period-qualified, wider window
        "t@850hPa~3h", # level + period combined
        "str",         # net longwave flux
        "ssrd_acc",    # accumulated-energy form
    ])
    def test_from_code_then_code(self, code):
        assert Param.from_code(code).code == code
