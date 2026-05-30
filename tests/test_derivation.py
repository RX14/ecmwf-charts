"""Tests for derivation recipes — physics formulas applied to native params
to produce derived ones (e.g. AROME doesn't publish 2d natively, so
the reader derives it from 2t + 2r via Bolton 1980).

Recipe tests exercise the pure compute functions.  ``derived_stream``
tests exercise the middleware wrap around a Reader.stream output: a
fake inner stream yields controlled StepResults, the wrapper's expand /
buffer / emit logic is then asserted in isolation from storage."""

import asyncio
import math
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from ecmwf_charts.derivation import RECIPES, derived_stream, servable_params
from ecmwf_charts.reader import RunExpected, StepResult, StreamResult
from ecmwf_charts.store import Run


# -- Bolton 1980 (2d from 2t + 2r) --

class TestBolton2d:
    """Td = 243.5γ / (17.67 − γ), γ = ln(RH/100) + 17.67·T/(T+243.5)."""

    def _compute(self, t, rh):
        recipe = RECIPES["2d"][0]
        result = recipe.compute({"2t": [t], "2r": [rh]})
        return result[0]

    def test_saturation_means_dewpoint_equals_temperature(self):
        """At RH=100%, dewpoint equals the air temperature."""
        td = self._compute(20.0, 100.0)
        assert abs(td - 20.0) < 0.01

    def test_known_value_matches_reference(self):
        """T=20°C, RH=50% → Td ≈ 9.27°C (Bolton). Tolerance covers
        formulation differences vs Magnus/Sonntag (~0.1°C)."""
        td = self._compute(20.0, 50.0)
        assert abs(td - 9.27) < 0.1

    def test_dewpoint_never_exceeds_temperature(self):
        """Dewpoint ≤ air temperature for any RH ≤ 100."""
        for t in [-20.0, 0.0, 10.0, 30.0]:
            for rh in [10.0, 50.0, 99.9]:
                td = self._compute(t, rh)
                assert td <= t + 1e-6

    def test_propagates_none_in_either_dep(self):
        assert self._compute(None, 50.0) is None
        assert self._compute(20.0, None) is None
        assert self._compute(None, None) is None

    def test_zero_or_negative_rh_returns_none(self):
        """log(RH/100) is undefined at RH ≤ 0 — return None rather than NaN."""
        assert self._compute(20.0, 0.0) is None
        assert self._compute(20.0, -5.0) is None

    def test_per_member_array_handled(self):
        """compute operates elementwise over the per-member arrays at one
        (vt, mt) point."""
        result = RECIPES["2d"][0].compute({
            "2t": [20.0, 10.0, None],
            "2r": [50.0, 80.0, 60.0],
        })
        assert len(result) == 3
        assert result[2] is None  # None dep propagates per-member


# -- Random-overlap TCC --

class TestDewpointFromQAt850:
    """``dpt@850hPa = magnus_inverse(q@850hPa, t@850hPa, p=850)``. AIFS-side
    derivation — IFS publishes d at PL directly so this recipe doesn't
    fire there. Reference values from metpy's
    ``dewpoint_from_specific_humidity``."""

    def _compute(self, t_c, q_gkg):
        recipe = RECIPES["dpt@850hPa"][0]
        return recipe.compute({
            "t@850hPa": [t_c], "q@850hPa": [q_gkg],
        })[0]

    def test_known_reference_mild_air(self):
        # T=10°C, q=5 g/kg at 850 hPa
        assert abs(self._compute(10.0, 5.0) - 1.505) < 0.1

    def test_known_reference_warm_humid(self):
        # T=20°C, q=10 g/kg at 850 hPa
        assert abs(self._compute(20.0, 10.0) - 11.527) < 0.1

    def test_known_reference_cold_dry(self):
        # T=-5°C, q=2 g/kg at 850 hPa
        assert abs(self._compute(-5.0, 2.0) - (-10.622)) < 0.1

    def test_dewpoint_never_exceeds_temperature(self):
        # Td ≤ T for physically possible (T, q) pairs. Saturation q drops
        # sharply with temperature, so each T gets a q value well below
        # saturation: ~0.5 g/kg at -20°C, ~15 g/kg at 20°C.
        for t, q_max in [(-20.0, 0.5), (0.0, 3.0), (10.0, 7.0), (20.0, 14.0)]:
            for q in [q_max * 0.2, q_max * 0.6, q_max]:
                td = self._compute(t, q)
                assert td <= t + 1e-6

    def test_propagates_none(self):
        assert self._compute(None, 5.0) is None
        assert self._compute(10.0, None) is None

    def test_zero_or_negative_q_returns_none(self):
        assert self._compute(10.0, 0.0) is None
        assert self._compute(10.0, -1.0) is None


class TestDewpointFromRAt850:
    """``dpt@850hPa = magnus_inverse(t@850hPa, r@850hPa)``. GEPS-side
    variant -- the ensemble publishes RH at PL but no SPFH, so the
    q-based recipe can't fire. Same Magnus/Bolton 1980 form as the
    surface ``_bolton_2d`` recipe but evaluated at the PL temperature
    and RH; Td depends only on vapour pressure, not on which level
    we're at, so the formula is level-agnostic."""

    def _compute(self, t_c, rh):
        # The r+t variant is the second recipe under the dpt@850hPa key
        # (the q+t variant from the GDPS/IFS path comes first so q-rich
        # models prefer it). Walk the list to find the one whose deps
        # name r@850hPa.
        recipe = next(
            r for r in RECIPES["dpt@850hPa"]
            if "r@850hPa" in r.deps
        )
        return recipe.compute({
            "t@850hPa": [t_c], "r@850hPa": [rh],
        })[0]

    def test_saturation_means_dewpoint_equals_temperature(self):
        """At RH=100%, dewpoint equals air temperature (level-independent)."""
        assert abs(self._compute(5.0, 100.0) - 5.0) < 0.01

    def test_known_value_matches_reference(self):
        # T=5°C, RH=50% -> Td ≈ -4.62°C (Bolton/Magnus).
        assert abs(self._compute(5.0, 50.0) - (-4.62)) < 0.1

    def test_dewpoint_never_exceeds_temperature(self):
        for t in [-30.0, -10.0, 0.0, 10.0]:
            for rh in [10.0, 50.0, 99.9]:
                assert self._compute(t, rh) <= t + 1e-6

    def test_propagates_none(self):
        assert self._compute(None, 50.0) is None
        assert self._compute(5.0, None) is None

    def test_zero_or_negative_rh_returns_none(self):
        assert self._compute(5.0, 0.0) is None
        assert self._compute(5.0, -10.0) is None


class TestDewpointFromRAt700:
    """Mirror of the 850-hPa r+t recipe but at 700 hPa. The Magnus form
    is level-agnostic so values match the 850 implementation when given
    the same (T, RH); the test pins behaviour at the new level the recipe
    table now keys on."""

    def _compute(self, t_c, rh):
        recipe = next(
            r for r in RECIPES["dpt@700hPa"]
            if "r@700hPa" in r.deps
        )
        return recipe.compute({
            "t@700hPa": [t_c], "r@700hPa": [rh],
        })[0]

    def test_saturation_means_dewpoint_equals_temperature(self):
        assert abs(self._compute(-5.0, 100.0) - (-5.0)) < 0.01

    def test_known_value_at_700_matches_850_for_same_inputs(self):
        # Td depends on vapour content, not on the pressure label we
        # attach to the recipe. Same (T, RH) at 700 produces the same
        # Td as at 850; the level appears in the key only because the
        # recipe table indexes outputs by level.
        from ecmwf_charts.derivation import RECIPES
        r700 = next(r for r in RECIPES["dpt@700hPa"] if "r@700hPa" in r.deps)
        r850 = next(r for r in RECIPES["dpt@850hPa"] if "r@850hPa" in r.deps)
        v700 = r700.compute({"t@700hPa": [5.0], "r@700hPa": [50.0]})[0]
        v850 = r850.compute({"t@850hPa": [5.0], "r@850hPa": [50.0]})[0]
        assert abs(v700 - v850) < 1e-9


class TestWetBulbPotentialFromTDAt850:
    """``thw@850hPa = davies_jones(bolton_thetae(t@850hPa, dpt@850hPa, p=850))``.
    Reference values from metpy's ``wet_bulb_potential_temperature``.
    Bolton 1980 θ_e + Davies-Jones 2008 θ_w inversion."""

    def _compute(self, t_c, td_c):
        recipe = RECIPES["thw@850hPa"][0]
        return recipe.compute({
            "t@850hPa": [t_c], "dpt@850hPa": [td_c],
        })[0]

    @pytest.mark.parametrize("t,td,expected", [
        (10.0,   5.0, 14.099),
        (20.0,  15.0, 22.452),
        ( 0.0,  -5.0,  5.958),
        (-10.0, -15.0, -2.241),
        (15.0,  12.0, 19.285),
    ])
    def test_known_references(self, t, td, expected):
        # Tolerance covers the difference between our Bolton+Davies-Jones
        # implementation and metpy's; both target <0.1°C of the underlying
        # thermodynamics, so ~0.2°C is safe headroom.
        assert abs(self._compute(t, td) - expected) < 0.2

    def test_propagates_none(self):
        assert self._compute(None, 5.0) is None
        assert self._compute(10.0, None) is None


class TestWindSpeed:
    """Wind speed magnitude is sqrt(u² + v²) per member at each (vt, mt)
    point. Same recipe shape applies at surface (10u, 10v → 10si) and at
    pressure levels (u@850hPa, v@850hPa → ws@850hPa)."""

    def test_surface_recipe_computes_magnitude(self):
        result = RECIPES["10si"][0].compute({"10u": [3.0], "10v": [4.0]})
        assert abs(result[0] - 5.0) < 1e-6

    def test_pressure_level_recipe_computes_magnitude(self):
        result = RECIPES["ws@850hPa"][0].compute({
            "u@850hPa": [6.0], "v@850hPa": [8.0],
        })
        assert abs(result[0] - 10.0) < 1e-6

    def test_zero_components_yield_zero(self):
        result = RECIPES["10si"][0].compute({"10u": [0.0], "10v": [0.0]})
        assert result[0] == 0.0

    def test_negative_components_still_yield_positive_magnitude(self):
        result = RECIPES["10si"][0].compute({"10u": [-3.0], "10v": [-4.0]})
        assert abs(result[0] - 5.0) < 1e-6

    def test_propagates_none(self):
        assert RECIPES["10si"][0].compute({"10u": [None], "10v": [4.0]})[0] is None
        assert RECIPES["10si"][0].compute({"10u": [3.0], "10v": [None]})[0] is None

    def test_per_member_array_handled(self):
        result = RECIPES["10si"][0].compute({
            "10u": [3.0, 0.0, None],
            "10v": [4.0, 5.0, 2.0],
        })
        assert abs(result[0] - 5.0) < 1e-6
        assert result[1] == 5.0
        assert result[2] is None


class TestWindComponents:
    """u/v components from wind speed + meteorological direction (degrees,
    the direction the wind blows FROM): u = -s·sinθ (eastward), v = -s·cosθ
    (northward). The inverse of the speed recipe — for sources that publish
    speed+direction instead of components (Met Office: 10si, 10wdir → 10u/10v),
    so the wind-rose, which consumes u/v, works uniformly across models."""

    def test_from_north_blows_southward(self):
        # wind FROM north (0°) blows toward the south: v negative, u ≈ 0
        assert RECIPES["10u"][0].compute({"10si": [5.0], "10wdir": [0.0]})[0] == pytest.approx(0.0, abs=1e-9)
        assert RECIPES["10v"][0].compute({"10si": [5.0], "10wdir": [0.0]})[0] == pytest.approx(-5.0)

    def test_from_east_blows_westward(self):
        assert RECIPES["10u"][0].compute({"10si": [5.0], "10wdir": [90.0]})[0] == pytest.approx(-5.0)
        assert RECIPES["10v"][0].compute({"10si": [5.0], "10wdir": [90.0]})[0] == pytest.approx(0.0, abs=1e-9)

    def test_from_west_blows_eastward(self):
        assert RECIPES["10u"][0].compute({"10si": [5.0], "10wdir": [270.0]})[0] == pytest.approx(5.0)

    def test_roundtrip_through_speed_recovers_magnitude(self):
        # (s, dir) → u, v → speed returns s; the components are consistent
        # with the existing 10si recipe.
        s, d = 7.3, 217.0
        u = RECIPES["10u"][0].compute({"10si": [s], "10wdir": [d]})[0]
        v = RECIPES["10v"][0].compute({"10si": [s], "10wdir": [d]})[0]
        assert RECIPES["10si"][0].compute({"10u": [u], "10v": [v]})[0] == pytest.approx(s)

    def test_propagates_none(self):
        assert RECIPES["10u"][0].compute({"10si": [None], "10wdir": [90.0]})[0] is None
        assert RECIPES["10v"][0].compute({"10si": [5.0], "10wdir": [None]})[0] is None

    def test_per_member_array_handled(self):
        u = RECIPES["10u"][0].compute({"10si": [5.0, 10.0], "10wdir": [90.0, 270.0]})
        assert u[0] == pytest.approx(-5.0)
        assert u[1] == pytest.approx(10.0)

    def test_metoffice_serves_uv_from_native_speed_dir(self):
        # ukmo-global publishes 10si + 10wdir natively; 10u/10v must become
        # servable so the wind-rose (which fetches u/v) works for it.
        servable = servable_params("ukmo-global", "fc")
        assert {"10u", "10v"}.issubset(servable)


class TestRandomOverlapTcc:
    """TCC = 1 − (1−L)(1−M)(1−H), values in % (0–100)."""

    def _compute(self, l, m, h):
        result = RECIPES["tcc"][0].compute({"lcc": [l], "mcc": [m], "hcc": [h]})
        return result[0]

    def test_all_clear_means_zero(self):
        assert self._compute(0.0, 0.0, 0.0) == 0.0

    def test_any_fully_overcast_means_total_overcast(self):
        for combo in [(100.0, 0.0, 0.0), (0.0, 100.0, 0.0), (0.0, 0.0, 100.0)]:
            assert abs(self._compute(*combo) - 100.0) < 1e-6

    def test_equal_layers_50pct_yields_87_5(self):
        """0.5 + 0.5 + 0.5 → 1 − 0.5³ = 0.875 = 87.5%."""
        assert abs(self._compute(50.0, 50.0, 50.0) - 87.5) < 1e-6

    def test_propagates_none_in_any_layer(self):
        assert self._compute(None, 50.0, 50.0) is None
        assert self._compute(50.0, None, 50.0) is None
        assert self._compute(50.0, 50.0, None) is None


# -- Sum (tp = tirf + tsnowp + tgrp) --

class TestSumTp:
    """tp = liquid + snow + graupel, all in mm. Definitional sum, exact.
    AROME-flavoured variant -- ARPEGE-flavour gets its own class below."""

    def _compute(self, rain, snow, graupel):
        # Pick the variant whose deps match AROME's component shape;
        # robust to ordering changes in the recipe list.
        recipe = next(
            r for r in RECIPES["tp"]
            if set(r.deps) == {"tirf", "tsnowp", "tgrp"}
        )
        result = recipe.compute(
            {"tirf": [rain], "tsnowp": [snow], "tgrp": [graupel]},
        )
        return result[0]

    def test_simple_sum(self):
        assert self._compute(1.0, 2.0, 0.5) == 3.5

    def test_zero_all_yields_zero(self):
        assert self._compute(0.0, 0.0, 0.0) == 0.0

    def test_propagates_none(self):
        """If any component is None at a step, the total is unknown."""
        assert self._compute(None, 1.0, 0.5) is None
        assert self._compute(1.0, None, 0.5) is None


class TestSumTpArpege:
    """Météo-France ARPEGE products partition precipitation differently
    from AROME — 4 components: convective vs large-scale, rain vs snow
    (crr, lsrr, csfwe, lsfwe). Their sum is the same physical total
    precipitation; the tp recipe set must include a variant matching
    this dep shape so both AROME and ARPEGE-family models derive tp
    consistently."""

    def _recipe(self):
        # The tp recipe set picks the variant whose deps match. Locate
        # the ARPEGE-shape variant by exact dep set rather than index
        # to keep the test robust to ordering changes.
        candidates = [
            r for r in RECIPES["tp"]
            if set(r.deps) == {"crr", "lsrr", "csfwe", "lsfwe"}
        ]
        assert len(candidates) == 1, (
            f"expected exactly one tp variant for ARPEGE components, "
            f"got {candidates}"
        )
        return candidates[0]

    def test_simple_sum_of_four(self):
        out = self._recipe().compute({
            "crr":   [1.0], "lsrr":  [2.0],
            "csfwe": [0.5], "lsfwe": [0.3],
        })
        assert out == [3.8]

    def test_zero_all_yields_zero(self):
        out = self._recipe().compute({
            "crr":   [0.0], "lsrr":  [0.0],
            "csfwe": [0.0], "lsfwe": [0.0],
        })
        assert out == [0.0]

    def test_propagates_none(self):
        """If any component is None at a step, the total is unknown."""
        out = self._recipe().compute({
            "crr":   [None], "lsrr":  [1.0],
            "csfwe": [0.5],  "lsfwe": [0.3],
        })
        assert out == [None]


# -- servable_params helper --

class TestServableParams:
    """servable_params(model, mt) = stored_params(model, mt) ∪ {derivable
    via RECIPES}. The reader uses this to decide which (run, param) pairs
    the stream will emit per bucket, including via derivation."""

    def test_aifs_cf_chains_d_and_thw_from_q_t(self):
        """AIFS (cf) natively serves 2d, tp, tcc plus the synoptic-page PL
        set (t/u/v/q at 850 hPa and tcw). On top, chained derivation adds
        ``dpt@850hPa`` (from q+t) and ``thw@850hPa`` (from t+derived d).
        The thw recipe declares deps on ``dpt@850hPa``, which isn't native
        to AIFS — the fixpoint catches it because d is itself derivable."""
        assert servable_params("aifs", "cf") == {
            "2t", "2d", "10u", "10v", "tp", "tcc",
            "t@850hPa", "u@850hPa", "v@850hPa", "q@850hPa", "tcw",
            "dpt@850hPa",
            "thw@850hPa",
            "10si",
            "ws@850hPa",
        }

    def test_arome_fc_gains_2d_tp_tcc_via_derivation(self):
        """AROME (fc) publishes 2t+2r (→2d), tirf+tsnowp+tgrp (→tp),
        hcc+mcc+lcc (→tcc) — all three derivations apply."""
        ps = servable_params("arome-france", "fc")
        assert "2d" in ps and "tp" in ps and "tcc" in ps
        # Natives still present
        assert "2t" in ps and "2r" in ps and "hcc" in ps

    def test_gem_pf_picks_r_t_variant_for_dpt_at_850(self):
        """GEPS publishes r@850hPa + t@850hPa for pf, not q. The servable
        set for (gem, pf) must include dpt@850hPa via the r+t recipe
        variant — the q+t variant doesn't apply because q@850hPa isn't
        in this bucket."""
        ps = servable_params("gem", "pf")
        assert "dpt@850hPa" in ps
        # r@850hPa is the actual native in this bucket; q@850hPa is not.
        assert "r@850hPa" in ps and "q@850hPa" not in ps

    def test_gem_fc_picks_q_t_variant_for_dpt_at_850(self):
        """GDPS publishes q@850hPa + t@850hPa for fc. servable for
        (gem, fc) includes dpt@850hPa via the q+t variant, and q@850hPa
        is the native dep here (r@850hPa isn't)."""
        ps = servable_params("gem", "fc")
        assert "dpt@850hPa" in ps
        assert "q@850hPa" in ps and "r@850hPa" not in ps

    def test_raises_for_unknown_model(self):
        with pytest.raises(ValueError):
            servable_params("nonexistent-model", "fc")


# -- derived_stream wrapper --

def _fake_inner(*, inner_points, expected_per_run):
    """Return a stream callable that yields the given StepResults and
    exposes the given per-run expected. Captures the params passed so
    tests can assert the wrapper expanded them correctly. Matches the
    StreamFn Protocol from reader.py."""
    captured = {}

    async def gen_points():
        for sr in inner_points:
            yield sr

    async def stream(params, lat, lon, runs, *, since=None, until=None):
        from ecmwf_charts.param import Param
        captured["params"] = list(params)
        return StreamResult(
            lat=lat, lon=lon,
            params=[Param.from_code(p) for p in params],
            expected=expected_per_run,
            points=gen_points(),
            _stop_event=asyncio.Event(),
        )

    stream.captured = captured  # type: ignore[attr-defined]
    return stream


def _arome_run():
    return Run(model="arome-france", init_time=datetime(2026, 5, 1, 6))


def _aifs_run():
    return Run(model="aifs", init_time=datetime(2026, 5, 1, 0))


async def _collect(async_iter):
    return [x async for x in async_iter]


class TestDerivedStreamRouting:
    """The wrapper expands the inner params request from {client wants} to
    {natives the inner stream needs to deliver} for each run, then maps
    inner StepResults back to client-facing params (direct or derived)."""

    @pytest.mark.asyncio
    async def test_expands_request_to_deps_for_derived_param(self):
        """Client wants 2d for AROME; AROME has no native 2d but has 2t+2r.
        The wrapper must ask the inner reader for [2t, 2r], not [2d]."""
        arome = _arome_run()
        inner = _fake_inner(
            inner_points=[],
            expected_per_run={arome.id: RunExpected(
                model="arome-france", init_time="2026-05-01T06:00:00",
                valid_times=[], member_types=["fc"], params=["2t", "2r"],
            )},
        )
        await derived_stream(inner, ["2d"], 48.86, 2.35, [arome])
        assert set(inner.captured["params"]) == {"2t", "2r"}

    @pytest.mark.asyncio
    async def test_passes_through_stored_params_unchanged(self):
        """Client wants 2t for AROME; AROME has it natively. Inner gets
        [2t] verbatim and the StepResult passes through as-is."""
        arome = _arome_run()
        sr = StepResult(
            run_id=arome.id, model="arome-france",
            valid_time="2026-05-01T06:00:00", member_type="fc",
            param="2t", values=[15.0],
        )
        inner = _fake_inner(
            inner_points=[sr],
            expected_per_run={arome.id: RunExpected(
                model="arome-france", init_time="2026-05-01T06:00:00",
                valid_times=["2026-05-01T06:00:00"], member_types=["fc"],
                params=["2t"],
            )},
        )
        result = await derived_stream(inner, ["2t"], 48.86, 2.35, [arome])
        points = await _collect(result.points)
        assert inner.captured["params"] == ["2t"]
        assert len(points) == 1
        assert points[0].param == "2t"
        assert points[0].values == [15.0]

    @pytest.mark.asyncio
    async def test_mixed_request_inner_fetches_union(self):
        """Client wants [2t, 2d] for AROME; 2t is native (direct) and 2d
        is derived from 2t+2r. Inner fetch is the union {2t, 2r}; 2t is
        used both directly AND as a dep."""
        arome = _arome_run()
        inner = _fake_inner(
            inner_points=[],
            expected_per_run={arome.id: RunExpected(
                model="arome-france", init_time="2026-05-01T06:00:00",
                valid_times=[], member_types=["fc"], params=["2t", "2r"],
            )},
        )
        await derived_stream(inner, ["2t", "2d"], 48.86, 2.35, [arome])
        assert set(inner.captured["params"]) == {"2t", "2r"}

    @pytest.mark.asyncio
    async def test_native_2d_passes_through_for_aifs(self):
        """Client wants 2d for AIFS; AIFS publishes 2d natively. No
        derivation involved -- inner gets [2d] verbatim."""
        aifs = _aifs_run()
        inner = _fake_inner(
            inner_points=[],
            expected_per_run={aifs.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[], member_types=["fc"], params=["2d"],
            )},
        )
        await derived_stream(inner, ["2d"], 48.86, 2.35, [aifs])
        assert inner.captured["params"] == ["2d"]


class TestDerivedStreamEmission:
    """When inner StepResults arrive, the wrapper buffers by
    (run_id, vt, mt) and emits a derived StepResult once every dep
    for a recipe is present at that key."""

    @pytest.mark.asyncio
    async def test_emits_2d_after_both_deps_arrive(self):
        arome = _arome_run()
        vt = "2026-05-01T06:00:00"
        sr_2t = StepResult(run_id=arome.id, model="arome-france",
                           valid_time=vt, member_type="fc",
                           param="2t", values=[20.0])
        sr_2r = StepResult(run_id=arome.id, model="arome-france",
                           valid_time=vt, member_type="fc",
                           param="2r", values=[50.0])
        inner = _fake_inner(
            inner_points=[sr_2t, sr_2r],
            expected_per_run={arome.id: RunExpected(
                model="arome-france", init_time="2026-05-01T06:00:00",
                valid_times=[vt], member_types=["fc"], params=["2t", "2r"],
            )},
        )
        result = await derived_stream(inner, ["2d"], 48.86, 2.35, [arome])
        points = await _collect(result.points)
        # Only 2d was requested -- 2t / 2r are deps, not passed through
        params = [p.param for p in points]
        assert params == ["2d"]
        # Bolton at T=20°C, RH=50% gives ~9.27°C
        assert abs(points[0].values[0] - 9.27) < 0.1

    @pytest.mark.asyncio
    async def test_no_emit_when_a_dep_never_arrives(self):
        """Only 2t arrives -- 2r never does. No derived 2d emitted."""
        arome = _arome_run()
        vt = "2026-05-01T06:00:00"
        sr_2t = StepResult(run_id=arome.id, model="arome-france",
                           valid_time=vt, member_type="fc",
                           param="2t", values=[20.0])
        inner = _fake_inner(
            inner_points=[sr_2t],
            expected_per_run={arome.id: RunExpected(
                model="arome-france", init_time="2026-05-01T06:00:00",
                valid_times=[vt], member_types=["fc"], params=["2t", "2r"],
            )},
        )
        result = await derived_stream(inner, ["2d"], 48.86, 2.35, [arome])
        points = await _collect(result.points)
        assert points == []

    @pytest.mark.asyncio
    async def test_direct_and_derived_emitted_when_both_requested(self):
        arome = _arome_run()
        vt = "2026-05-01T06:00:00"
        sr_2t = StepResult(run_id=arome.id, model="arome-france",
                           valid_time=vt, member_type="fc",
                           param="2t", values=[20.0])
        sr_2r = StepResult(run_id=arome.id, model="arome-france",
                           valid_time=vt, member_type="fc",
                           param="2r", values=[100.0])
        inner = _fake_inner(
            inner_points=[sr_2t, sr_2r],
            expected_per_run={arome.id: RunExpected(
                model="arome-france", init_time="2026-05-01T06:00:00",
                valid_times=[vt], member_types=["fc"], params=["2t", "2r"],
            )},
        )
        result = await derived_stream(inner, ["2t", "2d"], 48.86, 2.35, [arome])
        points = await _collect(result.points)
        params = [p.param for p in points]
        assert "2t" in params and "2d" in params
        # At RH=100, Td == T
        d2 = next(p for p in points if p.param == "2d")
        assert abs(d2.values[0] - 20.0) < 0.01

    @pytest.mark.asyncio
    async def test_chained_derivation_fires_in_dependency_order(self):
        """AIFS requests ``thw@850hPa``. AIFS has no native ``dpt@850hPa``,
        so the wrapper must resolve the chain: d derived from q+t, then
        thw derived from t+d. Inner stream gets the leaves (q+t), the
        wrapper composes d in the buffer and feeds it to thw."""
        aifs = _aifs_run()
        vt = "2026-05-01T06:00:00"
        sr_t = StepResult(run_id=aifs.id, model="aifs",
                          valid_time=vt, member_type="fc",
                          param="t@850hPa", values=[10.0])
        sr_q = StepResult(run_id=aifs.id, model="aifs",
                          valid_time=vt, member_type="fc",
                          param="q@850hPa", values=[5.0])  # g/kg
        inner = _fake_inner(
            inner_points=[sr_t, sr_q],
            expected_per_run={aifs.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[vt], member_types=["fc"],
                params=["t@850hPa", "q@850hPa"],
            )},
        )
        result = await derived_stream(inner, ["thw@850hPa"], 0.0, 0.0, [aifs])
        # Inner fetched only the leaves; chained d isn't a native, so
        # the wrapper resolved it via recipe rather than asking inner.
        assert set(inner.captured["params"]) == {"t@850hPa", "q@850hPa"}
        points = await _collect(result.points)
        params = [p.param for p in points]
        # The user asked only for thw — d is the chained intermediate
        # and must not leak to the stream.
        assert params == ["thw@850hPa"]

    @pytest.mark.asyncio
    async def test_chained_intermediate_emitted_when_explicitly_requested(self):
        """If the client requests both ``dpt@850hPa`` and ``thw@850hPa``
        on AIFS, the intermediate stops being an intermediate — it's a
        first-class request and must be yielded too."""
        aifs = _aifs_run()
        vt = "2026-05-01T06:00:00"
        sr_t = StepResult(run_id=aifs.id, model="aifs",
                          valid_time=vt, member_type="fc",
                          param="t@850hPa", values=[10.0])
        sr_q = StepResult(run_id=aifs.id, model="aifs",
                          valid_time=vt, member_type="fc",
                          param="q@850hPa", values=[5.0])
        inner = _fake_inner(
            inner_points=[sr_t, sr_q],
            expected_per_run={aifs.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[vt], member_types=["fc"],
                params=["t@850hPa", "q@850hPa"],
            )},
        )
        result = await derived_stream(
            inner, ["dpt@850hPa", "thw@850hPa"], 0.0, 0.0, [aifs],
        )
        points = await _collect(result.points)
        params = sorted(p.param for p in points)
        assert params == ["dpt@850hPa", "thw@850hPa"]

    @pytest.mark.asyncio
    async def test_chained_expected_excludes_intermediate(self):
        """``expected[run].params`` advertises what the client asked for
        and the run can serve — chained intermediates the client didn't
        request stay hidden."""
        aifs = _aifs_run()
        inner = _fake_inner(
            inner_points=[],
            expected_per_run={aifs.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[], member_types=["fc"],
                params=["t@850hPa", "q@850hPa"],
            )},
        )
        result = await derived_stream(inner, ["thw@850hPa"], 0.0, 0.0, [aifs])
        # Only thw — d is an intermediate, not part of the client surface.
        assert set(result.expected[aifs.id].params) == {"thw@850hPa"}

    @pytest.mark.asyncio
    async def test_expected_run_params_reflects_servable_not_inner(self):
        """The wrapper rewrites expected[run].params from the inner's
        deps-list back to the client's original requested params, filtered
        to those the run can actually serve (directly or via derivation)."""
        arome = _arome_run()
        inner = _fake_inner(
            inner_points=[],
            expected_per_run={arome.id: RunExpected(
                model="arome-france", init_time="2026-05-01T06:00:00",
                valid_times=[], member_types=["fc"], params=["2t", "2r"],
            )},
        )
        result = await derived_stream(inner, ["2t", "2d"], 48.86, 2.35, [arome])
        # AROME serves both 2t (native) and 2d (derived)
        assert set(result.expected[arome.id].params) == {"2t", "2d"}


def _gem_run():
    return Run(model="gem", init_time=datetime(2026, 5, 1, 0))


class TestPerMemberTypeRouting:
    """gem has two products with disjoint extras per bucket: GDPS (fc)
    publishes native 2d and q@850hPa, GEPS (pf) publishes 2r and r@850hPa
    instead. The wrapper must route per (run, mt) so a request for 2d on
    gem serves fc directly and pf via the bolton recipe, and a request
    for dpt@850hPa picks the q+t variant for fc but the r+t variant for
    pf -- the same model, the same output param, different recipes per
    bucket."""

    @pytest.mark.asyncio
    async def test_2d_direct_for_fc_derived_for_pf(self):
        """fc-2d arrives native from GDPS and passes through; pf-2d is not
        native to GEPS and must be derived from pf-2t+pf-2r."""
        gem = _gem_run()
        vt = "2026-05-01T03:00:00"
        fc_2d = StepResult(run_id=gem.id, model="gem", valid_time=vt,
                           member_type="fc", param="2d", values=[5.0])
        pf_2t = StepResult(run_id=gem.id, model="gem", valid_time=vt,
                           member_type="pf", param="2t", values=[20.0, 22.0])
        pf_2r = StepResult(run_id=gem.id, model="gem", valid_time=vt,
                           member_type="pf", param="2r", values=[100.0, 50.0])
        inner = _fake_inner(
            inner_points=[fc_2d, pf_2t, pf_2r],
            expected_per_run={gem.id: RunExpected(
                model="gem", init_time="2026-05-01T00:00:00",
                valid_times=[vt], member_types=["fc", "pf"],
                # Inner advertises union of natives across mts; the wrapper
                # rewrites this to the client surface.
                params=["2d", "2t", "2r"],
            )},
        )
        result = await derived_stream(inner, ["2d"], 45.0, -75.0, [gem])
        points = await _collect(result.points)
        by_mt = {p.member_type: p for p in points if p.param == "2d"}
        # Both buckets emit 2d, but via different paths.
        assert set(by_mt) == {"fc", "pf"}
        # fc-2d passed through unchanged
        assert by_mt["fc"].values == [5.0]
        # pf-2d derived: RH=100 -> Td == T; RH=50 at T=22 -> ~11.1
        assert abs(by_mt["pf"].values[0] - 20.0) < 0.01
        assert abs(by_mt["pf"].values[1] - 11.1) < 0.1

    @pytest.mark.asyncio
    async def test_dpt_at_850_picks_per_mt_variant(self):
        """gem fc has q+t native, gem pf has r+t native -- the same output
        param ``dpt@850hPa`` must derive from the q+t variant in the fc
        bucket and the r+t variant in the pf bucket."""
        gem = _gem_run()
        vt = "2026-05-01T03:00:00"
        # fc bucket: q + t in g/kg and degC
        fc_t = StepResult(run_id=gem.id, model="gem", valid_time=vt,
                          member_type="fc", param="t@850hPa", values=[10.0])
        fc_q = StepResult(run_id=gem.id, model="gem", valid_time=vt,
                          member_type="fc", param="q@850hPa", values=[5.0])
        # pf bucket: r + t in % and degC
        pf_t = StepResult(run_id=gem.id, model="gem", valid_time=vt,
                          member_type="pf", param="t@850hPa", values=[10.0])
        pf_r = StepResult(run_id=gem.id, model="gem", valid_time=vt,
                          member_type="pf", param="r@850hPa", values=[80.0])
        inner = _fake_inner(
            inner_points=[fc_t, fc_q, pf_t, pf_r],
            expected_per_run={gem.id: RunExpected(
                model="gem", init_time="2026-05-01T00:00:00",
                valid_times=[vt], member_types=["fc", "pf"],
                params=["t@850hPa", "q@850hPa", "r@850hPa"],
            )},
        )
        result = await derived_stream(
            inner, ["dpt@850hPa"], 45.0, -75.0, [gem],
        )
        points = await _collect(result.points)
        by_mt = {p.member_type: p for p in points if p.param == "dpt@850hPa"}
        # Both buckets must emit dpt@850hPa via their respective recipe.
        assert set(by_mt) == {"fc", "pf"}
        # Sanity: both produce a finite value (different physics inputs,
        # different magnitudes, but both valid dewpoints below 10°C).
        assert by_mt["fc"].values[0] is not None
        assert by_mt["pf"].values[0] is not None
        assert by_mt["fc"].values[0] < 10.0
        assert by_mt["pf"].values[0] < 10.0

    @pytest.mark.asyncio
    async def test_inner_fetch_unions_per_mt_deps(self):
        """For a 2d request on gem, fc needs 2d directly and pf needs the
        bolton deps 2t+2r -- inner_fetch is the union across mts."""
        gem = _gem_run()
        inner = _fake_inner(
            inner_points=[],
            expected_per_run={gem.id: RunExpected(
                model="gem", init_time="2026-05-01T00:00:00",
                valid_times=[], member_types=["fc", "pf"],
                params=["2d", "2t", "2r"],
            )},
        )
        await derived_stream(inner, ["2d"], 45.0, -75.0, [gem])
        # fc contributes {2d} (direct); pf contributes {2t, 2r} (deps).
        assert set(inner.captured["params"]) == {"2d", "2t", "2r"}


class TestResolveRecipes:
    """``_resolve_recipes`` builds the {derived_param: Recipe} chain for the
    requested params depth-first, so chained intermediates land in the dict
    before their consumers. It is cycle-safe: a dep that's mid-resolution is
    treated as unsatisfiable, so a cyclic recipe variant is skipped in favour
    of an acyclic one (the recipe graph has a real cycle, 10si<->10u/10v)."""

    def test_chained_intermediate_precedes_consumer(self):
        from ecmwf_charts.derivation import _resolve_recipes
        # thw@850 <- (t@850, dpt@850); dpt@850 <- (r@850, t@850). r,t native.
        natives = {"t@850hPa", "r@850hPa"}
        servable = {"t@850hPa", "r@850hPa", "dpt@850hPa", "thw@850hPa"}
        rr = _resolve_recipes(["thw@850hPa"], natives, servable)
        keys = list(rr)
        assert "dpt@850hPa" in rr and "thw@850hPa" in rr
        assert keys.index("dpt@850hPa") < keys.index("thw@850hPa")

    def test_resolves_components_from_native_speed_dir(self):
        from ecmwf_charts.derivation import _resolve_recipes
        natives = {"10si", "10wdir"}
        servable = {"10si", "10wdir", "10u", "10v"}
        rr = _resolve_recipes(["10u", "10v"], natives, servable)
        assert set(rr) == {"10u", "10v"}
        assert rr["10u"].deps == ["10si", "10wdir"]

    def test_native_param_yields_no_recipe(self):
        from ecmwf_charts.derivation import _resolve_recipes
        assert _resolve_recipes(["10si"], {"10si"}, {"10si"}) == {}

    def test_cyclic_variant_skipped_for_acyclic_without_hanging(self, monkeypatch):
        # X has a cyclic variant (X<-Y) listed BEFORE its bootstrap (X<-N);
        # Y<-X closes the loop. servable_params bootstraps {N,X,Y} via X<-N,
        # but a naive resolver greedily picks X<-Y and recurses forever.
        import ecmwf_charts.derivation as d
        from ecmwf_charts.derivation import Recipe, _resolve_recipes
        dummy = lambda v: []
        monkeypatch.setattr(d, "RECIPES", {
            "X": [Recipe(deps=["Y"], compute=dummy), Recipe(deps=["N"], compute=dummy)],
            "Y": [Recipe(deps=["X"], compute=dummy)],
        })
        rr = _resolve_recipes(["X"], {"N"}, {"N", "X", "Y"})
        assert rr["X"].deps == ["N"]  # acyclic variant chosen; no RecursionError
