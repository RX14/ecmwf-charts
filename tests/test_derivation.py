"""Tests for derivation recipes — physics formulas applied to native params
to produce derived ones (e.g. CMC GEPS doesn't publish 2d natively, so
the reader derives it from 2t + 2r via Bolton 1980).

Recipe tests exercise the pure compute functions.  ``derived_stream``
tests exercise the middleware wrap around a Reader.stream output: a
fake inner stream yields controlled StepResults, the wrapper's expand /
buffer / emit logic is then asserted in isolation from storage."""

import asyncio
import math
from concurrent.futures import Future
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from ecmwf_charts.derivation import (
    _10u_from_speed_dir,
    _10v_from_speed_dir,
    _bolton_2d,
    _deaccumulate,
    _heat_index_lu,
    _rh_from_t_td,
    _tcc_from_layers,
    _utci,
    _wind_speed,
    derived_stream,
    servable_params,
)
from ecmwf_charts.derivation import PointContext
from ecmwf_charts.reader import RunExpected, StepResult, StreamResult
from ecmwf_charts.store import Run

# A request point for recipes that need one; the point-agnostic recipes ignore
# it but still take it, since the engine hands every compute the same ctx.
_CTX = PointContext(lat=51.5, lon=-0.1)

# The cumulative-tp -> mm/h deaccumulator, built from the shared series builder
# exactly as the RECIPES block does; bound here so the behaviour tests can call
# it directly (production inlines it in RECIPES rather than keeping a name).
_avg_tprate = _deaccumulate("avg_tprate", "tp", per_second=False)


class _InlineExecutor:
    """Runs submitted work synchronously in-process, so the async heat-index
    recipe can be exercised without forking real pool workers (each of which
    would import pythermalcomfort/numba). Duck-types Executor.submit -- all
    asyncio's run_in_executor needs."""

    def submit(self, fn, *args):
        f: Future = Future()
        try:
            f.set_result(fn(*args))
        except BaseException as exc:  # mirror the worker's own guard
            f.set_exception(exc)
        return f


# -- Bolton 1980 (2d from 2t + 2r) --

class TestBolton2d:
    """Td = 243.5γ / (17.67 − γ), γ = ln(RH/100) + 17.67·T/(T+243.5)."""

    def _compute(self, t, rh):
        return _bolton_2d({"2t": [t], "2r": [rh]})[0]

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
        result = _bolton_2d({
            "2t": [20.0, 10.0, None],
            "2r": [50.0, 80.0, 60.0],
        })
        assert len(result) == 3
        assert result[2] is None  # None dep propagates per-member


class TestWindSpeed:
    """Wind speed magnitude is sqrt(u² + v²) per member at each (vt, mt)
    point, from surface components (10u, 10v → 10si)."""

    def test_surface_recipe_computes_magnitude(self):
        result = _wind_speed("10u", "10v")({"10u": [3.0], "10v": [4.0]})
        assert abs(result[0] - 5.0) < 1e-6

    def test_zero_components_yield_zero(self):
        result = _wind_speed("10u", "10v")({"10u": [0.0], "10v": [0.0]})
        assert result[0] == 0.0

    def test_negative_components_still_yield_positive_magnitude(self):
        result = _wind_speed("10u", "10v")({"10u": [-3.0], "10v": [-4.0]})
        assert abs(result[0] - 5.0) < 1e-6

    def test_propagates_none(self):
        assert _wind_speed("10u", "10v")({"10u": [None], "10v": [4.0]})[0] is None
        assert _wind_speed("10u", "10v")({"10u": [3.0], "10v": [None]})[0] is None

    def test_per_member_array_handled(self):
        result = _wind_speed("10u", "10v")({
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
        assert _10u_from_speed_dir({"10si": [5.0], "10wdir": [0.0]})[0] == pytest.approx(0.0, abs=1e-9)
        assert _10v_from_speed_dir({"10si": [5.0], "10wdir": [0.0]})[0] == pytest.approx(-5.0)

    def test_from_east_blows_westward(self):
        assert _10u_from_speed_dir({"10si": [5.0], "10wdir": [90.0]})[0] == pytest.approx(-5.0)
        assert _10v_from_speed_dir({"10si": [5.0], "10wdir": [90.0]})[0] == pytest.approx(0.0, abs=1e-9)

    def test_from_west_blows_eastward(self):
        assert _10u_from_speed_dir({"10si": [5.0], "10wdir": [270.0]})[0] == pytest.approx(5.0)

    def test_roundtrip_through_speed_recovers_magnitude(self):
        # (s, dir) → u, v → speed returns s; the components are consistent
        # with the existing 10si recipe.
        s, d = 7.3, 217.0
        u = _10u_from_speed_dir({"10si": [s], "10wdir": [d]})[0]
        v = _10v_from_speed_dir({"10si": [s], "10wdir": [d]})[0]
        assert _wind_speed("10u", "10v")({"10u": [u], "10v": [v]})[0] == pytest.approx(s)

    def test_propagates_none(self):
        assert _10u_from_speed_dir({"10si": [None], "10wdir": [90.0]})[0] is None
        assert _10v_from_speed_dir({"10si": [5.0], "10wdir": [None]})[0] is None

    def test_per_member_array_handled(self):
        u = _10u_from_speed_dir({"10si": [5.0, 10.0], "10wdir": [90.0, 270.0]})
        assert u[0] == pytest.approx(-5.0)
        assert u[1] == pytest.approx(10.0)

    def test_metoffice_serves_uv_from_native_speed_dir(self):
        # ukmo-global publishes 10si + 10wdir natively; 10u/10v must become
        # servable so the wind-rose (which fetches u/v) works for it.
        servable = servable_params("ukmo-global", "fc")
        assert {"10u", "10v"}.issubset(servable)


class TestRelativeHumidity:
    """RH (%) from 2t + 2d (both °C) — the inverse of the Bolton dewpoint
    recipe, sharing its constants so the two round-trip. GEPS publishes 2r
    natively; every other model derives it here to feed humidity-consuming
    recipes (heat index)."""

    def _compute(self, t, td):
        return _rh_from_t_td({"2t": [t], "2d": [td]})[0]

    def test_dewpoint_equal_to_temperature_is_saturation(self):
        assert self._compute(20.0, 20.0) == pytest.approx(100.0)

    def test_round_trips_with_bolton_dewpoint(self):
        # Bolton: T=20, RH=50 → Td≈9.27; inverting that Td recovers RH=50.
        td = _bolton_2d({"2t": [20.0], "2r": [50.0]})[0]
        assert self._compute(20.0, td) == pytest.approx(50.0, abs=1e-6)

    def test_lower_dewpoint_means_drier(self):
        assert self._compute(20.0, 5.0) < self._compute(20.0, 15.0)

    def test_apparent_supersaturation_is_capped_at_100(self):
        # Noisy data can put Td marginally above T; RH must not exceed 100.
        assert self._compute(20.0, 21.0) == pytest.approx(100.0)

    def test_propagates_none_in_either_dep(self):
        assert self._compute(None, 5.0) is None
        assert self._compute(20.0, None) is None

    def test_per_member_array_handled(self):
        result = _rh_from_t_td({
            "2t": [20.0, 20.0, None],
            "2d": [20.0, 5.0, 5.0],
        })
        assert result[0] == pytest.approx(100.0)
        assert result[1] < 100.0
        assert result[2] is None


class TestTccFromLayers:
    """Total cloud cover from low/mid/high cloud layers (lcc, mcc, hcc).

    tcc = 100 * (1 - (1 - lcc/100) * (1 - mcc/100) * (1 - hcc/100))
    Probability of cloud in at least one of the three layers."""

    def _compute(self, lcc, mcc, hcc):
        return _tcc_from_layers({"lcc": [lcc], "mcc": [mcc], "hcc": [hcc]})[0]

    def test_all_clear_gives_zero(self):
        """No cloud in any layer → tcc = 0%."""
        assert self._compute(0.0, 0.0, 0.0) == pytest.approx(0.0)

    def test_one_layer_full_gives_hundred(self):
        """One layer at100% → tcc = 100%."""
        assert self._compute(100.0, 0.0, 0.0) == pytest.approx(100.0)
        assert self._compute(0.0, 100.0, 0.0) == pytest.approx(100.0)
        assert self._compute(0.0, 0.0, 100.0) == pytest.approx(100.0)

    def test_all_layers_half(self):
        """Each layer at50% → tcc = 100*(1-0.5³) = 87.5%."""
        assert self._compute(50.0, 50.0, 50.0) == pytest.approx(87.5)

    def test_asymmetric_layers(self):
        """lcc=30%, mcc=60%, hcc=10%.
        clear = 0.7 * 0.4 * 0.9 = 0.252 → tcc = 74.8%."""
        assert self._compute(30.0, 60.0, 10.0) == pytest.approx(74.8)

    def test_missing_any_layer_is_none(self):
        """If any layer is None, result is None."""
        assert self._compute(None, 50.0, 50.0) is None
        assert self._compute(50.0, None, 50.0) is None
        assert self._compute(50.0, 50.0, None) is None

    def test_multiple_members(self):
        """Works elementwise across members."""
        result = _tcc_from_layers({
            "lcc": [0.0, 100.0, 50.0],
            "mcc": [0.0, 0.0, 50.0],
            "hcc": [0.0, 0.0, 50.0],
        })
        assert result[0] == pytest.approx(0.0)
        assert result[1] == pytest.approx(100.0)
        assert result[2] == pytest.approx(87.5)


class TestHeatIndexLu:
    """Lu & Romps (2022) extended heat index (heatx), °C, from 2t + 2r. The
    per-member solver lives in the picklable worker heat_index_lu_one (run in
    the process pool); the recipe's async compute fans members across the
    pool. These tests pin the worker's contract — faithful delegation, None
    handling, solver-failure isolation — and the async compute's ordering and
    masking, not the library's physics, which it owns upstream."""

    def _one(self, t, rh):
        from ecmwf_charts._heatx_worker import heat_index_lu_one
        return heat_index_lu_one(t, rh)

    def test_delegates_faithfully_to_library(self):
        # Return exactly the library's value — no hardcoded magic number
        # that would rot across pythermalcomfort versions.
        from pythermalcomfort.models import heat_index_lu
        expected = float(heat_index_lu(30.0, 70.0, round_output=False).hi)
        assert self._one(30.0, 70.0) == pytest.approx(expected)

    def test_hot_humid_feels_hotter_than_air(self):
        assert self._one(35.0, 80.0) > 35.0

    def test_cool_is_close_to_air_temperature(self):
        # Humidity has little leverage when cool; heatx ≈ air temp.
        assert self._one(10.0, 50.0) == pytest.approx(10.0, abs=3.0)

    def test_missing_input_is_none(self):
        assert self._one(None, 70.0) is None
        assert self._one(30.0, None) is None

    def test_solver_failure_maps_to_none_not_raised(self, monkeypatch):
        # pythermalcomfort's root solver raises SystemExit (a BaseException,
        # so `except Exception` wouldn't catch it) on a bad bracket. The
        # worker must map that to None rather than let it escape.
        import ecmwf_charts._heatx_worker as w

        def boom(tdb, rh, round_output=True):
            raise SystemExit("bad bracket")

        monkeypatch.setattr(w, "heat_index_lu", boom)
        assert w.heat_index_lu_one(30.0, 50.0) is None

    @pytest.mark.asyncio
    async def test_async_compute_masks_none_and_preserves_order(self, monkeypatch):
        # The recipe's compute fans members across the pool and reassembles in
        # order; None members pass through as None. An inline executor stands
        # in for the pool so no worker processes fork.
        import ecmwf_charts.derivation as d
        from ecmwf_charts._heatx_worker import heat_index_lu_one
        monkeypatch.setattr(d, "_HEATX_POOL", _InlineExecutor())
        ts = [35.0, None, 10.0, 30.0]
        rhs = [80.0, 80.0, 50.0, 70.0]
        got = await d._heat_index_lu({"2t": ts, "2r": rhs})
        assert got == [heat_index_lu_one(t, rh) for t, rh in zip(ts, rhs)]
        assert got[1] is None
        assert got[0] > 35.0

    @pytest.mark.asyncio
    async def test_real_pool_matches_serial_worker(self):
        """Integration: exercise the ACTUAL process pool (no inline shim), so
        picklability of the worker, its import under spawn, and the
        cross-process round-trip are covered — the paths the inline executor
        can't reach. Values must match the in-process serial worker exactly."""
        from ecmwf_charts._heatx_worker import heat_index_lu_one
        ts = [35.0, None, 10.0, 30.0, 25.0, 40.0]
        rhs = [80.0, 80.0, 50.0, 70.0, 40.0, 90.0]
        got = await _heat_index_lu({"2t": ts, "2r": rhs})
        assert got == [heat_index_lu_one(t, rh) for t, rh in zip(ts, rhs)]


# -- servable_params helper --

class TestServableParams:
    """servable_params(model, mt) = stored_params(model, mt) ∪ {derivable
    via RECIPES}. The reader uses this to decide which (run, param) pairs
    the stream will emit per bucket, including via derivation."""

    def test_gem_pf_serves_derived_2d(self):
        """GEPS (pf) publishes 2r but not native 2d, so 2d is servable via
        the bolton recipe on top of its natives. The 850-hPa set is now
        just native t@850hPa — no PL humidity, so no dpt@850hPa recipe."""
        ps = servable_params("gem", "pf")
        assert "2d" in ps            # derived from native 2t + 2r
        assert "2r" in ps            # native dep
        assert "t@850hPa" in ps      # native
        assert "dpt@850hPa" not in ps  # PL humidity dropped

    def test_aifs_serves_heat_index_via_rh_chain(self):
        # AIFS publishes 2t + 2d but not 2r; heatx needs 2t + 2r, and 2r
        # derives from 2t + 2d — so heatx is servable via a two-step chain.
        ps = servable_params("aifs", "fc")
        assert "2r" in ps
        assert "heatx" in ps

    def test_raises_for_unknown_model(self):
        with pytest.raises(ValueError):
            servable_params("nonexistent-model", "fc")

    def test_mogreps_ensemble_serves_full_utci_chain(self):
        # MOGREPS-G (pf) publishes the radiation + skin natives, so the whole
        # chain -- cossza, mrt, and full utci -- becomes servable.
        ps = servable_params("ukmo-global", "pf")
        assert {"ssrd", "fdir", "ssr", "strd", "skt"}.issubset(ps)  # natives
        assert {"cossza", "mrt", "utci"}.issubset(ps)               # derived

    def test_deterministic_lacks_net_shortwave_so_no_full_utci(self):
        # UM-det (fc) omits net shortwave (ssr), so mrt -- and thus full utci --
        # is NOT servable, even though the other radiation fields are present.
        # cossza still is: it depends on no forecast data.
        ps = servable_params("ukmo-global", "fc")
        assert "ssr" not in ps
        assert "mrt" not in ps
        assert "utci" not in ps
        assert "cossza" in ps            # deps=[] -> servable everywhere
        assert "utci_shade" in ps        # shaded index needs no radiation

    def test_ifs_ensemble_serves_full_utci_via_deaccumulation_and_erbs(self):
        # IFS ENS (stored mt pf) publishes accumulated radiation (ssrd_acc etc.)
        # + 2t/2d/10u/10v. The chain deaccumulates each to flux, reconstructs
        # cossza, Erbs-decomposes fdir, and reaches mrt + full utci -- every
        # radiation node here is derived, none native (unlike MOGREPS).
        ps = servable_params("ifs", "pf")
        assert {"ssrd_acc", "ssr_acc", "strd_acc", "str_acc"}.issubset(ps)   # natives
        assert {"ssrd", "ssr", "strd", "str", "fdir"}.issubset(ps)           # deaccum/decomp
        assert {"cossza", "mrt", "utci"}.issubset(ps)                        # chain

    def test_ifs_single_serves_full_utci_like_the_ensemble(self):
        # HRES/single (fc) carries the same accumulated radiation as the
        # ensemble, so it serves the whole chain too -- deterministic full UTCI.
        ps = servable_params("ifs", "fc")
        assert {"ssrd_acc", "ssr_acc", "strd_acc", "str_acc"}.issubset(ps)
        assert {"cossza", "mrt", "utci"}.issubset(ps)

    def test_aifs_serves_full_utci_via_albedo_and_skin_reconstruction(self):
        # AIFS publishes accumulated ssrd/strd + skin temp, but no net shortwave,
        # no net longwave, no direct beam. The chain fills every gap: deaccumulate
        # ssrd/strd, reconstruct net LW (str) from the skin, decompose fdir (Erbs),
        # and get net SW from the albedo climatology (ssr) -> mrt -> full utci.
        ps = servable_params("aifs", "cf")
        assert {"ssrd_acc", "strd_acc", "skt"}.issubset(ps)             # natives
        assert {"ssrd", "strd", "str", "fdir", "albedo", "ssr"}.issubset(ps)
        assert {"cossza", "mrt", "utci"}.issubset(ps)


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
        """Client wants 10si for aifs; it has no native 10si but has
        10u+10v. The wrapper must ask the inner reader for [10u, 10v]."""
        run = _aifs_run()
        inner = _fake_inner(
            inner_points=[],
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[], member_types=["fc"], params=["10u", "10v"],
            )},
        )
        await derived_stream(inner, ["10si"], 48.86, 2.35, [run])
        assert set(inner.captured["params"]) == {"10u", "10v"}

    @pytest.mark.asyncio
    async def test_passes_through_stored_params_unchanged(self):
        """Client wants 2t for aifs; it has it natively. Inner gets
        [2t] verbatim and the StepResult passes through as-is."""
        run = _aifs_run()
        sr = StepResult(
            run_id=run.id, model="aifs",
            valid_time="2026-05-01T00:00:00", member_type="fc",
            param="2t", values=[15.0],
        )
        inner = _fake_inner(
            inner_points=[sr],
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=["2026-05-01T00:00:00"], member_types=["fc"],
                params=["2t"],
            )},
        )
        result = await derived_stream(inner, ["2t"], 48.86, 2.35, [run])
        points = await _collect(result.points)
        assert inner.captured["params"] == ["2t"]
        assert len(points) == 1
        assert points[0].param == "2t"
        assert points[0].values == [15.0]

    @pytest.mark.asyncio
    async def test_mixed_request_inner_fetches_union(self):
        """Client wants [10u, 10si] for aifs; 10u is native (direct)
        and 10si is derived from 10u+10v. Inner fetch is the union
        {10u, 10v}; 10u is used both directly AND as a dep."""
        run = _aifs_run()
        inner = _fake_inner(
            inner_points=[],
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[], member_types=["fc"], params=["10u", "10v"],
            )},
        )
        await derived_stream(inner, ["10u", "10si"], 48.86, 2.35, [run])
        assert set(inner.captured["params"]) == {"10u", "10v"}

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
    async def test_emits_10si_after_both_deps_arrive(self):
        run = _aifs_run()
        vt = "2026-05-01T00:00:00"
        sr_u = StepResult(run_id=run.id, model="aifs",
                          valid_time=vt, member_type="fc",
                          param="10u", values=[3.0])
        sr_v = StepResult(run_id=run.id, model="aifs",
                          valid_time=vt, member_type="fc",
                          param="10v", values=[4.0])
        inner = _fake_inner(
            inner_points=[sr_u, sr_v],
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[vt], member_types=["fc"], params=["10u", "10v"],
            )},
        )
        result = await derived_stream(inner, ["10si"], 48.86, 2.35, [run])
        points = await _collect(result.points)
        # Only 10si was requested -- 10u / 10v are deps, not passed through
        params = [p.param for p in points]
        assert params == ["10si"]
        # sqrt(3² + 4²) = 5
        assert abs(points[0].values[0] - 5.0) < 1e-6

    @pytest.mark.asyncio
    async def test_no_emit_when_a_dep_never_arrives(self):
        """Only 10u arrives -- 10v never does. No derived 10si emitted."""
        run = _aifs_run()
        vt = "2026-05-01T00:00:00"
        sr_u = StepResult(run_id=run.id, model="aifs",
                          valid_time=vt, member_type="fc",
                          param="10u", values=[3.0])
        inner = _fake_inner(
            inner_points=[sr_u],
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[vt], member_types=["fc"], params=["10u", "10v"],
            )},
        )
        result = await derived_stream(inner, ["10si"], 48.86, 2.35, [run])
        points = await _collect(result.points)
        assert points == []

    @pytest.mark.asyncio
    async def test_direct_and_derived_emitted_when_both_requested(self):
        run = _aifs_run()
        vt = "2026-05-01T00:00:00"
        sr_u = StepResult(run_id=run.id, model="aifs",
                          valid_time=vt, member_type="fc",
                          param="10u", values=[3.0])
        sr_v = StepResult(run_id=run.id, model="aifs",
                          valid_time=vt, member_type="fc",
                          param="10v", values=[4.0])
        inner = _fake_inner(
            inner_points=[sr_u, sr_v],
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[vt], member_types=["fc"], params=["10u", "10v"],
            )},
        )
        result = await derived_stream(inner, ["10u", "10si"], 48.86, 2.35, [run])
        points = await _collect(result.points)
        params = [p.param for p in points]
        assert "10u" in params and "10si" in params
        si = next(p for p in points if p.param == "10si")
        assert abs(si.values[0] - 5.0) < 1e-6

    @pytest.mark.asyncio
    async def test_expected_run_params_reflects_servable_not_inner(self):
        """The wrapper rewrites expected[run].params from the inner's
        deps-list back to the client's original requested params, filtered
        to those the run can actually serve (directly or via derivation)."""
        run = _aifs_run()
        inner = _fake_inner(
            inner_points=[],
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[], member_types=["fc"], params=["10u", "10v"],
            )},
        )
        result = await derived_stream(inner, ["10u", "10si"], 48.86, 2.35, [run])
        # aifs serves both 10u (native) and 10si (derived)
        assert set(result.expected[run.id].params) == {"10u", "10si"}

    @pytest.mark.asyncio
    async def test_emits_heatx_via_rh_chain(self, monkeypatch):
        """heatx chains two recipes: 2r from native 2t+2d, then heatx from
        2t+2r. The inner stream is asked only for the natives (2t, 2d); the
        intermediate 2r materialises in the buffer but isn't emitted (the
        client asked for heatx, not 2r); only heatx crosses the boundary."""
        import ecmwf_charts.derivation as d
        monkeypatch.setattr(d, "_HEATX_POOL", _InlineExecutor())
        run = _aifs_run()
        vt = "2026-05-01T00:00:00"
        sr_t = StepResult(run_id=run.id, model="aifs", valid_time=vt,
                          member_type="fc", param="2t", values=[35.0])
        sr_td = StepResult(run_id=run.id, model="aifs", valid_time=vt,
                           member_type="fc", param="2d", values=[30.0])
        inner = _fake_inner(
            inner_points=[sr_t, sr_td],
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time="2026-05-01T00:00:00",
                valid_times=[vt], member_types=["fc"], params=["2t", "2d"],
            )},
        )
        result = await derived_stream(inner, ["heatx"], 48.86, 2.35, [run])
        points = await _collect(result.points)
        # inner is asked for the natives feeding the chain, not the chain output
        assert set(inner.captured["params"]) == {"2t", "2d"}
        # 2r is a chained intermediate, never surfaced; only heatx is emitted
        assert [p.param for p in points] == ["heatx"]
        assert points[0].values[0] > 35.0

    @pytest.mark.asyncio
    async def test_emits_full_utci_through_solar_chain(self):
        """End-to-end for the deepest chain and the only ctx-consuming recipe:
        MOGREPS-G radiation + temps arrive, cossza is placed from the request
        point handed to the compute (derived_stream builds PointContext from
        lat/lon), mrt reconstructs off the skin, and full utci emits. cossza,
        mrt and 2r are chained intermediates; only utci crosses the boundary.
        A hot, sunny midday point => the solar load lifts utci above the air,
        which can only happen if the ctx reached cossza."""
        run = Run(model="ukmo-global", init_time=datetime(2026, 6, 21, 0))
        vt = "2026-06-21T12:00:00"    # midday: sun well up over the lat/lon below
        natives = {
            "2t": 28.0, "2d": 16.0, "10si": 2.0,          # -> 2r, wind
            "ssrd": 850.0, "fdir": 650.0, "ssr": 750.0,   # shortwave
            "strd": 380.0, "skt": 40.0,                   # longwave-down + hot skin
        }
        arrivals = [
            StepResult(run_id=run.id, model="ukmo-global", valid_time=vt,
                       member_type="pf", param=p, values=[v])
            for p, v in natives.items()
        ]
        inner = _fake_inner(
            inner_points=arrivals,
            expected_per_run={run.id: RunExpected(
                model="ukmo-global", init_time="2026-06-21T00:00:00",
                valid_times=[vt], member_types=["pf"], params=list(natives),
            )},
        )
        result = await derived_stream(inner, ["utci"], 51.5, -0.1, [run])
        points = await _collect(result.points)
        # inner fetches only the natives; cossza/mrt/2r never cross the boundary
        assert set(inner.captured["params"]) == set(natives)
        assert [p.param for p in points] == ["utci"]
        assert points[0].values[0] is not None
        assert points[0].values[0] > 28.0   # solar load lifts it above the air temp

    @pytest.mark.asyncio
    async def test_emits_full_utci_for_ifs_via_deaccumulation_and_erbs(self):
        """End-to-end for the ECMWF path: IFS accumulated radiation (J/m²) at two
        steps plus temps/winds arrive; the wrapper deaccumulates each to a flux,
        Erbs-decomposes fdir, places cossza, and emits full utci -- only at the
        second step, since the first has no predecessor to deaccumulate against.
        A hot, sunny afternoon point => the solar load lifts utci above the air."""
        run = Run(model="ifs", init_time=datetime(2026, 6, 21, 0))
        v0, v1 = "2026-06-21T11:00:00", "2026-06-21T14:00:00"     # 3 h apart, daytime
        # accumulated-since-init energy (J/m²) at the two steps; the [v0,v1]
        # difference over 3 h gives ~midday fluxes (W/m² in parens).
        acc = {
            "ssrd_acc": (5_000_000.0, 5_000_000.0 + 600 * 10800),   # ssrd ~600
            "ssr_acc":  (4_000_000.0, 4_000_000.0 + 500 * 10800),   # ssr  ~500
            "strd_acc": (16_000_000.0, 16_000_000.0 + 380 * 10800), # strd ~380
            "str_acc":  (-7_000_000.0, -7_000_000.0 - 80 * 10800),  # str  ~-80
        }
        inst = {"2t": 28.0, "2d": 16.0, "10u": 1.4, "10v": 1.4}     # -> 2r, wind ~2
        arrivals = []
        for vt, idx in ((v0, 0), (v1, 1)):
            for p, pair in acc.items():
                arrivals.append(StepResult(run_id=run.id, model="ifs", valid_time=vt,
                                           member_type="pf", param=p, values=[pair[idx]]))
            for p, val in inst.items():
                arrivals.append(StepResult(run_id=run.id, model="ifs", valid_time=vt,
                                           member_type="pf", param=p, values=[val]))
        inner = _fake_inner(
            inner_points=arrivals,
            expected_per_run={run.id: RunExpected(
                model="ifs", init_time="2026-06-21T00:00:00",
                valid_times=[v0, v1], member_types=["pf"],
                params=list(acc) + list(inst),
            )},
        )
        result = await derived_stream(inner, ["utci"], 51.5, -0.1, [run])
        points = await _collect(result.points)
        # only the accumulated + temp/wind natives are fetched; every radiation
        # node (flux, str, fdir, cossza, mrt) is derived and stays internal.
        assert set(inner.captured["params"]) == set(acc) | set(inst)
        # utci emits once -- at the second step; the first has no predecessor.
        assert [(p.param, p.valid_time) for p in points] == [("utci", v1)]
        assert points[0].values[0] is not None
        assert points[0].values[0] > 28.0   # solar load lifts it above the air temp

    @pytest.mark.asyncio
    async def test_emits_full_utci_for_aifs_via_albedo_and_skin(self):
        """End-to-end for AIFS, the hardest path: it publishes accumulated
        ssrd/strd + skin temp but NO net shortwave, net longwave, or direct beam.
        The wrapper deaccumulates the fluxes, reconstructs net LW (str) from the
        skin, decomposes fdir (Erbs), and gets net SW from the albedo climatology
        (ssr = ssrd*(1-albedo)) -- then mrt and full utci. Sunny point => above
        air temp. Only the accumulated + skin + temp/wind natives are fetched."""
        run = Run(model="aifs", init_time=datetime(2026, 7, 8, 6))
        v0, v1 = "2026-07-08T09:00:00", "2026-07-08T12:00:00"     # 3 h, high sun at 30E
        acc = {
            "ssrd_acc": (4_000_000.0, 4_000_000.0 + 650 * 10800),   # ssrd ~650
            "strd_acc": (12_000_000.0, 12_000_000.0 + 400 * 10800),  # strd ~400
        }
        inst = {"skt": 35.0, "2t": 30.0, "2d": 15.0, "10u": 1.4, "10v": 1.4}
        arrivals = []
        for vt, idx in ((v0, 0), (v1, 1)):
            for p, pair in acc.items():
                arrivals.append(StepResult(run_id=run.id, model="aifs", valid_time=vt,
                                           member_type="cf", param=p, values=[pair[idx]]))
            for p, val in inst.items():
                arrivals.append(StepResult(run_id=run.id, model="aifs", valid_time=vt,
                                           member_type="cf", param=p, values=[val]))
        inner = _fake_inner(
            inner_points=arrivals,
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time="2026-07-08T06:00:00",
                valid_times=[v0, v1], member_types=["cf"],
                params=list(acc) + list(inst),
            )},
        )
        result = await derived_stream(inner, ["utci"], 30.0, 30.0, [run])
        points = await _collect(result.points)
        # ssr/str/fdir/albedo/cossza/mrt are all derived and never fetched.
        assert set(inner.captured["params"]) == set(acc) | set(inst)
        assert [(p.param, p.valid_time) for p in points] == [("utci", v1)]
        assert points[0].values[0] is not None
        assert points[0].values[0] > 30.0   # solar load lifts it above the air temp


def _gem_run():
    return Run(model="gem", init_time=datetime(2026, 5, 1, 0))


class TestPerMemberTypeRouting:
    """gem has two products with disjoint extras per bucket: GDPS (fc)
    publishes native 2d, GEPS (pf) publishes 2r instead. The wrapper must
    route per (run, mt) so a request for 2d on gem serves fc directly and
    pf via the bolton recipe -- the same model, the same output param,
    different resolution per bucket."""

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


class TestResolve:
    """``resolve(requested, natives, servable)`` returns ``(fetch, usable)``
    for one bucket: ``fetch`` = native leaves the inner stream must deliver,
    ``usable`` = ``{derived output: [variants whose deps are servable]}`` the
    engine will run. Fixpoint over the requested subgraph -- no depth-first
    ordering and no cycle guard (data-driven firing picks the variant per vt;
    an unbreakable cycle simply never fires)."""

    def test_derived_request_returns_variant_and_native_leaves(self):
        from ecmwf_charts.derivation import resolve
        fetch, usable = resolve(["10si"], {"10u", "10v"}, {"10u", "10v", "10si"})
        assert fetch == {"10u", "10v"}
        assert set(usable) == {"10si"}
        assert usable["10si"][0].deps == ["10u", "10v"]

    def test_native_request_yields_no_recipe(self):
        from ecmwf_charts.derivation import resolve
        fetch, usable = resolve(["10si"], {"10si"}, {"10si"})
        assert fetch == {"10si"}
        assert usable == {}

    def test_chain_returns_intermediate_and_leaves(self):
        # heatx <- 2r <- (2t, 2d): the intermediate 2r and the leaves 2t/2d
        # both surface, so the engine runs 2r then heatx and fetches 2t/2d.
        from ecmwf_charts.derivation import resolve
        fetch, usable = resolve(
            ["heatx"], {"2t", "2d"}, {"2t", "2d", "2r", "heatx"},
        )
        assert fetch == {"2t", "2d"}
        assert set(usable) == {"2r", "heatx"}
        assert usable["2r"][0].deps == ["2t", "2d"]
        assert usable["heatx"][0].deps == ["2t", "2r"]

    def test_real_cycle_2d_2r_terminates_both_directions(self):
        # 2d<->2r is a real cycle. resolve must terminate and land on the
        # native breaker whichever side is native.
        from ecmwf_charts.derivation import resolve
        fetch_r, usable_r = resolve(["2r"], {"2t", "2d"}, {"2t", "2d", "2r"})
        assert fetch_r == {"2t", "2d"} and set(usable_r) == {"2r"}
        fetch_d, usable_d = resolve(["2d"], {"2t", "2r"}, {"2t", "2r", "2d"})
        assert fetch_d == {"2t", "2r"} and set(usable_d) == {"2d"}

    def test_synthetic_cycle_terminates_and_keeps_native_breaker(self, monkeypatch):
        # X has a cyclic variant (X<-Y) and a bootstrap (X<-N); Y<-X closes the
        # loop. The fixpoint must terminate (no recursion to overflow) and keep
        # the N-fed variant so X is reachable from the native breaker.
        import ecmwf_charts.derivation as d
        from ecmwf_charts.derivation import Recipe, resolve
        dummy = lambda v: []
        monkeypatch.setattr(d, "RECIPES", {
            "X": [Recipe(deps=["Y"], compute=dummy), Recipe(deps=["N"], compute=dummy)],
            "Y": [Recipe(deps=["X"], compute=dummy)],
        })
        fetch, usable = resolve(["X"], {"N"}, {"N", "X", "Y"})
        assert fetch == {"N"}
        assert "X" in usable
        assert any(v.deps == ["N"] for v in usable["X"])  # breaker retained

    def test_full_utci_chain_pulls_in_cossza_str_mrt_and_leaves(self):
        # utci <- (2t, 2r, 10si, mrt); mrt <- (ssrd, ssr, strd, fdir, str,
        # cossza); str <- (strd, skt) reconstructed; cossza <- (); 2r <- (2t,
        # 2d); 10si <- (10u, 10v). From a MOGREPS radiation+humidity+wind
        # bucket, resolve must reach every intermediate (incl. deps-free cossza
        # and the reconstructed net-LW str) and fetch only the natives.
        from ecmwf_charts.derivation import resolve
        natives = {"ssrd", "fdir", "ssr", "strd", "skt", "2t", "2d", "10u", "10v"}
        servable = natives | {"2r", "10si", "cossza", "str", "mrt", "utci"}
        fetch, usable = resolve(["utci"], natives, servable)
        assert {"cossza", "str", "mrt", "utci", "2r", "10si"}.issubset(usable)
        assert usable["cossza"][0].deps == []            # deps-free geometry
        assert fetch == {"ssrd", "fdir", "ssr", "strd", "skt", "2t", "2d", "10u", "10v"}


class TestUtciShade:
    """Shaded UTCI (tr = air temperature), °C, from 2t + 2r + 10si via
    thermofeel's Bröde 2012 polynomial. Wind is clamped to the polynomial's
    [0.5, 17] m/s range (calm and strong wind are legitimate regimes with an
    accepted UTCI convention); air temperature and vapour pressure beyond the
    fit range plus a small smooth-overshoot margin are refused (-> None)
    rather than returning an extrapolation the polynomial can't be trusted for.
    These tests pin the recipe's contract -- faithful delegation, clamp,
    refusal, None handling -- not the library physics, which it owns upstream."""

    def _compute(self, t, rh, wind):
        return _utci("2t")(
            {"2t": [t], "2r": [rh], "10si": [wind]}
        )[0]

    def test_delegates_faithfully_to_thermofeel(self):
        # Match thermofeel exactly (tr = tdb, clamped wind) -- no hardcoded
        # constant that would rot across thermofeel versions.
        import numpy as np
        import thermofeel
        t, rh, wind = 30.0, 50.0, 2.0
        t2k = np.array([t + 273.15])
        ehpa = thermofeel.calculate_saturation_vapour_pressure(t2k) * rh / 100.0
        expected = float(
            thermofeel.calculate_utci(t2_k=t2k, va=np.array([wind]), mrt=t2k, ehPa=ehpa)[0]
            - 273.15
        )
        assert self._compute(t, rh, wind) == pytest.approx(expected)

    def test_hot_humid_feels_hotter_than_air(self):
        assert self._compute(35.0, 80.0, 1.0) > 35.0

    def test_cool_is_close_to_air_temperature(self):
        # Humidity has little leverage when cool; shaded UTCI ≈ air temp
        # (a light wind pulls it down a touch).
        assert self._compute(10.0, 50.0, 2.0) == pytest.approx(10.0, abs=5.0)

    def test_calm_wind_clamped_to_floor_not_refused(self):
        # v below 0.5 clamps to 0.5 (a legit regime), not None.
        below = self._compute(30.0, 50.0, 0.2)
        floor = self._compute(30.0, 50.0, 0.5)
        assert below is not None
        assert below == pytest.approx(floor)

    def test_strong_wind_clamped_to_ceiling(self):
        assert self._compute(30.0, 50.0, 25.0) == pytest.approx(
            self._compute(30.0, 50.0, 17.0)
        )

    def test_temperature_within_smooth_margin_accepted(self):
        # +5°C past the 50°C fit bound is still smooth -> a value, not None.
        assert self._compute(55.0, 30.0, 2.0) is not None

    def test_temperature_beyond_margin_refused(self):
        # Past the smooth margin the polynomial rolls over; refuse rather
        # than return a significantly-false extrapolation.
        assert self._compute(60.0, 30.0, 2.0) is None

    def test_high_vapour_pressure_refused(self):
        # 45°C/90% -> ~86 hPa, far beyond the 50(+5) hPa fit range.
        assert self._compute(45.0, 90.0, 2.0) is None

    def test_propagates_none_in_any_dep(self):
        assert self._compute(None, 50.0, 2.0) is None
        assert self._compute(30.0, None, 2.0) is None
        assert self._compute(30.0, 50.0, None) is None

    def test_per_member_array_handled(self):
        result = _utci("2t")({
            "2t":   [30.0, 35.0, None],
            "2r":   [50.0, 80.0, 50.0],
            "10si": [2.0, 1.0, 2.0],
        })
        assert len(result) == 3
        assert result[2] is None       # None dep propagates per-member
        assert result[1] > 35.0        # hot+humid feels hotter than air

    def test_servable_for_aifs_via_chains(self):
        # AIFS has 2t + 10u/10v + 2d natively; 2r derives from 2t+2d and
        # 10si from 10u/10v, so utci_shade is servable via two chains.
        assert "utci_shade" in servable_params("aifs", "fc")


class TestSliceEngine:
    """The engine buffers per (run, mt) across all vts and each recipe
    self-gates on its own output slots, so a derived param emits once per vt
    regardless of arrival order, and an output slot is computed exactly once
    no matter how many arrivals re-run the fixpoint."""

    def _uv(self, run, vt, u, v):
        return [
            StepResult(run_id=run.id, model="aifs", valid_time=vt,
                       member_type="fc", param="10u", values=[u]),
            StepResult(run_id=run.id, model="aifs", valid_time=vt,
                       member_type="fc", param="10v", values=[v]),
        ]

    def _inner(self, run, points, vts):
        return _fake_inner(
            inner_points=points,
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time=vts[0], valid_times=vts,
                member_types=["fc"], params=["10u", "10v"],
            )},
        )

    @pytest.mark.asyncio
    async def test_emits_derived_across_multiple_vts(self):
        run = _aifs_run()
        vt1, vt2 = "2026-05-01T00:00:00", "2026-05-01T06:00:00"
        points = self._uv(run, vt1, 3.0, 4.0) + self._uv(run, vt2, 6.0, 8.0)
        result = await derived_stream(self._inner(run, points, [vt1, vt2]),
                                      ["10si"], 48.86, 2.35, [run])
        got = await _collect(result.points)
        by_vt = {p.valid_time: p.values[0] for p in got if p.param == "10si"}
        assert by_vt[vt1] == pytest.approx(5.0)
        assert by_vt[vt2] == pytest.approx(10.0)

    @pytest.mark.asyncio
    async def test_derived_handles_out_of_order_arrival(self):
        # Deps arrive jumbled across vts; the slice self-gate still emits each
        # vt's derived once its own deps are complete.
        run = _aifs_run()
        vt1, vt2 = "2026-05-01T00:00:00", "2026-05-01T06:00:00"
        u1, v1 = self._uv(run, vt1, 3.0, 4.0)
        u2, v2 = self._uv(run, vt2, 6.0, 8.0)
        points = [v2, u1, v1, u2]  # out of order, interleaved across vts
        result = await derived_stream(self._inner(run, points, [vt1, vt2]),
                                      ["10si"], 48.86, 2.35, [run])
        got = await _collect(result.points)
        by_vt = {p.valid_time: p.values[0] for p in got if p.param == "10si"}
        assert by_vt[vt1] == pytest.approx(5.0)
        assert by_vt[vt2] == pytest.approx(10.0)

    @pytest.mark.asyncio
    async def test_output_slot_computed_once_per_vt(self, monkeypatch):
        # The fixpoint re-runs every recipe on every arrival, but a recipe
        # self-gates on its output slot, so the underlying compute fires once
        # per vt -- not once per arrival. A counting recipe over three vts
        # (plus a duplicate arrival) must tally exactly three computes.
        import ecmwf_charts.derivation as d
        from ecmwf_charts.derivation import pointwise
        calls: list[str] = []

        def counting(values):
            calls.append("x")
            return values["2t"]

        monkeypatch.setattr(d, "RECIPES", {"heatx": [pointwise("heatx", ["2t"], counting)]})
        run = _aifs_run()
        vts = ["2026-05-01T00:00:00", "2026-05-01T06:00:00", "2026-05-01T12:00:00"]
        arrivals = [
            StepResult(run_id=run.id, model="aifs", valid_time=vt,
                       member_type="fc", param="2t", values=[15.0])
            for vt in vts
        ] + [  # duplicate arrival for vt[0] -- must not recompute
            StepResult(run_id=run.id, model="aifs", valid_time=vts[0],
                       member_type="fc", param="2t", values=[15.0])
        ]
        inner = _fake_inner(
            inner_points=arrivals,
            expected_per_run={run.id: RunExpected(
                model="aifs", init_time=vts[0], valid_times=vts,
                member_types=["fc"], params=["2t"],
            )},
        )
        result = await derived_stream(inner, ["heatx"], 48.86, 2.35, [run])
        got = await _collect(result.points)
        assert len(calls) == 3  # once per vt, not once per arrival
        assert sorted(p.valid_time for p in got if p.param == "heatx") == vts


# -- avg_tprate: per-step mean precip rate (mm/h) --

class TestAvgTprateWindowed:
    """Met Office publishes fixed-window accumulations (tp~1h/3h/6h). The mean
    rate over a window is the accumulation divided by the window length -- a
    single-point op, so an ordinary pointwise recipe per window. Only one
    window exists at any step, so exactly one variant fires per vt."""

    def test_divide_by_converts_accumulation_to_rate(self):
        from ecmwf_charts.derivation import _divide_by
        # 6 mm over 3 h = 2 mm/h
        assert _divide_by(3)({"tp~3h": [6.0]}) == [pytest.approx(2.0)]
        assert _divide_by(1)({"tp~1h": [2.0]}) == [pytest.approx(2.0)]

    def test_divide_by_propagates_none_per_member(self):
        from ecmwf_charts.derivation import _divide_by
        assert _divide_by(6)({"tp~6h": [12.0, None]}) == [pytest.approx(2.0), None]


class TestPrecipSplits:
    """arain = tp minus sf, lsp = tp minus cp."""

    def test_subtract_from_subtracts_per_member(self):
        from ecmwf_charts.derivation import _subtract_from
        out = _subtract_from("tp", "sfwe")({"tp": [10.0, 2.0], "sfwe": [4.0, 2.0]})
        assert out == [pytest.approx(6.0), pytest.approx(0.0)]

    def test_subtract_from_propagates_none_per_member(self):
        from ecmwf_charts.derivation import _subtract_from
        out = _subtract_from("tp", "sfwe")({"tp": [10.0, None], "sfwe": [None, 2.0]})

    def test_splits_servable_where_both_deps_native(self):
        assert {"arain", "lsp"} <= servable_params("ifs", "fc")
        assert {"arain", "lsp"} <= servable_params("aifs", "pf")

    def test_splits_not_servable_without_both_deps(self):
        assert "arain" not in servable_params("ukmo-global", "fc")
        assert "lsp" not in servable_params("ukmo-global", "fc")

    def test_avg_rate_family_follows_its_accumulation(self):
        assert {"avg_tprate", "avg_sfwerate", "avg_lsprate", "avg_cprate", "avg_arainrate"} <= servable_params("ifs", "fc")
        assert "avg_hailwerate" not in servable_params("ifs", "fc")
        assert "avg_sfrate" in servable_params("ifs", "fc")


class TestPrecipFamilyDerivations:
    """New precip recipes through the real Recipe contract: every compute is
    called as the engine calls it, (slice, ctx), so a raw-fn Recipe that the
    wrapper should have built cannot pass."""

    def _slice(self, params):
        return {k: ({"v": None} if vals is None else {"v": list(vals)}) for k, vals in params.items()}

    def test_snow_depth_rate_uses_fresh_snow_density(self):
        from ecmwf_charts.derivation import RECIPES
        sl = self._slice({"avg_sfrate": None, "avg_sfwerate": [10.0, None, 10.0],
                          "2t": [0.0, 0.0, None]})
        out = RECIPES["avg_sfrate"][0].compute(sl, _CTX)
        assert out["v"][0] == pytest.approx(100.0 * 10.0 / (67.92 + 51.25))
        assert out["v"][1] is None
        assert out["v"][2] is None

    def test_snowfall_depth_accumulates_its_rate(self):
        from ecmwf_charts.derivation import _accumulate
        rate = {"2026-05-01T00:00:00": None,
                "2026-05-01T03:00:00": [2.0, None],
                "2026-05-01T06:00:00": [1.0, 3.0]}
        out = _accumulate("sf", "avg_sfrate")(
            {"sf": {vt: None for vt in rate}, "avg_sfrate": rate}, _CTX)
        assert out["2026-05-01T00:00:00"] == [0.0, 0.0]
        assert out["2026-05-01T03:00:00"] == [pytest.approx(6.0), None]
        # The poisoned member stays poisoned even when its rate returns.
        assert out["2026-05-01T06:00:00"] == [pytest.approx(9.0), None]

    def test_accumulate_stops_at_missing_rate(self):
        from ecmwf_charts.derivation import _accumulate
        vts = ["2026-05-01T00:00:00", "2026-05-01T03:00:00",
               "2026-05-01T06:00:00", "2026-05-01T09:00:00"]
        rate = {vts[0]: None, vts[1]: [2.0], vts[2]: None, vts[3]: [5.0]}
        out = _accumulate("sf", "avg_sfrate")(
            {"sf": {vt: None for vt in vts}, "avg_sfrate": rate}, _CTX)
        assert out[vts[1]] == [pytest.approx(6.0)]
        # The unknown interval leaves the total uncomputed from there on.
        assert vts[2] not in out
        assert vts[3] not in out

    def test_accumulate_skips_serviced_slots(self):
        from ecmwf_charts.derivation import _accumulate
        vts = ["2026-05-01T00:00:00", "2026-05-01T03:00:00", "2026-05-01T06:00:00"]
        rate = {vts[0]: None, vts[1]: [2.0], vts[2]: [1.0]}
        out = _accumulate("sf", "avg_sfrate")(
            {"sf": {vts[0]: None, vts[1]: [99.0], vts[2]: None},
             "avg_sfrate": rate}, _CTX)
        # The serviced vt keeps its own value and is not recomputed.
        assert out[vts[0]] == [0.0]
        assert vts[1] not in out
        # The grid still advances past it, so the next interval is full length.
        assert out[vts[2]] == [pytest.approx(3.0)]

    def test_accumulate_inverts_deaccumulate(self):
        from ecmwf_charts.derivation import _accumulate, _deaccumulate
        vts = ["2026-05-01T00:00:00", "2026-05-01T03:00:00", "2026-05-01T06:00:00"]
        x = {vts[0]: [0.0], vts[1]: [6.0], vts[2]: [9.0]}
        rate = _deaccumulate("r", "x", per_second=False)(
            {"r": {vt: None for vt in vts}, "x": x}, _CTX)
        back = _accumulate("x2", "r")(
            {"x2": {vt: None for vt in vts}, "r": rate}, _CTX)
        assert back[vts[0]] == [0.0]
        assert back[vts[1]] == [pytest.approx(6.0)]
        assert back[vts[2]] == [pytest.approx(9.0)]

    def test_snowfall_depth_uses_deposit_time_temperature(self):
        from ecmwf_charts.derivation import RECIPES, _accumulate, _deaccumulate
        # Two intervals with very different temperatures: each interval's new
        # snow converts at its own temperature and the depths add, so a warm
        # interval cannot retroactively shrink the depth already on the ground.
        vts = ["2026-05-01T00:00:00", "2026-05-01T03:00:00", "2026-05-01T06:00:00"]
        sfwe = {vts[0]: [0.0], vts[1]: [1.0], vts[2]: [2.0]}
        rate = _deaccumulate("avg_sfwerate", "sfwe", per_second=False)(
            {"avg_sfwerate": {vt: None for vt in vts}, "sfwe": sfwe}, _CTX)
        temps = {"2026-05-01T03:00:00": -5.0, "2026-05-01T06:00:00": 5.0}
        sfrate = {}
        for vt, row in rate.items():
            computed = RECIPES["avg_sfrate"][0].compute(
                {"avg_sfrate": {"v": None}, "avg_sfwerate": {"v": row},
                 "2t": {"v": [temps[vt]]}}, _CTX)
            sfrate[vt] = computed["v"]
        out = _accumulate("sf", "avg_sfrate")(
            {"sf": {vt: None for vt in vts}, "avg_sfrate": sfrate}, _CTX)
        rho_cold = 67.92 + 51.25 * math.exp(-5.0 / 2.59)
        rho_warm = 67.92 + 51.25 * math.exp(5.0 / 2.59)
        assert out[vts[1]] == [pytest.approx(100.0 / rho_cold)]
        assert out[vts[2]] == [pytest.approx(100.0 * (1.0 / rho_cold + 1.0 / rho_warm))]
        assert out[vts[2]][0] > out[vts[1]][0]

    def test_snowpack_depth_edges(self):
        from ecmwf_charts.derivation import RECIPES
        sl = self._slice({"sd": None, "sdwe": [10.0, 0.0, 10.0, 10.0],
                          "sden": [150.0, 0.0, None, -1.0]})
        out = RECIPES["sd"][0].compute(sl, _CTX)
        assert out["v"][0] == pytest.approx(100.0 * 10.0 / 150.0)
        # Zero water equivalent is zero depth whatever the density says.
        assert out["v"][1] == 0.0
        assert out["v"][2] is None
        assert out["v"][3] is None
    def test_margin_sums(self):
        from ecmwf_charts.derivation import RECIPES
        sfwe = RECIPES["sfwe"][0].compute(self._slice(
            {"sfwe": None, "lsfwe": [2.0, 3.0], "csfwe": [1.0, None]}), _CTX)
        assert sfwe["v"] == [pytest.approx(3.0), None]
        tp = RECIPES["tp"][0].compute(self._slice(
            {"tp": None, "arain": [5.0], "sfwe": [4.0], "gp": [1.0],
             "hailwe": [0.5]}), _CTX)
        assert tp["v"] == [pytest.approx(10.5)]
        gem_tp = RECIPES["tp"][2].compute(self._slice(
            {"tp": None, "arain": [3.0], "sfwe": [1.5], "fp": [0.5], "ip": [0.25]}), _CTX)
        assert gem_tp["v"] == [pytest.approx(5.25)]
        arain = RECIPES["arain"][2].compute(self._slice(
            {"arain": None, "tp": [10.0], "sfwe": [4.0]}), _CTX)
        assert arain["v"] == [pytest.approx(6.0)]

    def test_fallback_stays_silent_while_finer_key_exists(self):
        from ecmwf_charts.derivation import RECIPES
        gated = self._slice({"sfwe": None, "lsfwe": [2.0], "csfwe": [None]})
        assert RECIPES["sfwe"][1].compute(gated, _CTX) == {}
        open_ = self._slice({"sfwe": None, "lsfwe": [2.0]})
        assert RECIPES["sfwe"][1].compute(open_, _CTX)["v"] == [pytest.approx(2.0)]
        gated_tp = self._slice({"tp": None, "arain": [2.0], "sfwe": [1.0], "fp": [0.5]})
        assert RECIPES["tp"][3].compute(gated_tp, _CTX) == {}
        open_tp = self._slice({"tp": None, "arain": [2.0], "sfwe": [1.0]})
        assert RECIPES["tp"][3].compute(open_tp, _CTX)["v"] == [pytest.approx(3.0)]
    def test_ptype_tree(self):
        from ecmwf_charts.derivation import RECIPES

        def tree(t, tot, rain, gp=0.0, hail=0.0):
            sl = self._slice({
                "ptype": None, "2t": [t], "avg_tprate": [tot],
                "avg_arainrate": [rain], "avg_gprate": [gp],
                "avg_hailwerate": [hail],
            })
            return RECIPES["ptype"][0].compute(sl, _CTX)["v"][0]

        assert tree(10, 2, 1.8) == 1
        assert tree(10, 2, 1.0) == 7
        assert tree(10, 2, 0.1) == 6
        assert tree(10, 2, 0.01) == 5
        assert tree(-5, 2, 0.5) == 5
        assert tree(-5, 2, 1.5) == 12
        assert tree(10, 2, 1.0, gp=1.2) == 9
        assert tree(10, 2, 0.2, hail=1.0) == 10
        assert tree(None, 0, 0) == 0
        assert tree(None, 2, 1.0) is None

    def test_dwd_family_servable_from_cells(self):
        d2 = servable_params("icon-d2", "fc")
        assert {"tp", "sfwe", "arain", "cp", "lsp", "gp", "ptype", "avg_tprate"} <= d2
        ruc = servable_params("icon-d2-ruc", "fc")
        assert {"tp", "sfwe", "arain", "hailwe", "ptype"} <= ruc
        assert "cr" not in ruc
        assert "cp" not in ruc

    def test_rates_clamp_to_the_accumulation_direction(self):
        from ecmwf_charts.derivation import _deaccumulate
        # Quantization step-downs of an increasing accumulation floor at zero.
        rate = _deaccumulate("avg_tprate", "tp", per_second=False)
        sl = {"avg_tprate": {"2026-05-01T03:00:00": None},
              "tp": {"2026-05-01T00:00:00": [6.1], "2026-05-01T03:00:00": [6.0]}}
        assert rate(sl, _CTX)["2026-05-01T03:00:00"] == [0.0]
        # A decreasing accumulation (net longwave) ceils at zero.
        dec = _deaccumulate("str", "str_acc", per_second=True, decreasing=True)
        sl2 = {"str": {"2026-05-01T03:00:00": None},
               "str_acc": {"2026-05-01T00:00:00": [-1000.0], "2026-05-01T03:00:00": [-900.0]}}
        assert dec(sl2, _CTX)["2026-05-01T03:00:00"] == [0.0]

    def test_snowpack_servable_where_the_pair_or_native_depth_exists(self):
        assert "sd" in servable_params("icon-d2", "fc")
        assert "sd" in servable_params("icon-d2-ruc", "fc")
        assert "sd" in servable_params("ifs", "fc")
        assert "sd" not in servable_params("aifs", "fc")


    def test_snowpack_trio_closes(self):
        from ecmwf_charts.derivation import RECIPES
        # Depth and density close to water, water and depth back to density.
        water = RECIPES["sdwe"][0].compute(self._slice(
            {"sdwe": None, "sd": [8.0, 0.0, 10.0, 10.0],
             "sden": [150.0, 250.0, 0.0, None]}), _CTX)
        assert water["v"][0] == pytest.approx(12.0)
        assert water["v"][1] == 0.0
        assert water["v"][2] is None
        assert water["v"][3] is None
        dens = RECIPES["sden"][0].compute(self._slice(
            {"sden": None, "sdwe": [12.0, 12.0, 0.0], "sd": [8.0, 0.0, 5.0]}), _CTX)
        assert dens["v"][0] == pytest.approx(150.0)
        assert dens["v"][1] is None
        assert dens["v"][2] == 0.0

    def test_gem_family_servable_per_bucket(self):
        fc = servable_params("gem", "fc")
        assert {"tp", "cp", "arain", "lsp", "sfwe", "fp", "ip", "ptype",
                "sd", "sdwe", "sden", "avg_fprate", "avg_iprate"} <= fc
        pf = servable_params("gem", "pf")
        assert {"tp", "arain", "sfwe", "fp", "ip", "sd", "sdwe", "sden",
                "ptype", "avg_fprate", "avg_iprate"} <= pf
        # GEPS has no convective split; lsp there would include convection.
        assert "cp" not in pf
        assert "lsp" not in pf

class TestAvgTprateCumulative:
    """Cumulative-since-init models (IFS/AIFS/GEM native tp) give the rate by
    deaccumulating adjacent steps: (tp(n) - tp(n-1)) / Δt, placed at vt n. A
    single bespoke recipe reading the previous vt off the slice -- self-gates
    on its own output, so out-of-order arrival and gaps fall out."""

    def _slice(self, tp_by_vt):
        vts = list(tp_by_vt)
        return {
            "avg_tprate": {vt: None for vt in vts},
            "tp": dict(tp_by_vt),
        }

    def test_deaccumulates_adjacent_cumulative_tp(self):
        sl = self._slice({
            "2026-05-01T00:00:00": [0.0],
            "2026-05-01T03:00:00": [6.0],
        })
        out = _avg_tprate(sl, _CTX)
        # rate over [00, 03] = (6-0)/3 = 2 mm/h, placed at 03
        assert out == {"2026-05-01T03:00:00": [pytest.approx(2.0)]}
        # first vt has no predecessor -> no bar
        assert "2026-05-01T00:00:00" not in out

    def test_variable_interval(self):
        sl = self._slice({
            "2026-05-01T00:00:00": [0.0],
            "2026-05-01T03:00:00": [6.0],   # 3 h gap -> (6-0)/3 = 2
            "2026-05-01T09:00:00": [18.0],  # 6 h gap -> (18-6)/6 = 2
        })
        out = _avg_tprate(sl, _CTX)
        assert out["2026-05-01T03:00:00"] == [pytest.approx(2.0)]
        assert out["2026-05-01T09:00:00"] == [pytest.approx(2.0)]

    def test_none_endpoint_yields_none(self):
        sl = self._slice({
            "2026-05-01T00:00:00": [0.0, 0.0],
            "2026-05-01T03:00:00": [6.0, None],
        })
        out = _avg_tprate(sl, _CTX)
        assert out["2026-05-01T03:00:00"] == [pytest.approx(2.0), None]

    def test_missing_predecessor_leaves_gap(self):
        # tp for the middle step never arrived (still None): the pairs that
        # straddle it can't compute, but the surrounding pair still does.
        sl = self._slice({
            "2026-05-01T00:00:00": [0.0],
            "2026-05-01T03:00:00": None,     # not arrived
            "2026-05-01T06:00:00": [12.0],
        })
        out = _avg_tprate(sl, _CTX)
        assert "2026-05-01T03:00:00" not in out   # predecessor 00 present but cur None
        assert "2026-05-01T06:00:00" not in out   # predecessor 03 is None
        assert out == {}

    def test_self_gates_on_filled_output(self):
        # A slot already computed is not recomputed (returns only new vts).
        sl = self._slice({
            "2026-05-01T00:00:00": [0.0],
            "2026-05-01T03:00:00": [6.0],
        })
        sl["avg_tprate"]["2026-05-01T03:00:00"] = [99.0]  # pretend already done
        assert _avg_tprate(sl, _CTX) == {}


class TestDeaccumulateFlux:
    """The per_second deaccumulation: accumulated-since-init energy (J/m²) to
    mean flux (W/m²) over each step, (src(vt)-src(prev))/Δt_seconds. Same series
    machinery as the tp->mm/h path above, so this pins only the seconds divisor,
    the J/m² -> W/m² conversion, and the step-0/no-predecessor edge; ordering,
    gaps and self-gating are shared and covered by TestAvgTprateCumulative."""

    def _slice(self, out_key, src_key, acc_by_vt):
        return {out_key: {vt: None for vt in acc_by_vt}, src_key: dict(acc_by_vt)}

    def test_energy_to_flux_over_step(self):
        # step 0 = 0; +3h = 3.24 MJ/m² -> (3.24e6-0)/(3·3600) = 300 W/m². Step 0
        # itself has no predecessor -> no flux.
        rate = _deaccumulate("ssrd", "ssrd_acc", per_second=True)
        sl = self._slice("ssrd", "ssrd_acc", {
            "2026-07-08T00:00:00": [0.0],
            "2026-07-08T03:00:00": [3_240_000.0],
        })
        out = rate(sl, _CTX)
        assert out["2026-07-08T03:00:00"][0] == pytest.approx(300.0)
        assert "2026-07-08T00:00:00" not in out

    def test_uses_actual_dt_across_3h_then_6h(self):
        # Δt read from the timestamps, so the 3h->6h cadence change is handled:
        # both windows accumulate at 300 W/m².
        rate = _deaccumulate("ssrd", "ssrd_acc", per_second=True)
        sl = self._slice("ssrd", "ssrd_acc", {
            "2026-07-08T00:00:00": [0.0],
            "2026-07-08T03:00:00": [3_240_000.0],                  # /10800 = 300
            "2026-07-08T09:00:00": [3_240_000.0 + 6_480_000.0],    # /21600 = 300
        })
        out = rate(sl, _CTX)
        assert out["2026-07-08T03:00:00"][0] == pytest.approx(300.0)
        assert out["2026-07-08T09:00:00"][0] == pytest.approx(300.0)

    def test_decreasing_accumulation_gives_negative_flux(self):
        # str_acc grows more negative (net LW loss) -> negative flux, the strr
        # mrt expects. −1.08 MJ/m² over 3h -> −100 W/m².
        rate = _deaccumulate("str", "str_acc", per_second=True, decreasing=True)
        sl = self._slice("str", "str_acc", {
            "2026-07-08T00:00:00": [0.0],
            "2026-07-08T03:00:00": [-1_080_000.0],
        })
        assert rate(sl, _CTX)["2026-07-08T03:00:00"][0] == pytest.approx(-100.0)


class TestAvgTprateServable:
    def test_servable_for_ukmo_via_windows(self):
        # ukmo-global publishes tp~1h/3h/6h natively -> avg_tprate via ÷N.
        assert "avg_tprate" in servable_params("ukmo-global", "fc")

    def test_servable_for_ifs_via_cumulative_tp(self):
        # IFS publishes cumulative tp natively -> avg_tprate via deaccumulate.
        assert "avg_tprate" in servable_params("ifs", "fc")


class TestAvgTprateEmission:
    """avg_tprate through the engine: the cumulative recipe deaccumulates
    adjacent tp across vts; the windowed recipes fire whichever ÷N variant's
    window is present at each step."""

    def _fc_inner(self, run, model, points, vts, params):
        return _fake_inner(
            inner_points=points,
            expected_per_run={run.id: RunExpected(
                model=model, init_time=vts[0], valid_times=vts,
                member_types=["fc"], params=params,
            )},
        )

    @pytest.mark.asyncio
    async def test_cumulative_emits_rate_across_vts(self):
        run = Run(model="ifs", init_time=datetime(2026, 5, 1, 0))
        vt0, vt3 = "2026-05-01T00:00:00", "2026-05-01T03:00:00"
        points = [
            StepResult(run_id=run.id, model="ifs", valid_time=vt0,
                       member_type="fc", param="tp", values=[0.0]),
            StepResult(run_id=run.id, model="ifs", valid_time=vt3,
                       member_type="fc", param="tp", values=[6.0]),
        ]
        inner = self._fc_inner(run, "ifs", points, [vt0, vt3], ["tp"])
        result = await derived_stream(inner, ["avg_tprate"], 52.5, 13.4, [run])
        got = await _collect(result.points)
        by_vt = {p.valid_time: p.values[0] for p in got if p.param == "avg_tprate"}
        assert by_vt[vt3] == pytest.approx(2.0)   # (6-0)/3
        assert vt0 not in by_vt                    # first step: no predecessor

    @pytest.mark.asyncio
    async def test_windowed_fires_matching_divisor_per_vt(self):
        # A 1h window at an hourly step and a 3h window at a 3-hourly step both
        # normalise to mm/h via the matching ÷N variant -- disjoint per vt.
        run = Run(model="ukmo-global", init_time=datetime(2026, 5, 1, 0))
        vt_1h, vt_3h = "2026-05-01T01:00:00", "2026-05-03T09:00:00"
        points = [
            StepResult(run_id=run.id, model="ukmo-global", valid_time=vt_1h,
                       member_type="fc", param="tp~1h", values=[2.0]),
            StepResult(run_id=run.id, model="ukmo-global", valid_time=vt_3h,
                       member_type="fc", param="tp~3h", values=[6.0]),
        ]
        inner = self._fc_inner(run, "ukmo-global", points, [vt_1h, vt_3h],
                               ["tp~1h", "tp~3h"])
        result = await derived_stream(inner, ["avg_tprate"], 51.5, -0.1, [run])
        got = await _collect(result.points)
        by_vt = {p.valid_time: p.values[0] for p in got if p.param == "avg_tprate"}
        assert by_vt[vt_1h] == pytest.approx(2.0)   # 2 mm / 1 h
        assert by_vt[vt_3h] == pytest.approx(2.0)   # 6 mm / 3 h

    @pytest.mark.asyncio
    async def test_cumulative_out_of_order_predecessor_arrives_late(self):
        # The successor's tp arrives before its predecessor's. The rate can't
        # compute until the predecessor lands; the arrival that completes the
        # pair (vt0) is what emits the rate at vt3.
        run = Run(model="ifs", init_time=datetime(2026, 5, 1, 0))
        vt0, vt3 = "2026-05-01T00:00:00", "2026-05-01T03:00:00"
        points = [
            StepResult(run_id=run.id, model="ifs", valid_time=vt3,
                       member_type="fc", param="tp", values=[6.0]),   # successor first
            StepResult(run_id=run.id, model="ifs", valid_time=vt0,
                       member_type="fc", param="tp", values=[0.0]),   # predecessor late
        ]
        inner = self._fc_inner(run, "ifs", points, [vt0, vt3], ["tp"])
        result = await derived_stream(inner, ["avg_tprate"], 52.5, 13.4, [run])
        got = await _collect(result.points)
        by_vt = {p.valid_time: p.values[0] for p in got if p.param == "avg_tprate"}
        assert by_vt[vt3] == pytest.approx(2.0)
        assert vt0 not in by_vt


# -- solar geometry (cossza) --

class TestSolarCosZenith:
    """``_solar_cos_zenith(valid_time, lat, lon)`` is the cosine of the solar
    zenith angle at a point and instant, via pvlib's NREL solar-position
    algorithm. These pin our thin wrapper -- UTC localization, scalar return,
    night clipping -- not pvlib's astronomy, which it owns."""

    def test_delegates_faithfully_to_pvlib(self):
        # Match pvlib exactly -- no hardcoded constant that rots across library
        # versions. UTC-localized DatetimeIndex, geometric zenith -> cosine.
        import math
        import pandas as pd
        import pvlib
        from ecmwf_charts.derivation import _solar_cos_zenith
        vt, lat, lon = "2026-06-21T12:00:00", 51.5, -0.1
        zenith = float(pvlib.solarposition.get_solarposition(
            pd.DatetimeIndex([vt], tz="UTC"), lat, lon,
        )["zenith"].iloc[0])
        assert _solar_cos_zenith(vt, lat, lon) == pytest.approx(math.cos(math.radians(zenith)))

    def test_summer_noon_sun_is_high(self):
        # London, summer solstice noon UTC: sun well up, cossza near its peak.
        from ecmwf_charts.derivation import _solar_cos_zenith
        assert _solar_cos_zenith("2026-06-21T12:00:00", 51.5, -0.1) > 0.8

    def test_night_is_clipped_to_zero(self):
        # Sun below the horizon: pvlib gives a negative cosine, our wrapper
        # clips it to 0 (the MRT model takes no negative solar load).
        from ecmwf_charts.derivation import _solar_cos_zenith
        assert _solar_cos_zenith("2026-06-21T00:00:00", 51.5, -0.1) == 0.0

    def test_returns_plain_float(self):
        from ecmwf_charts.derivation import _solar_cos_zenith
        assert isinstance(_solar_cos_zenith("2026-06-21T12:00:00", 51.5, -0.1), float)


class TestCossza:
    """``_cossza`` is the only recipe that reads the request point (ctx). Its
    value is pure geometry, but it borrows the ensemble's member width off a
    sibling already in the slice so it stores at the same cardinality as every
    other param -- never a length-1 special case. deps=[] (it depends on no
    forecast data), so it fires the moment any sibling lands at a vt."""

    VT = "2026-06-21T12:00:00"

    def _slice(self, cossza_slot, **siblings):
        sl = {"cossza": cossza_slot}
        sl.update(siblings)
        return sl

    def test_broadcasts_to_sibling_member_width(self):
        from ecmwf_charts.derivation import _cossza, _solar_cos_zenith
        sl = self._slice(
            {self.VT: None},
            ssrd={self.VT: [100.0, 200.0, 300.0]},   # 3-member sibling
        )
        out = _cossza(sl, _CTX)
        cz = _solar_cos_zenith(self.VT, _CTX.lat, _CTX.lon)
        assert out == {self.VT: [pytest.approx(cz)] * 3}   # member-length, uniform

    def test_uses_ctx_point(self):
        # A different request point yields a different sun position.
        from ecmwf_charts.derivation import _cossza, PointContext
        sl = self._slice({self.VT: None}, ssrd={self.VT: [1.0]})
        north = _cossza(sl.copy() | {"cossza": {self.VT: None}}, PointContext(70.0, 0.0))
        equator = _cossza(self._slice({self.VT: None}, ssrd={self.VT: [1.0]}), PointContext(0.0, 0.0))
        assert north[self.VT][0] != pytest.approx(equator[self.VT][0])

    def test_no_sibling_yet_leaves_vt_uncomputed(self):
        # Nothing has landed at the vt: cossza can't size itself, so it waits.
        from ecmwf_charts.derivation import _cossza
        sl = self._slice({self.VT: None}, ssrd={self.VT: None})
        assert _cossza(sl, _CTX) == {}

    def test_self_gates_on_filled_slot(self):
        from ecmwf_charts.derivation import _cossza
        sl = self._slice({self.VT: [0.5, 0.5]}, ssrd={self.VT: [1.0, 2.0]})
        assert _cossza(sl, _CTX) == {}   # already filled -> not recomputed

    def test_ignores_own_and_derived_slots_when_sizing(self):
        # cossza must not size itself off its own slot or an as-yet-unfilled
        # consumer (mrt); it needs a real member-bearing sibling.
        from ecmwf_charts.derivation import _cossza
        sl = self._slice({self.VT: None}, mrt={self.VT: None}, skt={self.VT: [10.0, 11.0]})
        out = _cossza(sl, _CTX)
        assert len(out[self.VT]) == 2   # sized off skt, not mrt/cossza


class TestCosszaIntervalMean:
    """For step-mean-flux models (IFS/AIFS) cossza must be the mean over the
    step [prev, vt] -- the same interval the deaccumulator reads for the flux --
    so ``dsrp = fdir/cossza`` doesn't over-amplify near sunset (where the
    instantaneous endpoint cosine collapses while the interval still had sun).
    ``_cossza_interval_mean`` is a series recipe like the deaccumulator: reads
    the previous vt, skips the first (no predecessor), sizes to a sibling's
    member width. Gated on ssrd_acc so MOGREPS keeps the instantaneous cosine."""

    LAT, LON = 52.5, 13.4                                    # Berlin
    V0, V3 = "2026-07-08T15:00:00", "2026-07-08T18:00:00"    # a step running toward sunset

    def test_mean_exceeds_instantaneous_near_sunset(self):
        # The crux: over [15,18] the sun averaged higher than at the 18:00
        # endpoint, so the step-mean cosine sits well above the value the old
        # code divided by -- that gap is the sunset over-amplification.
        from ecmwf_charts.derivation import _mean_cos_zenith, _solar_cos_zenith
        mean = _mean_cos_zenith(self.V0, self.V3, self.LAT, self.LON)
        assert mean > _solar_cos_zenith(self.V3, self.LAT, self.LON) + 0.1
        assert 0.0 <= mean <= 1.0

    def test_degenerate_interval_equals_instantaneous(self):
        from ecmwf_charts.derivation import _mean_cos_zenith, _solar_cos_zenith
        assert _mean_cos_zenith(self.V3, self.V3, self.LAT, self.LON) == pytest.approx(
            _solar_cos_zenith(self.V3, self.LAT, self.LON), abs=1e-6)

    def test_night_interval_is_zero(self):
        from ecmwf_charts.derivation import _mean_cos_zenith
        assert _mean_cos_zenith("2026-07-08T00:00:00", "2026-07-08T02:00:00",
                                self.LAT, self.LON) == 0.0

    def _slice(self, cossza_by_vt, **siblings):
        sl = {"cossza": dict(cossza_by_vt)}
        sl.update(siblings)
        return sl

    def test_produces_step_mean_and_skips_first_vt(self):
        from ecmwf_charts.derivation import _cossza_interval_mean, _mean_cos_zenith
        sl = self._slice(
            {self.V0: None, self.V3: None},
            ssrd_acc={self.V0: [1.0, 2.0], self.V3: [3.0, 4.0]},   # 2-member sibling
        )
        out = _cossza_interval_mean(sl, PointContext(self.LAT, self.LON))
        expected = _mean_cos_zenith(self.V0, self.V3, self.LAT, self.LON)
        assert out == {self.V3: [pytest.approx(expected)] * 2}     # sized to members
        assert self.V0 not in out                                  # first vt: no predecessor

    def test_self_gates_on_filled_slot(self):
        from ecmwf_charts.derivation import _cossza_interval_mean
        sl = self._slice({self.V0: [0.5], self.V3: [0.5]},
                         ssrd_acc={self.V0: [1.0], self.V3: [2.0]})
        assert _cossza_interval_mean(sl, PointContext(self.LAT, self.LON)) == {}

    def test_gated_on_accumulated_radiation_and_ordered_first(self):
        # Interval-mean is servable only where radiation is accumulated
        # (ssrd_acc), and ordered before the instantaneous fallback so it wins
        # for IFS/AIFS; MOGREPS (no ssrd_acc) is left with instantaneous only.
        from ecmwf_charts.derivation import RECIPES, resolve
        assert RECIPES["cossza"][0].deps == ["ssrd_acc"]
        assert RECIPES["cossza"][1].deps == []
        _, ifs = resolve(["cossza"], {"ssrd_acc"}, {"ssrd_acc", "cossza"})
        assert [v.deps for v in ifs["cossza"]] == [["ssrd_acc"], []]
        _, mog = resolve(["cossza"], {"ssrd"}, {"ssrd", "cossza"})
        assert [v.deps for v in mog["cossza"]] == [[]]

    def test_interval_mean_wins_first_vt_falls_back_to_instant(self):
        # Emulate the emit order (interval-mean variant, then instantaneous):
        # the step-mean fills vt-with-predecessor, the instantaneous fills only
        # the first vt (which has no flux to pair with anyway).
        from ecmwf_charts.derivation import (_cossza, _cossza_interval_mean,
                                             _mean_cos_zenith, _solar_cos_zenith)
        ctx = PointContext(self.LAT, self.LON)
        sl = self._slice({self.V0: None, self.V3: None},
                         ssrd_acc={self.V0: [1.0], self.V3: [2.0]})
        for vt, vals in _cossza_interval_mean(sl, ctx).items():
            sl["cossza"][vt] = vals
        for vt, vals in _cossza(sl, ctx).items():
            sl["cossza"][vt] = vals
        assert sl["cossza"][self.V3][0] == pytest.approx(
            _mean_cos_zenith(self.V0, self.V3, self.LAT, self.LON))
        assert sl["cossza"][self.V0][0] == pytest.approx(
            _solar_cos_zenith(self.V0, self.LAT, self.LON))


class TestMrt:
    """Mean radiant temperature (°C) from surface radiation, net longwave (str),
    and cossza, via thermofeel's Di Napoli (2020) MRT. Net LW arrives ready as a
    dep (reconstructed or deaccumulated upstream, per model); _mrt only builds
    the beam dsrp from fdir/cossza and delegates. These pin faithful delegation,
    not thermofeel's physics upstream, nor the net-LW reconstruction (TestStr)."""

    def _vals(self, **over):
        v = {"ssrd": [600.0], "ssr": [550.0], "strd": [350.0],
             "fdir": [400.0], "str": [-120.0], "cossza": [0.8]}
        v.update(over)
        return v

    def test_delegates_faithfully_to_thermofeel(self):
        # Rebuild dsrp exactly as _mrt does and pass net LW straight through as
        # strr -- compare to a direct thermofeel call. No reconstruction here.
        import numpy as np
        import thermofeel
        from ecmwf_charts.derivation import _mrt
        v = self._vals()
        ssrd, ssr, strd, fdir, strr, cz = (
            np.array(v[k], float) for k in ("ssrd", "ssr", "strd", "fdir", "str", "cossza")
        )
        dsrp = thermofeel.approximate_dsrp(fdir, cz)
        expected = float(thermofeel.calculate_mean_radiant_temperature(
            ssrd=ssrd, ssr=ssr, dsrp=dsrp, strd=strd, fdir=fdir, strr=strr, cossza=cz,
        )[0] - 273.15)
        assert _mrt(v)[0] == pytest.approx(expected)

    def test_sun_load_lifts_mrt_above_air(self):
        # Strong beam: MRT sits well above a ~30°C air temp.
        from ecmwf_charts.derivation import _mrt
        assert _mrt(self._vals())[0] > 30.0

    def test_night_is_longwave_only_and_finite(self):
        # Sun down: no SW (ssrd/fdir/ssr = 0, cossza = 0), net LW loss only. MRT
        # is finite and near surface/air temperatures -- no NaN, no None.
        from ecmwf_charts.derivation import _mrt
        got = _mrt(self._vals(ssrd=[0.0], fdir=[0.0], ssr=[0.0], cossza=[0.0], str=[-30.0]))[0]
        assert got is not None
        assert -40.0 < got < 50.0

    def test_propagates_none_per_member(self):
        from ecmwf_charts.derivation import _mrt
        got = _mrt(self._vals(
            ssrd=[600.0, None], ssr=[550.0, 550.0], strd=[350.0, 350.0],
            fdir=[400.0, 400.0], str=[-120.0, -120.0], cossza=[0.8, 0.8],
        ))
        assert got[0] is not None
        assert got[1] is None

    def test_per_member_array_handled(self):
        from ecmwf_charts.derivation import _mrt
        got = _mrt(self._vals(
            ssrd=[600.0, 100.0], ssr=[550.0, 90.0], strd=[350.0, 340.0],
            fdir=[400.0, 20.0], str=[-120.0, -140.0], cossza=[0.8, 0.3],
        ))
        assert len(got) == 2
        assert got[0] > got[1]   # more sun -> higher MRT


class TestStr:
    """Net longwave flux str (W/m²) reconstructed from downwelling LW + skin
    temperature for models without native net LW (MOGREPS/AIFS):
    str = strd − (εσTs⁴ + (1−ε)·strd), ε=0.96. (The ECMWF path instead
    deaccumulates native accumulated str -- see TestDeaccumulateFlux.)"""

    def test_reconstructs_net_lw_with_emissivity(self):
        # Rebuild the grey-body upwelling from the module's own constants and
        # compare -- pins the ε=0.96 reconstruction, not a literal.
        from ecmwf_charts.derivation import _str_from_skin, _SURFACE_EMISSIVITY, _SIGMA
        strd, skt = 350.0, 30.0
        lwup = _SURFACE_EMISSIVITY * _SIGMA * (skt + 273.15) ** 4 + (1 - _SURFACE_EMISSIVITY) * strd
        assert _str_from_skin({"strd": [strd], "skt": [skt]})[0] == pytest.approx(strd - lwup)

    def test_warm_surface_loses_longwave(self):
        # A surface warmer than the effective sky emits more than it receives:
        # net LW is negative (a loss).
        from ecmwf_charts.derivation import _str_from_skin
        assert _str_from_skin({"strd": [350.0], "skt": [30.0]})[0] < 0.0

    def test_propagates_none_per_member(self):
        from ecmwf_charts.derivation import _str_from_skin
        got = _str_from_skin({"strd": [350.0, None], "skt": [30.0, 30.0]})
        assert got[0] is not None and got[1] is None

    def test_per_member_array_handled(self):
        from ecmwf_charts.derivation import _str_from_skin
        got = _str_from_skin({"strd": [350.0, 340.0], "skt": [30.0, 15.0]})
        assert len(got) == 2 and all(x < 0 for x in got)


class TestFdirErbs:
    """Horizontal direct beam fdir (W/m²) from ssrd + cossza via pvlib's Erbs
    decomposition, for models without native fdir (ECMWF). fdir = ssrd − dhi;
    pvlib clamps to all-diffuse near the horizon so fdir -> 0 at low sun. These
    pin our slice wrapper + the ssrd−dhi extraction, not pvlib's correlation."""

    VT = "2026-06-21T12:00:00"

    def _slice(self, ssrd, cossza):
        return {"ssrd": {self.VT: ssrd}, "cossza": {self.VT: cossza},
                "fdir": {self.VT: None}}

    def test_delegates_to_pvlib_erbs(self):
        # fdir = ssrd − pvlib's diffuse horizontal, at our cossza-derived zenith.
        import numpy as np
        import pvlib
        from ecmwf_charts.derivation import _fdir_erbs
        ghi, cz = 800.0, 0.8
        zen = np.degrees(np.arccos(cz))
        doy = datetime.fromisoformat(self.VT).timetuple().tm_yday
        dhi = float(pvlib.irradiance.erbs(np.array([ghi]), np.array([zen]), doy)["dhi"][0])
        out = _fdir_erbs(self._slice([ghi], [cz]), _CTX)
        assert out[self.VT][0] == pytest.approx(ghi - dhi)

    def test_clear_sky_is_mostly_beam(self):
        # High sun, high GHI (clear): the direct beam is a large share of GHI.
        from ecmwf_charts.derivation import _fdir_erbs
        out = _fdir_erbs(self._slice([900.0], [0.9]), _CTX)
        assert out[self.VT][0] > 0.5 * 900.0

    def test_sun_down_no_beam(self):
        # cossza 0 -> pvlib clamps to all-diffuse -> no direct beam.
        from ecmwf_charts.derivation import _fdir_erbs
        out = _fdir_erbs(self._slice([0.0], [0.0]), _CTX)
        assert out[self.VT][0] == pytest.approx(0.0, abs=1.0)

    def test_propagates_none_per_member(self):
        from ecmwf_charts.derivation import _fdir_erbs
        out = _fdir_erbs(self._slice([800.0, None], [0.8, 0.8]), _CTX)
        assert out[self.VT][0] is not None and out[self.VT][1] is None

    def test_self_gates_and_waits_for_deps(self):
        from ecmwf_charts.derivation import _fdir_erbs
        filled = self._slice([800.0], [0.8]); filled["fdir"][self.VT] = [123.0]
        assert _fdir_erbs(filled, _CTX) == {}          # already computed
        waiting = {"ssrd": {self.VT: [800.0]}, "cossza": {self.VT: None},
                   "fdir": {self.VT: None}}
        assert _fdir_erbs(waiting, _CTX) == {}          # cossza not yet placed


class TestAlbedoRecipe:
    """`_albedo` mirrors `_cossza`: reads the request point (ctx) + the vt's
    calendar month, looks up the vendored climatology (surface_albedo), and
    borrows a sibling's member width. deps=[]; feeds net shortwave where a model
    publishes global-horizontal shortwave but no net (AIFS)."""

    VT = "2026-07-08T12:00:00"    # month 7

    def _slice(self, albedo_slot, **siblings):
        sl = {"albedo": albedo_slot}
        sl.update(siblings)
        return sl

    def test_broadcasts_to_sibling_member_width(self):
        from ecmwf_charts.derivation import _albedo
        from ecmwf_charts.albedo import surface_albedo
        sl = self._slice({self.VT: None}, ssrd={self.VT: [1.0, 2.0, 3.0]})
        out = _albedo(sl, PointContext(23.0, 13.0))            # Sahara, July
        assert out == {self.VT: [pytest.approx(surface_albedo(23.0, 13.0, 7))] * 3}

    def test_uses_ctx_point(self):
        from ecmwf_charts.derivation import _albedo
        sahara = _albedo(self._slice({self.VT: None}, ssrd={self.VT: [1.0]}), PointContext(23.0, 13.0))
        amazon = _albedo(self._slice({self.VT: None}, ssrd={self.VT: [1.0]}), PointContext(-3.0, -60.0))
        assert sahara[self.VT][0] > amazon[self.VT][0] + 0.15   # bright desert vs dark forest

    def test_no_sibling_waits(self):
        from ecmwf_charts.derivation import _albedo
        assert _albedo(self._slice({self.VT: None}, ssrd={self.VT: None}), PointContext(0.0, 0.0)) == {}

    def test_self_gates_on_filled_slot(self):
        from ecmwf_charts.derivation import _albedo
        assert _albedo(self._slice({self.VT: [0.2]}, ssrd={self.VT: [1.0]}), PointContext(0.0, 0.0)) == {}


class TestSsrFromAlbedo:
    """`ssr = ssrd*(1 - albedo)` -- net surface shortwave for models publishing
    global-horizontal shortwave but no net (AIFS), the reflected fraction being
    the climatological surface albedo. Ordered after the ssr_acc deaccumulation,
    so IFS keeps its native net shortwave and only AIFS falls to the estimate."""

    def test_net_is_ssrd_minus_reflected(self):
        from ecmwf_charts.derivation import _ssr_from_albedo
        assert _ssr_from_albedo({"ssrd": [800.0], "albedo": [0.2]})[0] == pytest.approx(640.0)

    def test_propagates_none_per_member(self):
        from ecmwf_charts.derivation import _ssr_from_albedo
        assert _ssr_from_albedo({"ssrd": [None, 800.0], "albedo": [0.2, None]}) == [None, None]

    def test_per_member_array(self):
        from ecmwf_charts.derivation import _ssr_from_albedo
        got = _ssr_from_albedo({"ssrd": [800.0, 400.0], "albedo": [0.2, 0.3]})
        assert got == [pytest.approx(640.0), pytest.approx(280.0)]

    def test_variant_selection_is_exclusive_deaccum_ifs_albedo_aifs(self):
        # Exactly one ssr variant is servable per model, so the albedo estimate
        # can never race IFS's native net shortwave. The albedo path is gated on
        # skt (the skin-reconstruction signal AIFS carries, IFS doesn't) just as
        # str's variants are, keeping the two disjoint. IFS (ssr_acc, no skt) ->
        # deaccum only; AIFS (skt, no ssr_acc) -> albedo only.
        from ecmwf_charts.derivation import RECIPES, resolve
        assert RECIPES["ssr"][0].deps == ["ssr_acc"]                        # native net
        assert set(RECIPES["ssr"][1].deps) == {"ssrd", "albedo", "skt"}     # albedo estimate
        _, ifs = resolve(["ssr"], {"ssr_acc"}, {"ssr_acc", "ssrd", "albedo", "ssr"})
        assert [v.deps for v in ifs["ssr"]] == [["ssr_acc"]]                # albedo excluded
        _, aifs = resolve(["ssr"], {"ssrd_acc", "skt"}, {"ssrd", "albedo", "skt", "ssr"})
        assert [set(v.deps) for v in aifs["ssr"]] == [{"ssrd", "albedo", "skt"}]


class TestUtciRadiantBound:
    """Full UTCI reads tr from mrt, which can sit far from air temp, so it adds
    the tr−tdb refuse bound the shaded index (tr==tdb) can never trigger.
    Bröde's fit covers −30 ≤ tr−tdb ≤ 70; a smooth-overshoot margin (±10) is
    accepted, beyond it refused (-> None). Air temp/vapour kept mild here so the
    tr−tdb gate is the only one that can fire."""

    def _compute(self, tdb, tr, rh=50.0, wind=2.0):
        return _utci("mrt")({"2t": [tdb], "2r": [rh], "10si": [wind], "mrt": [tr]})[0]

    def test_within_upper_margin_accepted(self):
        # tr−tdb = 75: past the fit's +70 but inside the +10 margin -> a value.
        assert self._compute(20.0, 95.0) is not None

    def test_beyond_upper_margin_refused(self):
        # tr−tdb = 85: past the margin -> refuse rather than extrapolate.
        assert self._compute(20.0, 105.0) is None

    def test_within_lower_margin_accepted(self):
        # tr−tdb = −35: inside the −40 margin -> a value.
        assert self._compute(20.0, -15.0) is not None

    def test_beyond_lower_margin_refused(self):
        # tr−tdb = −45: past the margin -> None.
        assert self._compute(20.0, -25.0) is None

    def test_shaded_diagonal_never_refused_by_this_bound(self):
        # tr == tdb -> tr−tdb == 0, always inside the bound (regression guard
        # that the new term doesn't touch the shaded index).
        assert _utci("2t")({"2t": [50.0], "2r": [10.0], "10si": [2.0]})[0] is not None
