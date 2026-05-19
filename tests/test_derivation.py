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
    """servable_params(model) = native_params(model) ∪ {derivable via RECIPES}.
    The reader uses this to decide which (run, param) pairs the stream
    will emit, including via derivation."""

    def test_aifs_unchanged_since_natives_already_cover_all_recipes(self):
        """AIFS natively serves 2d, tp, tcc plus the synoptic-page PL set
        (t/u/v/q at 850 hPa and tcw) — derivation adds nothing on top."""
        assert servable_params("aifs") == {
            "2t", "2d", "10u", "10v", "tp", "tcc",
            "t@850hPa", "u@850hPa", "v@850hPa", "q@850hPa", "tcw",
        }

    def test_arome_gains_2d_tp_tcc_via_derivation(self):
        """AROME publishes 2t+2r (→2d), tirf+tsnowp+tgrp (→tp),
        hcc+mcc+lcc (→tcc) — all three derivations apply."""
        ps = servable_params("arome-france")
        assert "2d" in ps and "tp" in ps and "tcc" in ps
        # Natives still present
        assert "2t" in ps and "2r" in ps and "hcc" in ps

    def test_raises_for_unknown_model(self):
        with pytest.raises(ValueError):
            servable_params("nonexistent-model")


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
    async def test_passes_through_native_params_unchanged(self):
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
