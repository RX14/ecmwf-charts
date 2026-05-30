"""Recipes for params we derive from a model's native data.

A recipe takes the per-member values for each of its dep params at a
single (valid_time, member_type) point and produces the per-member
values for the derived param at that point. The Reader's stream
applies these when a requested param isn't native to a run but its
deps are -- e.g. AROME doesn't publish 2d but it does publish 2t and
2r, so the Reader fetches the deps, applies Bolton 1980, and emits
the derived 2d alongside the native step events.

Recipes are universal physics. They don't know which office produced
the data; they only know the dep param names. ``servable_params``
takes a model and returns natives ∪ recipes whose deps are all native.
"""

import asyncio
import math
from dataclasses import dataclass
from datetime import datetime
from math import log
from typing import Callable

from ecmwf_charts.offices import expected_for_run, stored_params
from ecmwf_charts.reader import RunExpected, StepResult, StreamFn, StreamResult
from ecmwf_charts.store import Run


@dataclass(frozen=True)
class Recipe:
    deps: list[str]
    compute: Callable[[dict[str, list[float | None]]], list[float | None]]


def _bolton_2d(values: dict[str, list[float | None]]) -> list[float | None]:
    """Bolton 1980 dewpoint from 2m temperature (°C) and relative humidity
    (%). Accurate to ~0.05°C over the meteorological range, well under
    forecast skill. Per-member elementwise.

    Td = 243.5γ / (17.67 − γ),  γ = ln(RH/100) + 17.67·T/(T+243.5)
    """
    ts = values["2t"]
    rhs = values["2r"]
    out: list[float | None] = []
    for t, rh in zip(ts, rhs):
        if t is None or rh is None or rh <= 0:
            out.append(None)
            continue
        gamma = log(rh / 100.0) + 17.67 * t / (t + 243.5)
        out.append(243.5 * gamma / (17.67 - gamma))
    return out


def _random_overlap_tcc(values: dict[str, list[float | None]]) -> list[float | None]:
    """Total cloud cover via random overlap of low/mid/high layers, the
    standard NWP assumption when layers are treated as independent.

    TCC = 1 − (1−L)(1−M)(1−H).  Layer values in % (0–100); return same.
    """
    lows = values["lcc"]
    mids = values["mcc"]
    highs = values["hcc"]
    out: list[float | None] = []
    for l, m, h in zip(lows, mids, highs):
        if l is None or m is None or h is None:
            out.append(None)
            continue
        frac = 1.0 - (1.0 - l / 100.0) * (1.0 - m / 100.0) * (1.0 - h / 100.0)
        out.append(frac * 100.0)
    return out


def _sum_tp_arome(values: dict[str, list[float | None]]) -> list[float | None]:
    """Total precipitation = rain + snow + graupel (all mm), elementwise.
    Definitional sum for AROME, which publishes precipitation by
    hydrometeor type (rain/snow/graupel)."""
    rain = values["tirf"]
    snow = values["tsnowp"]
    graupel = values["tgrp"]
    out: list[float | None] = []
    for r, s, g in zip(rain, snow, graupel):
        if r is None or s is None or g is None:
            out.append(None)
            continue
        out.append(r + s + g)
    return out


def _bolton_thetae_k(t_k: float, td_k: float, p_hpa: float) -> float:
    """Bolton 1980 equivalent potential temperature θ_e (K).
    Eq 21 for T_LCL from T, T_d; eq 38 for θ_e."""
    t_lcl = 1.0 / (1.0 / (td_k - 56.0) + math.log(t_k / td_k) / 800.0) + 56.0
    td_c = td_k - 273.15
    e = 6.112 * math.exp(17.67 * td_c / (td_c + 243.5))
    r = 0.622 * e / (p_hpa - e)
    theta = t_k * (1000.0 / p_hpa) ** 0.2854
    return theta * math.exp((3036.0 / t_lcl - 1.78) * r * (1.0 + 0.448 * r))


def _dpt_from_q_t_at_850(values: dict[str, list[float | None]]) -> list[float | None]:
    """Dewpoint at 850 hPa from specific humidity (g/kg) + temperature (°C).
    Convert q to vapor pressure via mixing ratio, then Bolton 1980 inverse:
    Td = 243.5γ / (17.67 − γ),  γ = ln(e / 6.112)."""
    ts = values["t@850hPa"]
    qs = values["q@850hPa"]
    out: list[float | None] = []
    for t, q_g in zip(ts, qs):
        if t is None or q_g is None or q_g <= 0:
            out.append(None)
            continue
        q = q_g / 1000.0  # g/kg → kg/kg
        w = q / (1.0 - q)
        e_hpa = 850.0 * w / (0.622 + w)
        gamma = math.log(e_hpa / 6.112)
        out.append(243.5 * gamma / (17.67 - gamma))
    return out


def _dpt_from_r_t(t_key: str, r_key: str):
    """Closure returning a recipe compute that derives Td from T (°C) and
    RH (%) at any pressure level. Same Bolton 1980 / Magnus form as the
    surface ``_bolton_2d`` recipe -- dewpoint depends only on vapour
    pressure, so the formula is level-agnostic and the keys differ only
    in which (param@level) bucket they read from. Used for ensemble
    products (GEPS) that publish RH at PL but not specific humidity.

    Td = 243.5γ / (17.67 − γ),  γ = ln(RH/100) + 17.67·T/(T+243.5)
    """
    def compute(values: dict[str, list[float | None]]) -> list[float | None]:
        ts = values[t_key]
        rhs = values[r_key]
        out: list[float | None] = []
        for t, rh in zip(ts, rhs):
            if t is None or rh is None or rh <= 0:
                out.append(None)
                continue
            gamma = log(rh / 100.0) + 17.67 * t / (t + 243.5)
            out.append(243.5 * gamma / (17.67 - gamma))
        return out
    return compute


def _wind_speed(u_key: str, v_key: str):
    """Closure returning a recipe compute that produces sqrt(u² + v²)
    elementwise from the named u and v traces. Works for any (u, v)
    pair — surface 10u/10v → 10si, pressure-level u@850hPa/v@850hPa →
    ws@850hPa, etc."""
    def compute(values: dict[str, list[float | None]]) -> list[float | None]:
        us = values[u_key]
        vs = values[v_key]
        out: list[float | None] = []
        for u, v in zip(us, vs):
            if u is None or v is None:
                out.append(None)
                continue
            out.append(math.sqrt(u * u + v * v))
        return out
    return compute


def _10u_from_speed_dir(values: dict[str, list[float | None]]) -> list[float | None]:
    """Eastward 10 m wind from speed + meteorological direction (degrees,
    blowing-from): u = -s·sinθ. Inverse of the speed recipe, for Met Office
    which publishes 10si/10wdir rather than components. A northerly (θ=0)
    gives u=0; an easterly (θ=90) gives u=-s (blowing west)."""
    speeds = values["10si"]
    dirs = values["10wdir"]
    out: list[float | None] = []
    for s, d in zip(speeds, dirs):
        if s is None or d is None:
            out.append(None)
            continue
        out.append(-s * math.sin(math.radians(d)))
    return out


def _10v_from_speed_dir(values: dict[str, list[float | None]]) -> list[float | None]:
    """Northward 10 m wind: v = -s·cosθ. A northerly (θ=0) gives v=-s
    (blowing south); an easterly (θ=90) gives v=0."""
    speeds = values["10si"]
    dirs = values["10wdir"]
    out: list[float | None] = []
    for s, d in zip(speeds, dirs):
        if s is None or d is None:
            out.append(None)
            continue
        out.append(-s * math.cos(math.radians(d)))
    return out


def _thw_from_t_dpt_at_850(values: dict[str, list[float | None]]) -> list[float | None]:
    """Wet-bulb potential temperature at 850 hPa from t + Td (both °C).
    Compute θ_e via Bolton 1980, then bisect to find the saturated parcel
    at 1000 hPa with the same θ_e — that temperature is θ_w."""
    ts = values["t@850hPa"]
    tds = values["dpt@850hPa"]
    out: list[float | None] = []
    for t_c, td_c in zip(ts, tds):
        if t_c is None or td_c is None:
            out.append(None)
            continue
        target = _bolton_thetae_k(t_c + 273.15, td_c + 273.15, 850.0)
        # Bisection: θ_w of a saturated parcel monotonically increases with T
        lo, hi = -80.0, 60.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            mid_k = mid + 273.15
            test = _bolton_thetae_k(mid_k, mid_k, 1000.0)
            if test < target:
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi))
    return out


def _sum_tp_arpege(values: dict[str, list[float | None]]) -> list[float | None]:
    """Total precipitation for ARPEGE-family models, which partition
    differently: by source-process and hydrometeor (convective/large-scale
    × rain/snow). Sum of the 2x2 split equals total accumulated precip."""
    crr = values["crr"]
    lsrr = values["lsrr"]
    csfwe = values["csfwe"]
    lsfwe = values["lsfwe"]
    out: list[float | None] = []
    for cr, lr, cs, ls in zip(crr, lsrr, csfwe, lsfwe):
        if cr is None or lr is None or cs is None or ls is None:
            out.append(None)
            continue
        out.append(cr + lr + cs + ls)
    return out


# Recipes keyed by output param. Multiple variants share one output
# when different models partition the same physical quantity differently
# (e.g. AROME splits precip by hydrometeor, ARPEGE by source-process).
# ``_match_recipe`` picks the first variant whose deps are all native to
# a given model, so adding a third model's variant is a pure append.
RECIPES: dict[str, list[Recipe]] = {
    "2d":  [Recipe(deps=["2t", "2r"],                          compute=_bolton_2d)],
    "tcc": [Recipe(deps=["lcc", "mcc", "hcc"],                 compute=_random_overlap_tcc)],
    "tp":  [
        Recipe(deps=["tirf", "tsnowp", "tgrp"],                compute=_sum_tp_arome),
        Recipe(deps=["crr", "lsrr", "csfwe", "lsfwe"],         compute=_sum_tp_arpege),
    ],
    "dpt@850hPa":   [
        Recipe(deps=["q@850hPa", "t@850hPa"],                  compute=_dpt_from_q_t_at_850),
        Recipe(deps=["r@850hPa", "t@850hPa"],                  compute=_dpt_from_r_t("t@850hPa", "r@850hPa")),
    ],
    "dpt@700hPa":   [
        Recipe(deps=["r@700hPa", "t@700hPa"],                  compute=_dpt_from_r_t("t@700hPa", "r@700hPa")),
    ],
    "thw@850hPa": [Recipe(deps=["t@850hPa", "dpt@850hPa"],       compute=_thw_from_t_dpt_at_850)],
    "10si":       [Recipe(deps=["10u", "10v"],                 compute=_wind_speed("10u", "10v"))],
    "ws@850hPa":  [Recipe(deps=["u@850hPa", "v@850hPa"],       compute=_wind_speed("u@850hPa", "v@850hPa"))],
    # Inverse, for sources that publish speed + direction (Met Office):
    # components from 10si + 10wdir so the u/v-consuming wind-rose works.
    "10u":        [Recipe(deps=["10si", "10wdir"],             compute=_10u_from_speed_dir)],
    "10v":        [Recipe(deps=["10si", "10wdir"],             compute=_10v_from_speed_dir)],
}


def _match_recipe(output_param: str, natives: set[str]) -> Recipe | None:
    """Return the first recipe for ``output_param`` whose deps are
    a subset of the given natives, or None if no variant matches."""
    for recipe in RECIPES.get(output_param, ()):
        if set(recipe.deps).issubset(natives):
            return recipe
    return None


def servable_params(model: str, member_type: str) -> set[str]:
    """What the reader can serve for this (model, mt) bucket: native params
    plus any derivable from them via RECIPES, including chains (recipes
    whose deps are themselves derived). Fixpoint expansion: keep adding
    any recipe whose deps are now in the servable set, until no more get
    added.

    Per-mt because natives differ per bucket (GDPS fc has q@PL, GEPS pf
    has r@PL instead), and the chosen recipe variant depends on which
    deps are actually available in that bucket.

    Raises like ``stored_params`` if no office handles the model. Returns
    the empty set if the model has no product serving ``mt``."""
    servable = set(stored_params(model, member_type))
    changed = True
    while changed:
        changed = False
        for output in RECIPES:
            if output in servable:
                continue
            if _match_recipe(output, servable) is not None:
                servable.add(output)
                changed = True
    return servable


def _resolve_recipes(
    params: list[str], natives: set[str], servable: set[str],
) -> dict[str, Recipe]:
    """Build ``{derived_param: Recipe}`` for the requested ``params`` that
    aren't native, depth-first so a chained intermediate is inserted into the
    dict before the recipe that consumes it (the emission loop relies on that
    order).

    Cycle-safe: a dep that's currently mid-resolution is treated as
    unsatisfiable, so a cyclic recipe variant is skipped for the next
    (acyclic) one. The recipe graph genuinely contains a cycle
    (``10si`` <-> ``10u``/``10v``); without the in-progress guard a variant
    whose cyclic dep happened to be ``servable`` would recurse forever.
    """
    derived_recipes: dict[str, Recipe] = {}
    in_progress: set[str] = set()

    def _resolve(p: str) -> bool:
        if p in natives or p in derived_recipes:
            return True
        if p not in servable or p in in_progress:
            return False
        in_progress.add(p)
        try:
            for variant in RECIPES.get(p, ()):
                # Every non-native dep must actually resolve; one that's
                # mid-resolution (a cycle) returns False, so this variant is
                # skipped in favour of the next. Resolving the deps here also
                # inserts them into derived_recipes before p.
                if all(d in natives or _resolve(d) for d in variant.deps):
                    derived_recipes[p] = variant
                    return True
            return False
        finally:
            in_progress.discard(p)

    for p in params:
        if p not in natives:
            _resolve(p)
    return derived_recipes


async def derived_stream(
    inner_stream: StreamFn,
    params: list[str],
    lat: float,
    lon: float,
    runs: list[Run],
    *,
    since: datetime | None = None,
    until: datetime | None = None,
) -> StreamResult:
    """Middleware around a native stream callable that resolves derivation.

    Per-run, partitions the client's requested params into:
    - ``direct``: native to the run, passed through unchanged
    - ``derived``: not native but recipe deps are; the inner stream fetches
      the deps and this wrapper applies the recipe per (vt, mt) when all
      deps for a key have arrived.

    The inner stream is called with the *union of directs and deps* so
    each run only fetches what it can serve. The wrapper rewrites
    expected[run].params from inner's natives-list back to the client's
    requested-and-servable set, so the SSE init event surfaces what the
    client actually asked for.

    ``inner_stream`` is a callable with the same signature as
    Reader._stream_native — taking it as a function (rather than the
    Reader instance) keeps the dependency a one-way edge from derivation
    to reader's data classes, and lets tests pass a stub stream directly.
    """
    # Per-(run, mt) routing: (direct_set, {derived_param: chosen_recipe}).
    # Keyed on the mt as well as the run because two products of the same
    # model can publish different param sets per member-type bucket --
    # GDPS (fc) publishes native 2d + q@PL, GEPS (pf) publishes 2r + r@PL
    # instead, so the fc bucket resolves 2d as direct while the pf bucket
    # resolves it via the bolton recipe, and dpt@PL picks the q+t variant
    # for fc but the r+t variant for pf. Routing at the (run, mt) grain
    # is what lets the emit loop choose correctly when StepResults arrive.
    #
    # Chains: a recipe whose deps include another derived param resolves
    # via depth-first recursion, inserting intermediates into
    # derived_recipes before their consumers so the dict iteration order
    # matches dependency order.
    routing: dict[tuple[str, str], tuple[set[str], dict[str, Recipe]]] = {}
    inner_fetch: set[str] = set()
    # Per-run union of advertised params (direct ∪ requested-derived
    # across the run's mts), used to rewrite expected[run].params below.
    advertised_per_run: dict[str, set[str]] = {}
    for run in runs:
        # Pull mts the same way the reader does so routing is built
        # before the inner stream opens. since defaults to run.init_time
        # for forecast runs; analysis runs require a caller-supplied since.
        run_since = since if since is not None else run.init_time
        _, member_types = expected_for_run(run, since=run_since, until=until)
        advertised: set[str] = set()
        for mt in member_types:
            natives = stored_params(run.model, mt)
            servable = servable_params(run.model, mt)
            direct = {p for p in params if p in natives}
            derived_recipes = _resolve_recipes(params, natives, servable)
            routing[(run.id, mt)] = (direct, derived_recipes)
            inner_fetch |= direct
            for recipe in derived_recipes.values():
                # The inner stream only knows how to fetch natives; the
                # rest of the chain materialises in the buffer from the
                # recipe.
                inner_fetch |= {d for d in recipe.deps if d in natives}
            advertised |= direct
            advertised |= set(derived_recipes) & set(params)
        advertised_per_run[run.id] = advertised

    inner = await inner_stream(
        sorted(inner_fetch), lat, lon, runs,
        since=since, until=until,
    )

    requested = set(params)
    # Rewrite expected per-run params to reflect the client's request,
    # filtered to what each run can actually serve (direct or derived)
    # in at least one of its mts. Chained intermediates (derived params
    # the client didn't ask for, only included to feed another derivation)
    # are NOT advertised — the client sees the same surface as if
    # chaining weren't a thing.
    new_expected: dict[str, RunExpected] = {}
    for run_id, re in inner.expected.items():
        new_expected[run_id] = RunExpected(
            model=re.model,
            init_time=re.init_time,
            valid_times=re.valid_times,
            member_types=re.member_types,
            params=sorted(advertised_per_run.get(run_id, set())),
        )

    # Params track the client-facing param set (not inner's dep set).
    from ecmwf_charts.param import Param
    params_meta = [Param.from_code(p) for p in params]

    async def _points():
        # Buffer per (run_id, vt, mt) -> {param: per-member values}. Holds
        # native StepResult values until a recipe's deps are all present,
        # then emits the derived StepResult. Native passes through eagerly.
        # Chained intermediates land in the buffer but aren't yielded —
        # only params the client actually requested cross the boundary.
        buf: dict[tuple[str, str, str], dict[str, list]] = {}
        async for sr in inner.points:
            key = (sr.run_id, sr.valid_time, sr.member_type)
            direct, derived_recipes = routing.get(
                (sr.run_id, sr.member_type), (set(), {}),
            )

            if sr.param in direct:
                yield sr

            buf.setdefault(key, {})[sr.param] = sr.values

            # Fixpoint: a derived param's emission can unlock further
            # derivations whose deps now include the just-computed value.
            # Keep iterating until no new param fires.
            changed = True
            while changed:
                changed = False
                for derived_p, recipe in derived_recipes.items():
                    if derived_p in buf[key]:
                        continue
                    if not all(d in buf[key] for d in recipe.deps):
                        continue
                    dep_values = {d: buf[key][d] for d in recipe.deps}
                    derived_values = recipe.compute(dep_values)
                    buf[key][derived_p] = derived_values
                    changed = True
                    if derived_p in requested:
                        yield StepResult(
                            run_id=sr.run_id,
                            model=sr.model,
                            valid_time=sr.valid_time,
                            member_type=sr.member_type,
                            param=derived_p,
                            values=derived_values,
                        )

    return StreamResult(
        lat=inner.lat,
        lon=inner.lon,
        params=params_meta,
        expected=new_expected,
        points=_points(),
        _stop_event=inner._stop_event,
    )
