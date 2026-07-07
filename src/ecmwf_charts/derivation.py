"""Recipes for params we derive from a model's native data.

A recipe takes the per-member values for each of its dep params at a
single (valid_time, member_type) point and produces the per-member
values for the derived param at that point. The Reader's stream
applies these when a requested param isn't native to a run but its
deps are -- e.g. CMC GEPS doesn't publish 2d but it does publish 2t
and 2r, so the Reader fetches the deps, applies Bolton 1980, and emits
the derived 2d alongside the native step events.

Recipes are universal physics. They don't know which office produced
the data; they only know the dep param names. ``servable_params``
takes a model and returns natives ∪ recipes whose deps are all native.
"""

import asyncio
import inspect
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from math import log
from typing import Awaitable, Callable

import numpy as np
import thermofeel

from ecmwf_charts._heatx_worker import heat_index_lu_one
from ecmwf_charts.offices import expected_for_run, stored_params
from ecmwf_charts.reader import RunExpected, StepResult, StreamFn, StreamResult
from ecmwf_charts.store import Run


@dataclass(frozen=True)
class Recipe:
    deps: list[str]
    # A compute may be synchronous (the pure-physics recipes) or a coroutine
    # (the heat index, which offloads to a process pool); the stream awaits
    # the result if it's awaitable.
    compute: Callable[
        [dict[str, list[float | None]]],
        list[float | None] | Awaitable[list[float | None]],
    ]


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


def _rh_from_t_td(values: dict[str, list[float | None]]) -> list[float | None]:
    """Relative humidity (%) from 2m temperature and dewpoint (both °C) —
    the inverse of the Bolton dewpoint recipe, sharing its constants so the
    two round-trip. RH is the ratio of saturation vapour pressure at the
    dewpoint to that at the temperature. Per-member elementwise.

    RH = 100·exp(17.67·Td/(Td+243.5) − 17.67·T/(T+243.5))

    Capped at 100%: noisy data can put Td marginally above T (apparent
    supersaturation), which the raw ratio would render as RH > 100.
    """
    ts = values["2t"]
    tds = values["2d"]
    out: list[float | None] = []
    for t, td in zip(ts, tds):
        if t is None or td is None:
            out.append(None)
            continue
        rh = 100.0 * math.exp(
            17.67 * td / (td + 243.5) - 17.67 * t / (t + 243.5)
        )
        out.append(min(100.0, rh))
    return out


# The Lu & Romps solver is CPU-heavy pure-Python (an iterative root-find,
# ~3 ms per member), so computing a 51-member ensemble inline would block the
# event loop for seconds. Members are fanned across a process pool instead.
#
# forkserver, not plain fork or spawn: a clean helper process is started once,
# preloads only _heatx_worker (+ pythermalcomfort/numba), and forks workers
# from itself. numba is thus imported once and inherited by every worker; and
# -- unlike spawn -- workers never re-import this program's __main__, so the
# app entry point needs no import-deferral or boot guard. Unlike plain fork,
# the helper is a fresh minimal process, so nothing of the running server's
# event loop, threads, or sockets is inherited. Idle until the first submit.
_HEATX_CTX = multiprocessing.get_context("forkserver")
_HEATX_CTX.set_forkserver_preload(["ecmwf_charts._heatx_worker"])
_HEATX_POOL = ProcessPoolExecutor(
    max_workers=max(1, (os.cpu_count() or 1) - 2),
    mp_context=_HEATX_CTX,
)


async def _heat_index_lu(values: dict[str, list[float | None]]) -> list[float | None]:
    """Lu & Romps (2022) extended heat index (°C) from 2m temperature and
    relative humidity (%). Fans one member per pool task and gathers;
    ``asyncio.gather`` preserves order, so the result lines up with the member
    arrays. Missing members short-circuit to None inside the worker.
    """
    ts = values["2t"]
    rhs = values["2r"]
    loop = asyncio.get_running_loop()
    return list(await asyncio.gather(*(
        loop.run_in_executor(_HEATX_POOL, heat_index_lu_one, t, rh)
        for t, rh in zip(ts, rhs)
    )))


def _wind_speed(u_key: str, v_key: str):
    """Closure returning a recipe compute that produces sqrt(u² + v²)
    elementwise from the named u and v traces (surface 10u/10v → 10si)."""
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


# Bröde (2012) UTCI polynomial fit range, with a small smooth-overshoot
# margin beyond which the approximation stops being trustworthy: past ~55°C
# the shaded diagonal rolls over (UTCI falls as air temp rises), and vapour
# pressure past ~55 hPa extrapolates ever more steeply. Wind is clamped
# rather than refused -- calm and strong wind are legitimate regimes the
# polynomial has an accepted convention for. The tr-tdb bound is omitted:
# shaded UTCI has tr == tdb, so it can never trigger (it lands with the mrt
# recipe that can).
_UTCI_TDB_ACCEPT = (-55.0, 55.0)   # °C   (fit -50..50, +5 margin)
_UTCI_VP_ACCEPT_MAX = 55.0         # hPa  (fit ≤50, +5 margin)
_UTCI_WIND_CLAMP = (0.5, 17.0)     # m/s


def _utci(tr_key: str):
    """Closure returning a UTCI compute (°C) that reads mean radiant
    temperature from the ``tr_key`` trace, elementwise per member. ``'2t'``
    gives the shaded index (tr = air temperature); a future mrt param gives
    the full radiant index. Bröde (2012) polynomial via thermofeel.

    Wind clamps to the polynomial's [0.5, 17] m/s range. Air temperature and
    vapour pressure beyond the fit range plus a smooth-overshoot margin are
    refused (-> None) rather than extrapolated. Missing members (None) and
    refused members both surface as None through the single non-finite check.
    """
    def compute(values: dict[str, list[float | None]]) -> list[float | None]:
        tdb = np.array(values["2t"], dtype=float)     # °C; None -> nan
        rh = np.array(values["2r"], dtype=float)      # %
        wind = np.array(values["10si"], dtype=float)  # m/s
        tr = np.array(values[tr_key], dtype=float)    # °C (== tdb when shaded)
        with np.errstate(all="ignore"):
            va = np.clip(wind, *_UTCI_WIND_CLAMP)
            ehpa = thermofeel.calculate_saturation_vapour_pressure(tdb + 273.15) * rh / 100.0
            utci = thermofeel.calculate_utci(
                t2_k=tdb + 273.15, va=va, mrt=tr + 273.15, ehPa=ehpa,
            ) - 273.15
            refuse = (
                (tdb < _UTCI_TDB_ACCEPT[0]) | (tdb > _UTCI_TDB_ACCEPT[1])
                | (ehpa > _UTCI_VP_ACCEPT_MAX)
            )
            utci = np.where(refuse, np.nan, utci)
        return [float(x) if np.isfinite(x) else None for x in utci]
    return compute


# Recipes keyed by output param. Each output maps to a list of variants;
# ``_match_recipe`` picks the first whose deps are all native to a given
# model, so a model that partitions a quantity differently is a pure append.
RECIPES: dict[str, list[Recipe]] = {
    "2d":    [Recipe(deps=["2t", "2r"],           compute=_bolton_2d)],
    # Inverse of 2d, for sources that publish dewpoint but not RH — the
    # humidity input the heat-index recipe needs. 2d<->2r is a cycle
    # (like 10si<->10u/10v), resolved by the in-progress guard.
    "2r":    [Recipe(deps=["2t", "2d"],           compute=_rh_from_t_td)],
    "10si": [Recipe(deps=["10u", "10v"],          compute=_wind_speed("10u", "10v"))],
    # Inverse, for sources that publish speed + direction (Met Office):
    # components from 10si + 10wdir so the u/v-consuming wind-rose works.
    "10u":  [Recipe(deps=["10si", "10wdir"],      compute=_10u_from_speed_dir)],
    "10v":  [Recipe(deps=["10si", "10wdir"],      compute=_10v_from_speed_dir)],
    # Lu & Romps (2022) extended heat index from 2m temperature + RH.
    "heatx": [Recipe(deps=["2t", "2r"],           compute=_heat_index_lu)],
    # Shaded UTCI (tr = air temperature) from temperature, humidity, wind.
    "utci_shade": [Recipe(deps=["2t", "2r", "10si"], compute=_utci("2t"))],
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
    # CMC GDPS (fc) publishes native 2d while GEPS (pf) publishes 2r
    # instead, so the fc bucket resolves 2d as direct and the pf bucket
    # resolves it via the bolton recipe. Routing at the (run, mt) grain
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
                    if inspect.isawaitable(derived_values):
                        derived_values = await derived_values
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
