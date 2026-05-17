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
from dataclasses import dataclass
from datetime import datetime
from math import log
from typing import Callable

from ecmwf_charts.offices import native_params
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


def _sum_tp(values: dict[str, list[float | None]]) -> list[float | None]:
    """Total precipitation = rain + snow + graupel (all mm), elementwise.
    Definitional sum for AROME, which publishes the components separately
    instead of a combined tp field."""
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


RECIPES: dict[str, Recipe] = {
    "2d":  Recipe(deps=["2t", "2r"],                compute=_bolton_2d),
    "tcc": Recipe(deps=["lcc", "mcc", "hcc"],       compute=_random_overlap_tcc),
    "tp":  Recipe(deps=["tirf", "tsnowp", "tgrp"],  compute=_sum_tp),
}


def servable_params(model: str) -> set[str]:
    """What the reader can serve for this model: native params plus any
    derivable from them via RECIPES. Used by the reader to build per-run
    expected sets; the SSE init event surfaces this so the chart knows
    which models contribute to which charts.

    Raises like ``native_params`` if no office handles the model."""
    natives = native_params(model)
    derivable = {
        p for p, recipe in RECIPES.items()
        if set(recipe.deps).issubset(natives)
    }
    return natives | derivable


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
    # Per-run routing: (direct_set, derived_set). Computed per run because
    # native_params differs across models (AROME 2d is derived, AIFS 2d is
    # direct), so the same request resolves differently per run.
    routing: dict[str, tuple[set[str], set[str]]] = {}
    inner_fetch: set[str] = set()
    for run in runs:
        natives = native_params(run.model)
        direct = {p for p in params if p in natives}
        derived = {
            p for p in params
            if p not in natives
            and p in RECIPES
            and set(RECIPES[p].deps).issubset(natives)
        }
        routing[run.id] = (direct, derived)
        inner_fetch |= direct
        for p in derived:
            inner_fetch |= set(RECIPES[p].deps)

    inner = await inner_stream(
        sorted(inner_fetch), lat, lon, runs,
        since=since, until=until,
    )

    # Rewrite expected per-run params to reflect the client's request,
    # filtered to what each run can actually serve (direct or derived).
    new_expected: dict[str, RunExpected] = {}
    for run_id, re in inner.expected.items():
        direct, derived = routing.get(run_id, (set(), set()))
        servable_here = sorted(direct | derived)
        new_expected[run_id] = RunExpected(
            model=re.model,
            init_time=re.init_time,
            valid_times=re.valid_times,
            member_types=re.member_types,
            params=servable_here,
        )

    # Units track the client-facing param set (not inner's dep set).
    from ecmwf_charts.reader import PARAM_UNITS
    units = {p: PARAM_UNITS.get(p, "") for p in params}

    async def _points():
        # Buffer per (run_id, vt, mt) -> {param: per-member values}. Holds
        # native StepResult values until a recipe's deps are all present,
        # then emits the derived StepResult. Native passes through eagerly.
        buf: dict[tuple[str, str, str], dict[str, list]] = {}
        async for sr in inner.points:
            key = (sr.run_id, sr.valid_time, sr.member_type)
            direct, derived = routing.get(sr.run_id, (set(), set()))

            if sr.param in direct:
                yield sr

            buf.setdefault(key, {})[sr.param] = sr.values

            for derived_p in derived:
                if derived_p in buf[key]:
                    continue  # already emitted at this key
                recipe = RECIPES[derived_p]
                if all(d in buf[key] for d in recipe.deps):
                    dep_values = {d: buf[key][d] for d in recipe.deps}
                    derived_values = recipe.compute(dep_values)
                    buf[key][derived_p] = derived_values  # mark emitted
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
        units=units,
        expected=new_expected,
        points=_points(),
        _stop_event=inner._stop_event,
    )
