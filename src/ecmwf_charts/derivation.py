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
import pandas as pd
import pvlib
import thermofeel

from ecmwf_charts._heatx_worker import heat_index_lu_one
from ecmwf_charts.albedo import surface_albedo
from ecmwf_charts.offices import expected_for_run, stored_params
from ecmwf_charts.reader import RunExpected, StepResult, StreamFn, StreamResult
from ecmwf_charts.store import Run


# One (run, mt) bucket's data: param -> {valid_time: per-member values, or
# None for a slot not yet filled}. The engine pre-seeds every closure param at
# every expected vt to None, so a recipe's compute sees the whole grid and
# gates on its own output slots.
Slice = dict[str, dict[str, list[float | None] | None]]


@dataclass(frozen=True)
class PointContext:
    """The request's geographic point, handed to every recipe's compute. Most
    recipes ignore it; the ones that need to place the sun (cossza) read the
    lat/lon off it. Uniform so the engine has a single compute call, no flag."""
    lat: float
    lon: float


@dataclass(frozen=True)
class Recipe:
    deps: list[str]
    # compute reads the whole slice (its deps AND its own output param) plus the
    # request PointContext, and returns {vt: per-member values} for the vts it
    # newly computed -- it skips any output slot already filled, so each slot is
    # computed once. It may be synchronous (the pure-physics recipes) or a
    # coroutine (the heat index, which offloads to a process pool); the engine
    # awaits it if awaitable.
    compute: Callable[[Slice, PointContext], dict[str, list[float | None]] | Awaitable[dict[str, list[float | None]]]]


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
# polynomial has an accepted convention for. The tr-tdb bound only bites the
# full radiant index (tr = mrt, which can sit far from air temp); the shaded
# index has tr == tdb so its difference is always 0, safely inside the bound.
_UTCI_TDB_ACCEPT = (-55.0, 55.0)   # °C   (fit -50..50, +5 margin)
_UTCI_VP_ACCEPT_MAX = 55.0         # hPa  (fit ≤50, +5 margin)
_UTCI_DMRT_ACCEPT = (-40.0, 80.0)  # °C   tr-tdb (fit -30..70, +10 margin)
_UTCI_WIND_CLAMP = (0.5, 17.0)     # m/s


def _utci(tr_key: str):
    """Closure returning a UTCI compute (°C) that reads mean radiant
    temperature from the ``tr_key`` trace, elementwise per member. ``'2t'``
    gives the shaded index (tr = air temperature); ``'mrt'`` gives the full
    radiant index. Bröde (2012) polynomial via thermofeel.

    Wind clamps to the polynomial's [0.5, 17] m/s range. Air temperature,
    vapour pressure, and (for the radiant index) the tr-tdb difference beyond
    the fit range plus a smooth-overshoot margin are refused (-> None) rather
    than extrapolated. Missing members (None) and refused members both surface
    as None through the single non-finite check.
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
                | ((tr - tdb) < _UTCI_DMRT_ACCEPT[0])
                | ((tr - tdb) > _UTCI_DMRT_ACCEPT[1])
            )
            utci = np.where(refuse, np.nan, utci)
        return [float(x) if np.isfinite(x) else None for x in utci]
    return compute


# Longwave surface emissivity for the net-LW reconstruction. Land/vegetation/
# water sit in a narrow 0.95-0.98 band, and the emission and reflected-sky
# terms partly cancel (∂LW↑/∂ε = σTs⁴ − LW↓), so MRT moves ~0.2 K per 0.02
# error -- a land-cover emissivity map isn't worth the dependency. Only needed
# where net LW is reconstructed (MOGREPS/AIFS); ECMWF carries net LW itself (as
# an accumulation, deaccumulated to flux), so it needs no skin reconstruction.
_SURFACE_EMISSIVITY = 0.96
_SIGMA = 5.670374419e-8            # Stefan-Boltzmann, W m-2 K-4


def _str_from_skin(values: dict[str, list[float | None]]) -> list[float | None]:
    """Net longwave flux str (W/m², downward-positive) reconstructed from the
    downwelling longwave and the skin temperature, for models that don't publish
    it natively (MOGREPS/AIFS): str = strd − LW↑, with the upwelling a grey-body
    emission plus reflected sky, εσTs⁴ + (1−ε)·strd, ε=0.96, Ts the skin (°C).
    Per member; missing members surface as None through the non-finite check."""
    strd = np.array(values["strd"], dtype=float)
    skt = np.array(values["skt"], dtype=float)      # °C
    with np.errstate(all="ignore"):
        lwup = _SURFACE_EMISSIVITY * _SIGMA * (skt + 273.15) ** 4 + (1 - _SURFACE_EMISSIVITY) * strd
        net = strd - lwup
    return [float(x) if np.isfinite(x) else None for x in net]


def _mrt(values: dict[str, list[float | None]]) -> list[float | None]:
    """Mean radiant temperature (°C) from surface radiation and the solar zenith
    cosine, via thermofeel's Di Napoli (2020) MRT. Radiant inputs (all W/m²):
    ssrd = global horizontal, fdir = horizontal direct beam, ssr = net shortwave,
    strd = downwelling longwave, str = net longwave (thermofeel's strr). Per
    member.

    The beam normal to the sun, dsrp = fdir / cossza, is thermofeel's helper
    (left as fdir near the horizon where the division blows up). Net longwave
    arrives ready as a dep -- reconstructed from the skin or deaccumulated from
    native accumulated net LW, per model. Missing members (None) surface as None
    through the single non-finite check.
    """
    ssrd = np.array(values["ssrd"], dtype=float)
    fdir = np.array(values["fdir"], dtype=float)
    ssr = np.array(values["ssr"], dtype=float)
    strd = np.array(values["strd"], dtype=float)
    strr = np.array(values["str"], dtype=float)
    cossza = np.array(values["cossza"], dtype=float)
    with np.errstate(all="ignore"):
        dsrp = thermofeel.approximate_dsrp(fdir, cossza)
        mrt = thermofeel.calculate_mean_radiant_temperature(
            ssrd=ssrd, ssr=ssr, dsrp=dsrp, strd=strd, fdir=fdir, strr=strr, cossza=cossza,
        ) - 273.15
    return [float(x) if np.isfinite(x) else None for x in mrt]


def _divide_by(hours: float):
    """Point op: a fixed-window precip accumulation (mm) to its mean rate
    (mm/h) -- accumulation / window. The window length is baked in; the single
    dep is whichever ``tp~Nh`` window this variant consumes. Per-member."""
    def compute(values: dict[str, list[float | None]]) -> list[float | None]:
        (members,) = values.values()
        return [None if x is None else x / hours for x in members]
    return compute


def _subtract_from(minuend: str, subtrahend: str):
    """Point op: subtrahend subtracted from minuend (mm).
    Per-member; None on either side yields None."""
    def compute(values: dict[str, list[float | None]]) -> list[float | None]:
        a, b = values[minuend], values[subtrahend]
        return [None if (x is None or y is None) else x - y for x, y in zip(a, b)]
    return compute


def _sum_of(*keys: str):
    """Point op: the sum of several accumulations (mm). Per-member; None on
    any side yields None."""
    def compute(values: dict[str, list[float | None]]) -> list[float | None]:
        cols = [values[k] for k in keys]
        out: list[float | None] = []
        for row in zip(*cols):
            out.append(None if any(v is None for v in row) else sum(row))
        return out
    return compute


def _snow_depth_rate(values: dict[str, list[float | None]]) -> list[float | None]:
    """Point op: snowfall water-equivalent rate (mm h-1 = kg m-2 h-1) to
    snowfall depth rate (cm h-1), via the Hedstrom-Pomeroy (1998) fresh-snow
    density rho = 67.92 + 51.25 e^(T/2.59) kg m-3. Dividing kg m-2 h-1 by
    density lands in m h-1, so the factor 100 is m -> cm."""
    out: list[float | None] = []
    for swe_rate, t in zip(values["avg_sfwerate"], values["2t"]):
        if swe_rate is None or t is None:
            out.append(None)
            continue
        out.append(100.0 * swe_rate / (67.92 + 51.25 * math.exp(t / 2.59)))
    return out


def _snowpack_depth(values: dict[str, list[float | None]]) -> list[float | None]:
    """Point op: snowpack water equivalent (mm = kg m-2) and density (kg m-3)
    to snowpack depth (cm). Dividing kg m-2 by density lands in m, so the
    factor 100 is m -> cm. Zero water equivalent is zero depth whatever the
    density says (models publish rho = 0 over bare ground)."""
    out: list[float | None] = []
    for sdwe, sden in zip(values["sdwe"], values["sden"]):
        if sdwe is None:
            out.append(None)
        elif sdwe == 0.0:
            out.append(0.0)
        elif sden is None or sden <= 0.0:
            out.append(None)
        else:
            out.append(100.0 * sdwe / sden)
    return out


def _snowpack_water(values: dict[str, list[float | None]]) -> list[float | None]:
    """Point op: snowpack depth (cm) and density (kg m-3) to snowpack water
    equivalent (mm = kg m-2). Multiplying depth in cm by density lands in
    0.01 kg m-2, so the factor 100 is cm -> m. Zero depth is zero water
    whatever the density says (models publish rho = 0 over bare ground)."""
    out: list[float | None] = []
    for sd, sden in zip(values["sd"], values["sden"]):
        if sd is None:
            out.append(None)
        elif sd == 0.0:
            out.append(0.0)
        elif sden is None or sden <= 0.0:
            out.append(None)
        else:
            out.append(sd * sden / 100.0)
    return out


def _snowpack_density(values: dict[str, list[float | None]]) -> list[float | None]:
    """Point op: snowpack water equivalent (mm = kg m-2) and depth (cm) to
    snowpack density (kg m-3). Dividing kg m-2 by depth in cm lands one
    hundredth of kg m-3, so the factor 100 is cm -> m. A pack without depth
    has no meaningful density."""
    out: list[float | None] = []
    for sdwe, sd in zip(values["sdwe"], values["sd"]):
        if sdwe is None or sd is None:
            out.append(None)
        elif sd <= 0.0:
            out.append(None)
        else:
            out.append(100.0 * sdwe / sd)
    return out


def _ptype_variant(*, graupel: bool, hail: bool) -> Recipe:
    """Precipitation type (WMO code table 4.201) from the step-mean rate
    shares and 2m temperature: 1 rain, 5 snow, 6 wet snow, 7 rain/snow
    mixture, 9 graupel, 10 hail, 12 freezing drizzle, 0 no precipitation."""
    deps = ["2t", "avg_tprate", "avg_arainrate"]
    if graupel:
        deps.append("avg_gprate")
    if hail:
        deps.append("avg_hailwerate")

    def compute(values: dict[str, list[float | None]]) -> list[float | None]:
        out: list[float | None] = []
        for i, (t, tot, rain) in enumerate(
            zip(values["2t"], values["avg_tprate"], values["avg_arainrate"])):
            if tot is not None and tot <= 0:
                out.append(0)
                continue
            if t is None or tot is None or rain is None:
                out.append(None)
                continue
            if hail and values["avg_hailwerate"][i] is not None \
                    and values["avg_hailwerate"][i] / tot >= 0.5:
                out.append(10)
                continue
            if graupel and values["avg_gprate"][i] is not None \
                    and values["avg_gprate"][i] / tot >= 0.5:
                out.append(9)
                continue
            rf = min(max(rain / tot, 0.0), 1.0)
            if t > 0:
                out.append(1 if rf > 0.8 else 7 if rf > 0.2 else 6 if rf > 0.01 else 5)
            else:
                out.append(5 if rf < 0.5 else 12)
        return out

    unless = (["avg_gprate"] if not graupel else []) + (["avg_hailwerate"] if not hail else [])
    return pointwise("ptype", deps, compute, unless=unless)


def _deaccumulate(out_key: str, src_key: str, *, per_second: bool, decreasing: bool = False):
    """Build a series recipe turning an accumulated-since-init field into its
    mean rate over each step: (src(vt) - src(prev)) / Δt, placed at vt. Reads
    the previous vt off the slice, so it needs both endpoints present and skips
    the first vt (no predecessor). Self-gates on its own output slots. ``prev``
    advances across every vt in the grid, so a missing middle step leaves the
    straddling pairs uncomputed rather than pairing non-adjacent steps.

    ``per_second`` divides Δt in seconds (accumulated energy J/m² -> flux W/m²);
    otherwise in hours (accumulated precip mm -> rate mm/h). ``ctx`` is unused --
    deaccumulation is point-agnostic. Quantization changes between steps can
    make an accumulation step slightly against its own direction, turning the
    difference into an out-of-sign rate; rates clamp to the accumulation's
    direction, ceiling at zero when ``decreasing`` (net longwave, whose
    accumulator only ever grows more negative)."""
    def compute(slice: "Slice", ctx: PointContext) -> dict[str, list[float | None]]:
        out, src = slice[out_key], slice[src_key]
        produced: dict[str, list[float | None]] = {}
        prev: str | None = None
        for vt in src:
            if (prev is not None and out[vt] is None
                    and src[vt] is not None and src[prev] is not None):
                secs = (datetime.fromisoformat(vt) - datetime.fromisoformat(prev)).total_seconds()
                dt = secs if per_second else secs / 3600.0
                produced[vt] = [
                    None if (a is None or b is None)
                    else min((b - a) / dt, 0.0) if decreasing else max((b - a) / dt, 0.0)
                    for a, b in zip(src[prev], src[vt])
                ]
            prev = vt
        return produced
    return compute


def _accumulate(out_key: str, src_key: str):
    """Build a series recipe integrating a rate series into its accumulation:
    each interval adds the rate at its end vt times the interval's hours, from
    a zero baseline at the first vt -- the exact inverse of ``_deaccumulate``
    for rates it produced. Reads the previous vt off the output grid, so a
    missing rate leaves the total uncomputed from that interval onward.
    ``ctx`` is unused -- accumulation is point-agnostic."""
    def compute(slice: "Slice", ctx: PointContext) -> dict[str, list[float | None]]:
        out, src = slice[out_key], slice[src_key]
        produced: dict[str, list[float | None]] = {}
        totals: list[float | None] | None = None
        dead = False
        prev: str | None = None
        for vt in out:
            if out[vt] is not None:
                prev = vt
                continue
            if prev is None:
                width = next((len(r) for r in src.values() if r is not None), 0)
                if width:
                    totals = [0.0] * width
                    produced[vt] = totals
            elif not dead:
                row = src.get(vt)
                if row is None:
                    dead = True
                else:
                    if totals is None:
                        totals = [0.0] * len(row)
                    secs = (datetime.fromisoformat(vt) - datetime.fromisoformat(prev)).total_seconds()
                    hours = secs / 3600.0
                    totals = [
                        None if (t is None or r is None) else t + r * hours
                        for t, r in zip(totals, row)
                    ]
                    produced[vt] = totals
            prev = vt
        return produced
    return compute



def _fdir_erbs(slice: "Slice", ctx: PointContext) -> dict[str, list[float | None]]:
    """Horizontal direct-beam shortwave (fdir, W/m²) from global horizontal
    (ssrd) and the solar zenith cosine, for models that don't publish fdir
    natively (ECMWF opendata strips it). Delegates the Erbs (1982) clearness-
    index decomposition to pvlib, which returns the diffuse horizontal; the
    direct beam on the horizontal is the remainder, fdir = ssrd − dhi. pvlib
    clamps the diffuse fraction to 1 near the horizon (its max_zenith), so fdir
    -> 0 as the sun sets. Per member; self-gates; needs ssrd + cossza at the vt.

    Erbs beat DISC/DIRINT/Boland on our data (validated against MOGREPS native
    fdir); DNI-based models amplify the low-sun tail through thermofeel's
    dsrp = fdir/cossza, which the horizontal-space Erbs split avoids."""
    ssrd, cz, out = slice["ssrd"], slice["cossza"], slice["fdir"]
    produced: dict[str, list[float | None]] = {}
    for vt in out:
        if out[vt] is not None or ssrd[vt] is None or cz[vt] is None:
            continue
        doy = datetime.fromisoformat(vt).timetuple().tm_yday
        ghi = np.array([np.nan if g is None else g for g in ssrd[vt]], dtype=float)
        czv = np.array([np.nan if c is None else c for c in cz[vt]], dtype=float)
        zenith = np.degrees(np.arccos(np.clip(czv, 0.0, 1.0)))
        with np.errstate(all="ignore"):
            dhi = np.asarray(pvlib.irradiance.erbs(ghi, zenith, doy)["dhi"], dtype=float)
            fdir = ghi - dhi
        produced[vt] = [float(f) if np.isfinite(f) else None for f in fdir]
    return produced


def _solar_cos_zenith(valid_time: str, lat: float, lon: float) -> float:
    """Cosine of the solar zenith angle at ``(lat, lon)`` and ``valid_time``,
    via pvlib's NREL solar-position algorithm. ``valid_time`` is the naive-UTC
    ISO string the stream carries, localized to UTC for the ephemeris. The sun
    below the horizon gives a negative cosine, clipped to 0 -- the MRT model
    takes no negative solar load."""
    ts = pd.DatetimeIndex([valid_time], tz="UTC")
    zenith = float(pvlib.solarposition.get_solarposition(ts, lat, lon)["zenith"].iloc[0])
    return max(0.0, math.cos(math.radians(zenith)))


def _cossza(slice: "Slice", ctx: PointContext) -> dict[str, list[float | None]]:
    """Cosine of the solar zenith angle at each still-empty vt, from the request
    point (``ctx``) and the vt's own timestamp -- the one recipe that reads the
    point. The value is pure geometry and member-invariant, but it borrows the
    ensemble's member width off whatever sibling has already landed at the vt,
    so it is stored at the same cardinality as every other param instead of as
    a length-1 special case downstream code would have to special-case. deps=[]:
    it depends on no forecast data, so it fires as soon as any sibling lands (a
    vt with nothing yet has no width to size to, so it waits). Self-gates on its
    own slots."""
    out = slice["cossza"]
    produced: dict[str, list[float | None]] = {}
    for vt in out:
        if out[vt] is not None:
            continue
        sibling = next(
            (slice[p][vt] for p in slice
             if p != "cossza" and slice[p][vt] is not None),
            None,
        )
        if sibling is None:
            continue
        produced[vt] = [_solar_cos_zenith(vt, ctx.lat, ctx.lon)] * len(sibling)
    return produced


def _mean_cos_zenith(begin: str, end: str, lat: float, lon: float) -> float:
    """Mean cosine of the solar zenith over [begin, end] (naive-UTC ISO), the
    interval a deaccumulated step-mean flux covers. pvlib has no integrated form,
    so sub-sample every 10 minutes and mean the clipped cosines -- the discrete
    analogue of ERA5-HEAT's time-integral. A zero-length interval collapses to
    the instantaneous value; a fully-dark interval is 0."""
    grid = pd.date_range(begin, end, freq="10min", tz="UTC")
    zenith = pvlib.solarposition.get_solarposition(grid, lat, lon)["zenith"].to_numpy()
    return float(np.clip(np.cos(np.radians(zenith)), 0.0, None).mean())


def _cossza_interval_mean(slice: "Slice", ctx: PointContext) -> dict[str, list[float | None]]:
    """Cosine solar zenith as the mean over each step [prev, vt], for models
    whose radiation is a step-mean (deaccumulated from an accumulation). A series
    recipe mirroring the deaccumulator: it reads the previous vt off the grid so
    it spans the identical interval as the flux -- keeping dsrp = fdir/cossza
    consistent and taming the sunset over-amplification instantaneous cossza
    caused. Skips the first vt (no predecessor, and no step-mean flux to pair
    with there anyway) and borrows a sibling's member width like the
    instantaneous variant. Gated on ssrd_acc, so it runs only where the flux it
    pairs with is itself a step-mean."""
    out = slice["cossza"]
    produced: dict[str, list[float | None]] = {}
    prev: str | None = None
    for vt in out:
        if prev is not None and out[vt] is None:
            sibling = next(
                (slice[p][vt] for p in slice
                 if p != "cossza" and slice[p][vt] is not None),
                None,
            )
            if sibling is not None:
                produced[vt] = [_mean_cos_zenith(prev, vt, ctx.lat, ctx.lon)] * len(sibling)
        prev = vt
    return produced


def _albedo(slice: "Slice", ctx: PointContext) -> dict[str, list[float | None]]:
    """Climatological surface albedo at each still-empty vt, from the request
    point (ctx) and the vt's calendar month -- like cossza, a point+time lookup
    (the vendored ERA5 climatology via ``surface_albedo``) that borrows a
    sibling's member width. deps=[]: needs no forecast data, fires as soon as any
    sibling lands. Feeds net shortwave (ssr = ssrd*(1-albedo)) where a model
    publishes global-horizontal shortwave but no net (AIFS)."""
    out = slice["albedo"]
    produced: dict[str, list[float | None]] = {}
    for vt in out:
        if out[vt] is not None:
            continue
        sibling = next(
            (slice[p][vt] for p in slice
             if p != "albedo" and slice[p][vt] is not None),
            None,
        )
        if sibling is None:
            continue
        a = surface_albedo(ctx.lat, ctx.lon, datetime.fromisoformat(vt).month)
        produced[vt] = [a] * len(sibling)
    return produced


def _ssr_from_albedo(values: dict[str, list[float | None]]) -> list[float | None]:
    """Net surface shortwave (W/m²) as ssrd*(1 - albedo), for models that publish
    global-horizontal shortwave but no net (AIFS): the reflected-away fraction is
    the climatological surface albedo. Per member; None propagates."""
    ssrd = values["ssrd"]
    alb = values["albedo"]
    return [None if (g is None or a is None) else g * (1 - a) for g, a in zip(ssrd, alb)]


def pointwise(output: str, deps: list[str], fn, *, unless: list[str] = ()) -> Recipe:
    """Build a Recipe from a single-point physics fn (``{dep: [members]} ->
    [members]``). The wrapper reads the whole slice and applies ``fn`` at every
    vt where the ``output`` slot is still empty and all deps are present --
    self-gating, so each vt is computed once no matter how often the engine
    re-runs it. Returns ``{vt: [members]}`` for the vts it newly computed. The
    engine's ``ctx`` is unused -- point ops don't need geometry. ``unless``
    names keys whose mere presence in the slice silences this variant, where a
    finer variant owns those buckets."""
    def compute(slice: Slice, ctx: PointContext) -> dict[str, list[float | None]]:
        if any(k in slice for k in unless):
            return {}
        out = slice[output]
        return {
            vt: fn({d: slice[d][vt] for d in deps})
            for vt in out
            if out[vt] is None and all(slice[d][vt] is not None for d in deps)
        }
    return Recipe(deps=deps, compute=compute)


def pointwise_async(output: str, deps: list[str], afn) -> Recipe:
    """Async ``pointwise``: ``afn`` returns an awaitable per point (the heat
    index fans members across the process pool). Gathers over the empty-and-
    ready vts, so the pool work happens once per vt and only for new slots. The
    engine's ``ctx`` is unused -- point ops don't need geometry."""
    async def compute(slice: Slice, ctx: PointContext) -> dict[str, list[float | None]]:
        out = slice[output]
        todo = [
            vt for vt in out
            if out[vt] is None and all(slice[d][vt] is not None for d in deps)
        ]
        results = await asyncio.gather(*(
            afn({d: slice[d][vt] for d in deps}) for vt in todo
        ))
        return dict(zip(todo, results))
    return Recipe(deps=deps, compute=compute)


def _tcc_from_layers(values: dict[str, list[float | None]]) -> list[float | None]:
    """Total cloud cover (%) from low/mid/high cloud layers (lcc, mcc, hcc).
    Probability of cloud in at least one of the three layers: each layer's
    clear fraction is (1 - cc/100); the product gives the all-clear
    probability.  Per-member elementwise."""
    lccs = values["lcc"]
    mccs = values["mcc"]
    hccs = values["hcc"]
    out: list[float | None] = []
    for l, m, h in zip(lccs, mccs, hccs):
        if l is None or m is None or h is None:
            out.append(None)
            continue
        out.append(100.0 * (1.0 - (1.0 - l / 100.0) * (1.0 - m / 100.0) * (1.0 - h / 100.0)))
    return out


# Recipes keyed by output param. Each output maps to a list of variants; the
# emit loop fires the first whose deps are present at a vt, so a model that
# partitions a quantity differently is a pure append.
RECIPES: dict[str, list[Recipe]] = {
    "tcc":   [pointwise("tcc", ["lcc", "mcc", "hcc"], _tcc_from_layers)],
    "2d":    [pointwise("2d", ["2t", "2r"], _bolton_2d)],
    # Inverse of 2d, for sources that publish dewpoint but not RH — the
    # humidity input the heat-index recipe needs. 2d<->2r is a cycle
    # (like 10si<->10u/10v); it stays inert without a native breaker.
    "2r":    [pointwise("2r", ["2t", "2d"], _rh_from_t_td)],
    "10si": [pointwise("10si", ["10u", "10v"], _wind_speed("10u", "10v"))],
    # Inverse, for sources that publish speed + direction (Met Office):
    # components from 10si + 10wdir so the u/v-consuming wind-rose works.
    "10u":  [pointwise("10u", ["10si", "10wdir"], _10u_from_speed_dir)],
    "10v":  [pointwise("10v", ["10si", "10wdir"], _10v_from_speed_dir)],
    # Lu & Romps (2022) extended heat index from 2m temperature + RH.
    "heatx": [pointwise_async("heatx", ["2t", "2r"], _heat_index_lu)],
    # Shaded UTCI (tr = air temperature) from temperature, humidity, wind.
    "utci_shade": [pointwise("utci_shade", ["2t", "2r", "10si"], _utci("2t"))],
    # Solar geometry. Two variants for the two radiation temporalities: models
    # whose radiation is a step-mean (deaccumulated -- gated on ssrd_acc) pair it
    # with the interval-mean cosine over the same step, so dsrp = fdir/cossza
    # stays consistent through sunset; everyone else (MOGREPS, instantaneous
    # flux) uses the instantaneous cosine. Ordered so the interval-mean wins
    # where both are servable. Both are deps-free of forecast data (the gate dep
    # aside) and size to a sibling's member width.
    "cossza": [
        Recipe(deps=["ssrd_acc"], compute=_cossza_interval_mean),
        Recipe(deps=[], compute=_cossza),
    ],
    # Surface radiation fluxes (W/m²). Native (instantaneous) for MOGREPS; for
    # ECMWF, deaccumulated from the since-init accumulated energy (*_acc, J/m²)
    # over each step by the shared builder, per_second (J/m² -> W/m²).
    "ssrd": [Recipe(deps=["ssrd_acc"], compute=_deaccumulate("ssrd", "ssrd_acc", per_second=True))],
    # Net shortwave: deaccumulated from native accumulated net SW (ECMWF), else
    # ssrd*(1-albedo) from the surface-albedo climatology (AIFS, which publishes
    # no net SW). The two are made per-bucket exclusive the same way str's are --
    # the albedo path is gated on skt, the skin-reconstruction signal AIFS
    # carries and the net-SW-native models (IFS) don't -- so exactly one variant
    # is ever servable per model, and the estimate can't race the native value.
    # (The estimate itself needs only ssrd + albedo; skt is the gate.)
    "ssr":  [
        Recipe(deps=["ssr_acc"], compute=_deaccumulate("ssr", "ssr_acc", per_second=True)),
        pointwise("ssr", ["ssrd", "albedo", "skt"], _ssr_from_albedo),
    ],
    "strd": [Recipe(deps=["strd_acc"], compute=_deaccumulate("strd", "strd_acc", per_second=True))],
    # Climatological surface albedo -- deps=[], sizes off a sibling like cossza;
    # only reached (and computed) where the ssr albedo-variant needs it (AIFS).
    "albedo": [Recipe(deps=[], compute=_albedo)],
    # Net longwave (W/m²): reconstructed from the skin where a model doesn't
    # publish it (MOGREPS/AIFS), else deaccumulated from native accumulated net
    # LW (ECMWF). Disjoint deps per model, so only one variant is ever servable.
    "str": [
        pointwise("str", ["strd", "skt"], _str_from_skin),
        Recipe(deps=["str_acc"], compute=_deaccumulate("str", "str_acc", per_second=True, decreasing=True)),
    ],
    # Horizontal direct-beam shortwave: native for MOGREPS; Erbs decomposition
    # from ssrd + cossza where the feed strips it (ECMWF opendata). Native wins
    # in resolve, so this variant only fires for ECMWF.
    "fdir": [Recipe(deps=["ssrd", "cossza"], compute=_fdir_erbs)],
    # Mean radiant temperature: the full-sun body temperature from surface
    # radiation + net longwave + cossza. A chain intermediate feeding full UTCI
    # -- no FE tab of its own, like 2r. One recipe, no model branch: the net-LW
    # and direct-beam differences are absorbed by the str/fdir nodes below it.
    "mrt": [pointwise("mrt", ["ssrd", "ssr", "strd", "fdir", "str", "cossza"], _mrt)],
    # Full UTCI (tr = mrt): the shaded index plus the solar radiant load.
    "utci": [pointwise("utci", ["2t", "2r", "10si", "mrt"], _utci("mrt"))],
    # Mean precip rate (mm/h). Met Office publishes fixed-window accumulations,
    # so the rate is a point ÷N per window; exactly one window exists per step,
    # so one ÷N variant fires per vt. Cumulative-since-init models (IFS/AIFS/
    # GEM) instead deaccumulate adjacent steps (mm, per_hour). Only one path is
    # servable per model -- windows vs cumulative tp are never both native.
    "avg_tprate": [
        pointwise("avg_tprate", ["tp~1h"], _divide_by(1)),
        pointwise("avg_tprate", ["tp~3h"], _divide_by(3)),
        pointwise("avg_tprate", ["tp~6h"], _divide_by(6)),
        Recipe(deps=["tp"], compute=_deaccumulate("avg_tprate", "tp", per_second=False)),
    ],
    # arain = WMO "Liquid precipitation (rainfall)": tp minus sfwe.
    "sfwe": [
        pointwise("sfwe", ["lsfwe", "csfwe"], _sum_of("lsfwe", "csfwe")),
        pointwise("sfwe", ["lsfwe"], _sum_of("lsfwe"), unless=["csfwe"]),
    ],
    "arain": [
        pointwise("arain", ["lsr", "cr"], _sum_of("lsr", "cr")),
        pointwise("arain", ["lsr"], _sum_of("lsr"), unless=["cr"]),
        pointwise("arain", ["tp", "sfwe"], _subtract_from("tp", "sfwe"), unless=["lsr"]),
    ],
    "cp": [
        pointwise("cp", ["cr", "csfwe"], _sum_of("cr", "csfwe")),
    ],
    "lsp": [
        pointwise("lsp", ["lsr", "lsfwe", "gp", "hailwe"], _sum_of("lsr", "lsfwe", "gp", "hailwe")),
        pointwise("lsp", ["lsr", "lsfwe", "gp"], _sum_of("lsr", "lsfwe", "gp"), unless=["hailwe"]),
        pointwise("lsp", ["tp", "cp"], _subtract_from("tp", "cp"), unless=["lsr"]),
    ],
    "tp": [
        pointwise("tp", ["arain", "sfwe", "gp", "hailwe"], _sum_of("arain", "sfwe", "gp", "hailwe")),
        pointwise("tp", ["arain", "sfwe", "gp"], _sum_of("arain", "sfwe", "gp"), unless=["hailwe"]),
        pointwise("tp", ["arain", "sfwe", "fp", "ip"], _sum_of("arain", "sfwe", "fp", "ip")),
        pointwise("tp", ["arain", "sfwe"], _sum_of("arain", "sfwe"), unless=["gp", "hailwe", "fp", "ip"]),
    ],
    "avg_sfrate": [
        pointwise("avg_sfrate", ["avg_sfwerate", "2t"], _snow_depth_rate),
    ],
    "sf": [
        Recipe(deps=["avg_sfrate"], compute=_accumulate("sf", "avg_sfrate")),
    ],
    "sd": [
        pointwise("sd", ["sdwe", "sden"], _snowpack_depth),
    ],
    "sdwe": [
        pointwise("sdwe", ["sd", "sden"], _snowpack_water),
    ],
    "sden": [
        pointwise("sden", ["sdwe", "sd"], _snowpack_density),
    ],
    "ptype": [
        _ptype_variant(graupel=True, hail=True),
        _ptype_variant(graupel=True, hail=False),
        _ptype_variant(graupel=False, hail=False),
    ],
}


for _accum in ("lsp", "cp", "arain", "sfwe", "lsr", "cr", "lsfwe", "csfwe", "gp", "hailwe", "fp", "ip"):
    _avg = f"avg_{_accum}rate"
    RECIPES[_avg] = [Recipe(deps=[_accum], compute=_deaccumulate(_avg, _accum, per_second=False))]


def servable_params(model: str, member_type: str) -> set[str]:
    """What the reader can serve for this (model, mt) bucket: native params
    plus any derivable from them via RECIPES, including chains (recipes
    whose deps are themselves derived). Fixpoint expansion: keep adding an
    output once any of its variants has all deps in the servable set, until
    no more get added.

    Per-mt because natives differ per bucket (GDPS fc has 2d, GEPS pf
    has 2r instead), and the usable recipe variant depends on which
    deps are actually available in that bucket.

    Raises like ``stored_params`` if no office handles the model. Returns
    the empty set if the model has no product serving ``mt``."""
    servable = set(stored_params(model, member_type))
    changed = True
    while changed:
        changed = False
        for output, variants in RECIPES.items():
            if output in servable:
                continue
            if any(set(v.deps) <= servable for v in variants):
                servable.add(output)
                changed = True
    return servable


def resolve(
    params: list[str], natives: set[str], servable: set[str],
) -> tuple[set[str], dict[str, list[Recipe]]]:
    """For one (model, mt) bucket, given its native params, its servable
    closure, and the client's requested params, return ``(fetch, usable)``:

    - ``fetch``  -- the native leaves the inner stream must deliver.
    - ``usable`` -- ``{derived output: [variants whose deps are all servable]}``
      for every derived param reached from the request (requested-derived plus
      chained intermediates).

    Fixpoint over the requested subgraph: from the requested params, walk down
    through usable variants' deps until nothing new is reached. Cycle-safe by
    monotone growth (no recursion to overflow, no in-progress guard) -- a
    variant whose deps never bottom out in natives is kept but simply never
    fires, since data-driven emission only runs a variant once its deps are
    actually present.
    """
    reached = set(params)
    usable: dict[str, list[Recipe]] = {}
    changed = True
    while changed:
        changed = False
        for p in list(reached):
            if p in natives or p in usable:
                continue
            variants = [v for v in RECIPES.get(p, ()) if set(v.deps) <= servable]
            if not variants:
                continue
            usable[p] = variants
            for v in variants:
                for d in v.deps:
                    if d not in reached:
                        reached.add(d)
                        changed = True
    fetch = {p for p in reached if p in natives}
    return fetch, usable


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
    # Per-(run, mt) plan: the usable recipe variants to run, and the closure of
    # params that get a slot in that bucket (native leaves to fetch ∪ derived
    # outputs). Keyed on mt as well as run because two products of one model
    # publish different param sets per bucket -- CMC GDPS (fc) has native 2d,
    # GEPS (pf) has 2r instead -- so 2d resolves direct in fc and via the
    # bolton recipe in pf.
    usable_by: dict[tuple[str, str], dict[str, list[Recipe]]] = {}
    closure_by: dict[tuple[str, str], set[str]] = {}
    inner_fetch: set[str] = set()
    # Per-run union of advertised params (natives ∪ requested-derived across
    # the run's mts), used to rewrite expected[run].params below.
    advertised_per_run: dict[str, set[str]] = {}
    for run in runs:
        # Pull mts the same way the reader does so the plan is built before the
        # inner stream opens. since defaults to run.init_time for forecast
        # runs; analysis runs require a caller-supplied since.
        run_since = since if since is not None else run.init_time
        slots = expected_for_run(run, since=run_since, until=until)
        member_types = sorted({mt for mt, _, _ in slots})
        advertised: set[str] = set()
        for mt in member_types:
            natives = stored_params(run.model, mt)
            servable = servable_params(run.model, mt)
            fetch, usable = resolve(params, natives, servable)
            usable_by[(run.id, mt)] = usable
            closure_by[(run.id, mt)] = fetch | set(usable)
            inner_fetch |= fetch
            advertised |= {p for p in params if p in natives}
            advertised |= set(usable) & set(params)
        advertised_per_run[run.id] = advertised

    inner = await inner_stream(
        sorted(inner_fetch), lat, lon, runs,
        since=since, until=until,
    )

    requested = set(params)
    # Pre-seed the accumulator: for each (run, mt), every closure param at every
    # expected vt starts as None. A recipe's compute then sees the whole grid
    # and gates on its own output slots (None == not yet computed); series
    # recipes read adjacent vts off the same grid.
    bucket: dict[tuple[str, str], Slice] = {}
    for (run_id, mt), closure in closure_by.items():
        re = inner.expected.get(run_id)
        if re is None:
            continue
        bucket[(run_id, mt)] = {p: {vt: None for vt in re.valid_times} for p in closure}

    # Rewrite expected per-run params to the client's request, filtered to what
    # each run can serve (native or derived) in at least one mt. Chained
    # intermediates the client didn't ask for are NOT advertised.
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

    # The request point, constant for the stream; handed to every compute.
    ctx = PointContext(lat=lat, lon=lon)

    async def _points():
        # Each arrival fills its native slot, then re-runs the bucket's usable
        # recipes over the slice until nothing new fires (chains converge by
        # iteration). Every recipe self-gates on its own output slots, so a
        # slot is computed once no matter how often the loop re-runs; emission
        # is exactly the slots that went None -> filled this arrival.
        async for sr in inner.points:
            sl = bucket.get((sr.run_id, sr.member_type))
            if sl is None:
                continue

            slot = sl.get(sr.param)
            if slot is not None and sr.valid_time in slot and slot[sr.valid_time] is None:
                slot[sr.valid_time] = sr.values
                if sr.param in requested:
                    yield sr

            usable = usable_by[(sr.run_id, sr.member_type)]
            changed = True
            while changed:
                changed = False
                for output, variants in usable.items():
                    for recipe in variants:
                        produced = recipe.compute(sl, ctx)
                        if inspect.isawaitable(produced):
                            produced = await produced
                        for vt, values in produced.items():
                            sl[output][vt] = values
                            changed = True
                            if output in requested:
                                yield StepResult(
                                    run_id=sr.run_id,
                                    model=sr.model,
                                    valid_time=vt,
                                    member_type=sr.member_type,
                                    param=output,
                                    values=values,
                                )

    return StreamResult(
        lat=inner.lat,
        lon=inner.lon,
        params=params_meta,
        expected=new_expected,
        points=_points(),
        _stop_event=inner._stop_event,
    )
