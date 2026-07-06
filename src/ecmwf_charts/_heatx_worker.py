"""Picklable worker for the Lu & Romps heat-index solver.

Kept in its own tiny module so process-pool workers import only this plus
pythermalcomfort (numba) when they unpickle the target -- not the whole
``derivation`` dependency graph (reader, scipy, omfiles, ...). Because
workers never import ``derivation``, the pool constructed there at module
level is never re-constructed in a worker under ``spawn``.

The compute is pure and synchronous; ``derivation._heat_index_lu`` fans one
member per pool task and gathers the results.
"""
from pythermalcomfort.models import heat_index_lu


def heat_index_lu_one(t: float | None, rh: float | None) -> float | None:
    """Lu & Romps (2022) extended heat index (°C) for one member, from 2m
    temperature (°C) and relative humidity (%). Returns None for a missing
    input.

    pythermalcomfort's root solver raises SystemExit -- a BaseException, so a
    plain ``except Exception`` would not catch it -- when the input falls
    outside its convergence domain. Any solver failure maps to None rather
    than escaping the worker.
    """
    if t is None or rh is None:
        return None
    try:
        return float(heat_index_lu(t, rh, round_output=False).hi)
    except BaseException:
        return None
