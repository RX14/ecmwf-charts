"""Read point data from GRIB files in the store.

The reader extracts forecast traces for a given param and location.
A trace is a time series of values from one ensemble member of one run.
The reader doesn't know about charts or styling — it returns structured
data that the API layer converts for web consumers.

Expects GRIB files with grid_simple packing for fast point extraction
(~0.2ms/message vs ~5ms for CCSDS). The ingester is responsible for
re-encoding at download time.
"""

from dataclasses import dataclass
from pathlib import Path

import eccodes
import numpy as np

from ecmwf_charts.store import GribFile, MemberType, Run, Store


# (offset, scale, unit) — result = (raw + offset) * scale
CONVERSIONS = {
    "2t": (-273.15, 1.0, "°C"),
    "2d": (-273.15, 1.0, "°C"),
    "skt": (-273.15, 1.0, "°C"),
}


def _find_nearest_index(file_path: str, lat: float, lon: float) -> tuple[int, float, float]:
    """Find the grid index nearest to (lat, lon). Only needs to be called once per grid."""
    with open(file_path, "rb") as f:
        msgid = eccodes.codes_grib_new_from_file(f)
        nearest = eccodes.codes_grib_find_nearest(msgid, lat, lon)
        eccodes.codes_release(msgid)
    return nearest[0]["index"], nearest[0]["lat"], nearest[0]["lon"]


def _read_member_value(msgid: int, grid_index: int) -> tuple[int, float]:
    """Extract member number and point value from an open GRIB handle."""
    val = eccodes.codes_get_double_element(msgid, "values", grid_index)
    try:
        member = eccodes.codes_get(msgid, "number")
    except eccodes.KeyValueNotFoundError:
        member = 0
    return member, val


def _extract_values(file_path: str, param: str, grid_index: int) -> dict[int, float]:
    """Extract one value per member from a GRIB file. Returns {member_number: value}.

    Uses a persisted .gidx index if available, otherwise scans sequentially.
    """
    index_path = Path(file_path).with_suffix(".gidx")
    if index_path.exists():
        return _extract_via_index(str(index_path), param, grid_index)
    return _extract_via_scan(file_path, param, grid_index)


def _extract_via_index(index_path: str, param: str, grid_index: int) -> dict[int, float]:
    values = {}
    idx = eccodes.codes_index_read(index_path)
    try:
        eccodes.codes_index_select(idx, "shortName", param)
        while True:
            msgid = eccodes.codes_new_from_index(idx)
            if msgid is None:
                break
            try:
                member, val = _read_member_value(msgid, grid_index)
                values[member] = val
            finally:
                eccodes.codes_release(msgid)
    finally:
        eccodes.codes_index_release(idx)
    return values


def _extract_via_scan(file_path: str, param: str, grid_index: int) -> dict[int, float]:
    values = {}
    with open(file_path, "rb") as f:
        while True:
            msgid = eccodes.codes_grib_new_from_file(f)
            if msgid is None:
                break
            try:
                if eccodes.codes_get(msgid, "shortName") != param:
                    continue
                member, val = _read_member_value(msgid, grid_index)
                values[member] = val
            finally:
                eccodes.codes_release(msgid)
    return values


@dataclass
class Trace:
    model: str
    init_time: str  # ISO format
    member_type: str  # "cf" or "pf"
    member: int
    steps: list[int]
    values: list[float]


@dataclass
class ParamData:
    param: str
    unit: str
    lat: float
    lon: float
    traces: list[Trace]


class Reader:
    def __init__(self, store: Store):
        self._store = store
        self._grid_index_cache: dict[str, tuple[int, float, float]] = {}

    def _grid_index(self, grib_file: GribFile, lat: float, lon: float) -> tuple[int, float, float]:
        """Get the nearest grid index, cached by file path prefix (same grid = same index)."""
        # All files from the same model use the same grid
        cache_key = grib_file.run.model
        if cache_key not in self._grid_index_cache:
            self._grid_index_cache[cache_key] = _find_nearest_index(
                str(grib_file.file_path), lat, lon,
            )
        return self._grid_index_cache[cache_key]

    def read(self, param: str, lat: float, lon: float, runs: list[Run] | None = None) -> ParamData:
        """Read all traces for a param at a location across the given runs."""
        if runs is None:
            runs = self._store.list_runs()

        offset, scale, unit = CONVERSIONS.get(param, (0.0, 1.0, ""))

        all_traces = []
        actual_lat, actual_lon = lat, lon

        for run in runs:
            steps = self._store.get_available_steps(run)
            if not steps:
                continue

            for member_type in [MemberType.CF, MemberType.PF]:
                # member_number -> {step -> value}
                member_data: dict[int, dict[int, float]] = {}

                for step in steps:
                    files = self._store.get_grib_files(
                        run, param=param, steps=[step], member_type=member_type,
                    )
                    if not files:
                        continue

                    gf = files[0]
                    idx, actual_lat, actual_lon = self._grid_index(gf, lat, lon)
                    values = _extract_values(str(gf.file_path), param, idx)

                    for member_num, val in values.items():
                        if member_num not in member_data:
                            member_data[member_num] = {}
                        member_data[member_num][step] = (val + offset) * scale

                for member_num, step_vals in sorted(member_data.items()):
                    sorted_steps = sorted(step_vals.keys())
                    all_traces.append(Trace(
                        model=run.model,
                        init_time=run.init_time.isoformat(),
                        member_type=member_type.value,
                        member=member_num,
                        steps=sorted_steps,
                        values=[step_vals[s] for s in sorted_steps],
                    ))

        return ParamData(
            param=param,
            unit=unit,
            lat=actual_lat,
            lon=actual_lon,
            traces=all_traces,
        )
