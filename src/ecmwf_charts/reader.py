"""Read point data from GRIB files in the store.

The reader extracts forecast traces for a given param and location.
A trace is a time series of values from one ensemble member of one run.
The reader doesn't know about charts or styling — it returns structured
data that the API layer converts for web consumers.

Expects GRIB files with grid_simple packing for fast point extraction
(~0.2ms/message vs ~5ms for CCSDS). The ingester is responsible for
re-encoding at download time.
"""

import logging
import time
from dataclasses import dataclass

import eccodes
import numpy as np

from ecmwf_charts.store import GribMessage, Run, Store

log = logging.getLogger(__name__)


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


def _extract_at_offsets(
    file_path: str, messages: list[GribMessage], grid_index: int,
) -> dict[int, float]:
    """Extract one value per member by seeking to known byte offsets."""
    values = {}
    with open(file_path, "rb") as f:
        for msg in messages:
            f.seek(msg.offset)
            msgid = eccodes.codes_grib_new_from_file(f)
            if msgid is None:
                continue
            try:
                values[msg.member] = eccodes.codes_get_double_element(
                    msgid, "values", grid_index,
                )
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

    def _grid_index_for(self, model: str, file_path: str, lat: float, lon: float) -> tuple[int, float, float]:
        """Get the nearest grid index, cached per model (same model = same grid)."""
        if model not in self._grid_index_cache:
            self._grid_index_cache[model] = _find_nearest_index(file_path, lat, lon)
        return self._grid_index_cache[model]

    def read(self, param: str, lat: float, lon: float, runs: list[Run] | None = None) -> ParamData:
        """Read all traces for a param at a location across the given runs."""
        if runs is None:
            runs = self._store.list_runs()

        offset, scale, unit = CONVERSIONS.get(param, (0.0, 1.0, ""))

        all_traces = []
        actual_lat, actual_lon = lat, lon

        for run in runs:
            t0 = time.perf_counter()
            file_msgs = self._store.get_files_with_messages(run, param)
            t_db = time.perf_counter() - t0

            if not file_msgs:
                continue

            n_files = len(file_msgs)
            n_messages = sum(len(fm.messages) for fm in file_msgs)

            # (member_type, member_number) -> {step -> value}
            member_data: dict[tuple[str, int], dict[int, float]] = {}

            t1 = time.perf_counter()
            for fm in file_msgs:
                grid_idx, actual_lat, actual_lon = self._grid_index_for(
                    run.model, str(fm.file_path), lat, lon,
                )
                values = _extract_at_offsets(str(fm.file_path), fm.messages, grid_idx)

                for member_num, val in values.items():
                    key = (fm.member_type.value, member_num)
                    if key not in member_data:
                        member_data[key] = {}
                    member_data[key][fm.step] = (val + offset) * scale
            t_read = time.perf_counter() - t1

            log.info(
                "[read] %s %s param=%s: db=%.0fms read=%.0fms "
                "(%d files, %d messages, %.2fms/msg)",
                run.model, run.init_time.strftime("%Hz"), param,
                t_db * 1000, t_read * 1000,
                n_files, n_messages, t_read * 1000 / n_messages if n_messages else 0,
            )

            for (mt, member_num), step_vals in sorted(member_data.items()):
                sorted_steps = sorted(step_vals.keys())
                all_traces.append(Trace(
                    model=run.model,
                    init_time=run.init_time.isoformat(),
                    member_type=mt,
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
