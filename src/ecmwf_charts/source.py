"""Source abstraction — how forecast files are located and downloaded.

A Source knows how to generate a list of remote files for a forecast run
and how to download each file.  The scheduler and ingester are
source-agnostic: they iterate files without knowing the data provider's
URL scheme or download mechanics.

Source protocol (duck-typed):
    files_for_run(init_time, steps) → list[RemoteFile]
    download(http, file, target)    → None

ECMWF download mechanics (index-based byte-range requests) and the
multipart response parser are internal to EcmwfSource.  Adapted from
ecmwf-opendata and multiurl (both Apache 2.0).

DWD ICON download mechanics (plain bz2 GET) are internal to DwdSource.
The unstructured-grid coordinate files (clat/clon) are shipped in the
repo under ``grids/icon-d2/``; the Reader loads them directly.
"""

import bz2
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import eccodes
import httpx

log = logging.getLogger(__name__)


# -- RemoteFile --

@dataclass(frozen=True)
class RemoteFile:
    """One file to download from a forecast run."""
    url: str
    relative_path: str   # under {model}/{init_time:%Y-%m-%d-%Hz}/
    step: int
    member_type: str


# -- ECMWF internals --

ECMWF_BASE = "https://data.ecmwf.int/forecasts"


class DownloadError(Exception):
    """Raised when the multipart response doesn't match expectations."""


@dataclass(frozen=True)
class _GribRef:
    """Identifies a single GRIB file on the ECMWF data server."""
    model: str
    stream: str
    init_time: datetime
    step: int
    member_type: str

    @property
    def url(self) -> str:
        date = self.init_time.strftime("%Y%m%d")
        hour = self.init_time.strftime("%H")
        dt = self.init_time.strftime("%Y%m%d%H%M%S")
        return (
            f"{ECMWF_BASE}/{date}/{hour}z/{self.model}/0p25/{self.stream}/"
            f"{dt}-{self.step}h-{self.stream}-{self.member_type}.grib2"
        )


def _fetch_index(
    http: httpx.Client, index_url: str, params: list[str],
) -> list[tuple[int, int]]:
    """Fetch .index file, return compressed (offset, length) pairs for matching params."""
    r = http.get(index_url)
    r.raise_for_status()

    parts = []
    param_set = set(params)
    for line in r.text.splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("param") in param_set:
            parts.append((entry["_offset"], entry["_length"]))

    if not parts:
        raise ValueError(f"No index entries for params={params} in {index_url}")

    return _compress_parts(parts)


def _compress_parts(parts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge contiguous byte ranges."""
    if not parts:
        return parts
    parts = sorted(parts)
    result = [parts[0]]
    for offset, length in parts[1:]:
        prev_offset, prev_length = result[-1]
        if offset == prev_offset + prev_length:
            result[-1] = (prev_offset, prev_length + length)
        else:
            result.append((offset, length))
    return result


def _build_range_header(parts: list[tuple[int, int]]) -> str:
    ranges = [f"{offset}-{offset + length - 1}" for offset, length in parts]
    return f"bytes={','.join(ranges)}"


def _split_parts(parts: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Split parts into groups whose Range headers each fit in 4KB."""
    header = _build_range_header(parts)
    if len(header) <= 4000:
        return [parts]
    mid = len(parts) // 2
    return _split_parts(parts[:mid]) + _split_parts(parts[mid:])


def _download_parts(
    http: httpx.Client, url: str,
    parts: list[tuple[int, int]], target: Path,
) -> None:
    """Download specific byte ranges from a GRIB file to disk."""
    groups = _split_parts(parts)
    with open(target, "wb") as f:
        for group in groups:
            range_header = _build_range_header(group)
            with http.stream(
                "GET", url, headers={"Range": range_header},
            ) as r:
                r.raise_for_status()

                content_type = r.headers.get("content-type", "")
                if "multipart/byteranges" in content_type:
                    boundary = content_type.split("boundary=")[1]
                    _parse_multipart(r, boundary, group, f)
                else:
                    for chunk in r.iter_bytes(1024 * 1024):
                        f.write(chunk)


def _parse_multipart(response, boundary: str, parts, f) -> None:
    """Parse multipart/byteranges response, writing payload to f."""
    marker = f"--{boundary}\r\n".encode()
    end_marker = f"--{boundary}--".encode()
    end_header = b"\r\n\r\n"
    end_data = b"\r\n"

    buf = b""
    it = response.iter_bytes(1024 * 1024)

    def fill():
        nonlocal buf
        buf += next(it)

    fill()

    if buf[:2] == end_data:
        buf = buf[2:]

    part_idx = 0
    while True:
        while len(buf) < max(len(marker), len(end_marker)):
            fill()

        if buf.startswith(end_marker):
            break

        if not buf.startswith(marker):
            raise DownloadError(f"Expected boundary, got {buf[:80]!r}")
        buf = buf[len(marker):]

        while (pos := buf.find(end_header)) == -1:
            fill()

        header_text = buf[:pos].decode()
        buf = buf[pos + len(end_header):]

        m = re.search(
            r"content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)",
            header_text, re.IGNORECASE,
        )
        if not m:
            raise DownloadError(f"No Content-Range in: {header_text}")
        start, end = int(m.group(1)), int(m.group(2))
        size = end - start + 1

        if part_idx < len(parts):
            expected = parts[part_idx][0]
            if start != expected:
                raise DownloadError(f"Offset mismatch: got {start}, expected {expected}")

        remaining = size
        while remaining > 0:
            if not buf:
                fill()
            take = min(remaining, len(buf))
            f.write(buf[:take])
            buf = buf[take:]
            remaining -= take

        while len(buf) < len(end_data):
            fill()
        if buf.startswith(end_data):
            buf = buf[len(end_data):]

        part_idx += 1


def _download_step(
    http: httpx.Client, url: str, params: list[str], target: Path,
) -> None:
    """Fetch index, resolve byte ranges, download to file."""
    base, _ = url.rsplit(".", 1)
    index_url = f"{base}.index"
    parts = _fetch_index(http, index_url, params)
    groups = _split_parts(parts)
    total_mb = sum(length for _, length in parts) / 1024 / 1024
    label = url.rsplit("/", 1)[-1]
    log.info("Downloading %s (%.1fMB, %d ranges, %d %s)",
             label, total_mb, len(parts),
             len(groups), "request" if len(groups) == 1 else "requests")
    _download_parts(http, url, parts, target)


def _reencode_grib(src: Path, dst: Path):
    """Re-encode all messages from CCSDS to grid_simple packing.

    ECMWF publishes with CCSDS compression which requires decompressing
    the entire field for point extraction.  grid_simple allows direct
    index seeking — ~25× faster for point reads.
    """
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while True:
            msgid = eccodes.codes_grib_new_from_file(fin)
            if msgid is None:
                break
            try:
                vals = eccodes.codes_get_values(msgid)
                eccodes.codes_set(msgid, "packingType", "grid_simple")
                eccodes.codes_set(msgid, "bitsPerValue", 12)
                eccodes.codes_set_values(msgid, vals)
                eccodes.codes_write(msgid, fout)
            finally:
                eccodes.codes_release(msgid)


# -- EcmwfSource --

class EcmwfSource:
    """ECMWF open data — index-based byte-range downloads, CCSDS→grid_simple."""

    def __init__(
        self,
        model: str,
        stream: str | dict[int, str],
        member_types: list[str],
        params: list[str],
    ):
        self.model = model
        self.stream = stream
        self.member_types = member_types
        self.params = params

    def _stream_for(self, hour: int) -> str:
        if isinstance(self.stream, dict):
            return self.stream[hour]
        return self.stream

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run in publication order (step ascending, cf before pf)."""
        stream = self._stream_for(init_time.hour)
        files = []
        for step in steps:
            for mt in self.member_types:
                ref = _GribRef(self.model, stream, init_time, step, mt)
                files.append(RemoteFile(
                    url=ref.url,
                    relative_path=f"{mt}_{step:03d}.grib2",
                    step=step,
                    member_type=mt,
                ))
        return files

    def download(
        self, http: httpx.Client, file: RemoteFile, target: Path,
    ) -> None:
        """Download via index + byte-range, then reencode CCSDS → grid_simple."""
        tmp = target.with_suffix(".tmp")
        try:
            _download_step(http, file.url, self.params, tmp)
            _reencode_grib(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)


# -- DWD internals --

DWD_BASE = "https://opendata.dwd.de/weather/nwp"


def _fetch_bz2(http: httpx.Client, url: str, target: Path) -> None:
    """Stream-download a .bz2 URL, decompress, write atomically to target."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    decompressor = bz2.BZ2Decompressor()
    try:
        with http.stream("GET", url) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1024 * 1024):
                    f.write(decompressor.decompress(chunk))
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# WMO shortName → DWD URL-path param name. DWD publishes per-param files
# under directories named after their local convention; the GRIB contents
# themselves use WMO shortNames (what the Store stores).
_WMO_TO_DWD_PARAM = {
    "2t": "t_2m",
    "2d": "td_2m",
    "10u": "u_10m",
    "10v": "v_10m",
    "tp": "tot_prec",
    "tcc": "clct",
}


# -- DwdSource --

class DwdSource:
    """DWD ICON open data — bz2-compressed per-(step, param) GRIB files.

    ``endpoint`` is the upstream URL path segment — ``icon-d2`` for the
    deterministic product, ``icon-d2-eps`` for the ensemble. The Store's
    model identity is separate (both share ``model="icon-d2"``).

    ``member_type`` labels every RemoteFile this source emits. DWD files
    don't encode control vs perturbed at the distribution level; the Source
    stamps ``"fc"`` for single products and ``"pf"`` for ensemble (all 20
    members are equally perturbed — no control member in ICON-D2-EPS).

    The unstructured grid description (clat/clon) is shipped in the repo
    under ``grids/{model}/`` and read by the Reader directly — the Source
    doesn't manage it.
    """

    def __init__(
        self,
        endpoint: str,
        member_type: str,
        params: list[str],
    ):
        self._endpoint = endpoint
        self._member_type = member_type
        self._params = params

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run, ordered step-first then param-within-step.

        DWD publishes all params of a step together, so iterating step-major
        keeps the scheduler's sequential cursor aligned with publication
        order (minimises chase-phase polling).
        """
        files = []
        for step in steps:
            for param in self._params:
                files.append(RemoteFile(
                    url=self._forecast_url(init_time, step, param),
                    relative_path=f"{self._member_type}_{param}_{step:03d}.grib2",
                    step=step,
                    member_type=self._member_type,
                ))
        return files

    def download(
        self, http: httpx.Client, file: RemoteFile, target: Path,
    ) -> None:
        _fetch_bz2(http, file.url, target)

    def _forecast_url(self, init_time: datetime, step: int, param: str) -> str:
        """URL for one (step, WMO param) forecast file.

        Translates WMO shortName → DWD URL-path param at the boundary.
        The rest of the pipeline (store, reader, API) only sees WMO names.
        """
        dt = init_time.strftime("%Y%m%d%H")
        hh = init_time.strftime("%H")
        dwd_param = _WMO_TO_DWD_PARAM[param]
        return (
            f"{DWD_BASE}/{self._endpoint}/grib/{hh}/{dwd_param}/"
            f"{self._endpoint}_germany_icosahedral_single-level_"
            f"{dt}_{step:03d}_2d_{dwd_param}.grib2.bz2"
        )
