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
    member: int | None = None   # ensemble member number (1-based), None for det
    n_members: int | None = None  # expected total members, None for det
    analysis: bool = False        # copy to analysis dir on ingest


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

    @property
    def stored_member_types(self) -> list[str]:
        return ["pf" if mt == "ef" else mt for mt in self.member_types]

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
        """Download the full grib2 in a single streaming GET.

        Originally this routed through _download_step for index-based
        byterange selection — bandwidth-optimal but reliant on ECMWF's
        multipart/byteranges serving. After the 50r1 cutover (May 2026)
        that path degraded to ~5× slower than full-file GETs on the same
        host, so we pull the whole file and let the ingester's
        expected_params filter discard the parts we don't want at
        conversion time. _download_step and the multipart parser stay in
        this module, ready to flip back if ECMWF restores throughput.
        """
        _fetch_plain(http, file.url, target)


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


def _fetch_plain(http: httpx.Client, url: str, target: Path) -> None:
    """Stream-download a URL to disk, write atomically."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        with http.stream("GET", url) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1024 * 1024):
                    f.write(chunk)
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


# -- DWD Sources --

class _DwdSourceBase:
    """Base for DWD ICON open data sources.

    Subclasses provide URL construction and download mechanics.
    ``member_type`` labels every RemoteFile — ``"fc"`` for deterministic,
    ``"pf"`` for ensemble (no control member in DWD ensembles).
    """

    def __init__(
        self,
        endpoint: str,
        member_type: str,
        params: list[str],
    ):
        self._endpoint = endpoint
        self.member_types = [member_type]
        self.params = params

    @property
    def stored_member_types(self) -> list[str]:
        return self.member_types

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run, ordered step-first then param-within-step."""
        files = []
        for step in steps:
            for param in self.params:
                files.append(RemoteFile(
                    url=self._forecast_url(init_time, step, param),
                    relative_path=f"{self.member_types[0]}_{param}_{step:03d}.grib2",
                    step=step,
                    member_type=self.member_types[0],
                ))
        return files

    def _forecast_url(self, init_time: datetime, step: int, param: str) -> str:
        raise NotImplementedError

    def download(self, http: httpx.Client, file: RemoteFile, target: Path) -> None:
        raise NotImplementedError


class DwdSource(_DwdSourceBase):
    """Legacy DWD URL scheme — bz2-compressed, flat directory per run hour."""

    def download(self, http: httpx.Client, file: RemoteFile, target: Path) -> None:
        _fetch_bz2(http, file.url, target)

    def _forecast_url(self, init_time: datetime, step: int, param: str) -> str:
        dt = init_time.strftime("%Y%m%d%H")
        hh = init_time.strftime("%H")
        dwd_param = _WMO_TO_DWD_PARAM[param]
        return (
            f"{DWD_BASE}/{self._endpoint}/grib/{hh}/{dwd_param}/"
            f"{self._endpoint}_germany_icosahedral_single-level_"
            f"{dt}_{step:03d}_2d_{dwd_param}.grib2.bz2"
        )


class DwdV1Source(_DwdSourceBase):
    """DWD v1 URL scheme — uncompressed GRIB2, ISO timestamps.

    Used by ICON-D2-RUC (deterministic) and ICON-D2-RUC-EPS (ensemble).
    For ensemble products, ``n_members`` > 0 and files_for_run returns
    one RemoteFile per member. Each member is downloaded independently;
    the ingester accumulates members on disk and reconverts the OM file
    after each arrival.
    """

    def __init__(
        self,
        endpoint: str,
        member_type: str,
        params: list[str],
        n_members: int = 0,
    ):
        super().__init__(endpoint, member_type, params)
        self._n_members = n_members

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run, ordered step-first then param-within-step.

        For ensemble products, each member is a separate RemoteFile.
        """
        files = []
        for step in steps:
            for param in self.params:
                if self._n_members == 0:
                    files.append(RemoteFile(
                        url=self._forecast_url(init_time, step, param),
                        relative_path=f"{self.member_types[0]}_{param}_{step:03d}.grib2",
                        step=step,
                        member_type=self.member_types[0],
                    ))
                else:
                    for m in range(1, self._n_members + 1):
                        files.append(RemoteFile(
                            url=self._forecast_url(init_time, step, param, member=m),
                            relative_path=f"{self.member_types[0]}_{param}_{step:03d}_m{m:02d}.grib2",
                            step=step,
                            member_type=self.member_types[0],
                            member=m,
                            n_members=self._n_members,
                        ))
        return files

    def download(self, http: httpx.Client, file: RemoteFile, target: Path) -> None:
        _fetch_plain(http, file.url, target)

    def _forecast_url(
        self, init_time: datetime, step: int, param: str, *, member: int | None = None,
    ) -> str:
        iso = init_time.strftime("%Y-%m-%dT%H:%M")
        dwd_param = _WMO_TO_DWD_PARAM[param].upper()
        if member is None:
            return (
                f"{DWD_BASE}/v1/m/{self._endpoint}/p/{dwd_param}/"
                f"r/{iso}/s/PT{step:03d}H00M.grib2"
            )
        return (
            f"{DWD_BASE}/v1/m/{self._endpoint}/p/{dwd_param}/"
            f"r/{iso}/e/{member:02d}/s/PT{step:03d}H00M.grib2"
        )


# -- Météo-France data.gouv.fr Source --

MF_DATA_GOUV_BASE = "https://object.files.data.gouv.fr/meteofrance-pnt/pnt"


_AROME_FRANCE_PARAMS = [
    "2t", "2r", "10u", "10v", "max_10efg", "max_10nfg",
    "sp", "hcc", "mcc", "lcc",
    "tirf", "tsnowp", "tgrp", "CAPE_INS",
]


class MeteoFranceDataGouvSource:
    """Météo-France open data via data.gouv.fr — bulk GRIB per (step, package).

    A "package" (e.g. SP1, SP2) bundles many params at one step into a single
    GRIB file. The ingester filters to `params` at conversion time using the
    expected_params defense; the download itself is unfiltered (a single
    streaming GET per package).

    URL pattern:
        {base}/{run_iso}Z/{endpoint}/{subgroup}/{package}/
        {endpoint}__{subgroup}__{package}__{step:02d}H__{run_iso}Z.grib2
    """

    def __init__(
        self,
        endpoint: str,
        subgroup: str,
        member_type: str,
        packages: list[str],
        params: list[str] | None = None,
    ):
        self._endpoint = endpoint
        self._subgroup = subgroup
        self.member_types = [member_type]
        self._packages = packages
        self.params = params if params is not None else list(_AROME_FRANCE_PARAMS)

    @property
    def stored_member_types(self) -> list[str]:
        return self.member_types

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run, ordered step-first then package-within-step."""
        files = []
        for step in steps:
            for package in self._packages:
                files.append(RemoteFile(
                    url=self._forecast_url(init_time, step, package),
                    relative_path=f"{self.member_types[0]}_{package}_{step:03d}.grib2",
                    step=step,
                    member_type=self.member_types[0],
                ))
        return files

    def _forecast_url(self, init_time: datetime, step: int, package: str) -> str:
        iso = init_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        return (
            f"{MF_DATA_GOUV_BASE}/{iso}/{self._endpoint}/{self._subgroup}/{package}/"
            f"{self._endpoint}__{self._subgroup}__{package}__{step:02d}H__{iso}.grib2"
        )

    def download(self, http: httpx.Client, file: RemoteFile, target: Path) -> None:
        _fetch_plain(http, file.url, target)
