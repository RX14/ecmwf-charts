"""ECMWF open data Source — ECMWFSource and its byterange download plumbing.

URL scheme: data.ecmwf.int/forecasts/{date}/{hour}z/{model}/0p25/{stream}/
            {timestamp}-{step}h-{stream}-{member_type}.grib2

Index-based byterange selection (`_download_step` and friends) is kept in
this module even though ECMWFSource.download currently bypasses it: 50r1
made multipart byterange serving too slow to use, so we pull full files
via `_fetch_plain` and let the ingester filter by expected_params at
conversion time. The byterange machinery stays ready to flip back when
ECMWF restores throughput.

Adapted from ecmwf-opendata and multiurl (both Apache 2.0).
"""

import concurrent.futures
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import boto3
import httpx
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError
from botocore.retries.quota import RetryQuota

# Defang botocore's client-wide retry quota. The default 500-token
# bucket drains 5 per retry under SlowDown and only refunds 1 per
# clean first-try success, so a single throttle storm can leave the
# client unable to retry anything for the rest of the process. We
# want max_attempts to be the sole retry cap; adaptive's polite
# rate-limiter (separate mechanism) keeps the per-request pacing.
RetryQuota.acquire = lambda self, capacity_amount: True

from ecmwf_charts.param import Param
from ecmwf_charts.products import Office, ProductConfig
from ecmwf_charts.source import RemoteFile, forecast_outputs, _fetch_plain

log = logging.getLogger(__name__)


ECMWF_BASE = "https://data.ecmwf.int/forecasts"

# S3 mirror of ECMWF open data — same path layout under the bucket root,
# eu-central-1 (Frankfurt). Anonymous read on the public bucket.
S3_BUCKET = "ecmwf-forecasts"
# x2 is the sweet spot empirically: S3 throttles 503 SlowDown on single-key
# concurrent requests above ~3 in flight, and even boto3's adaptive retry
# spends more time backing off than it gains.
S3_CONCURRENT_RANGES = 2

_s3 = boto3.client(
    "s3",
    config=Config(
        signature_version=UNSIGNED,
        retries={"mode": "adaptive", "max_attempts": 10},
        # Worst-case in-flight = N ingester workers × S3_CONCURRENT_RANGES.
        # Sized generously so urllib3 doesn't spam "connection pool full,
        # discarding" warnings if ingester_workers gets bumped.
        max_pool_connections=32,
    ),
)


def _s3_get(log_label: str, **get_object_kwargs):
    """Wrap ``_s3.get_object`` with the standard fallback handling:
    any ClientError is logged (NoSuchKey silently, the publication
    race; everything else as warning) and returns None. Callers treat
    None as "S3 didn't work, fall back to the ECMWF HTTP origin"."""
    try:
        return _s3.get_object(Bucket=S3_BUCKET, **get_object_kwargs)
    except ClientError as e:
        if e.response["Error"]["Code"] != "NoSuchKey":
            log.warning("%s S3 %s, falling back to ECMWF",
                        log_label, e.response["Error"]["Code"])
        return None


def _s3_full_file(key: str, target: Path, log_label: str) -> bool:
    """Stream the whole object to target. Returns False on any S3
    ClientError so the caller falls back to httpx."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        resp = _s3_get(log_label, Key=key)
        if resp is None:
            return False
        log.info("%s (%.1f MiB)", log_label, resp["ContentLength"] / (1 << 20))
        with open(tmp, "wb") as f:
            for chunk in resp["Body"].iter_chunks(chunk_size=1024 * 1024):
                f.write(chunk)
        tmp.replace(target)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _s3_byterange(key: str, target: Path, params: list[str], log_label: str) -> bool:
    """Fetch the .index, select param ranges, parallel single-range GETs,
    concat to target (GRIB messages are self-contained — order is irrelevant).
    Returns False on any S3 ClientError (caller falls back to httpx)."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        idx = _s3_get(log_label, Key=key.replace(".grib2", ".index"))
        if idx is None:
            return False
        ranges = _compress_parts(_parse_index_lines(idx["Body"].read().decode(), params))
        total = sum(length for _, length in ranges)
        log.info("%s (%d ranges, %.1f MiB)", log_label, len(ranges), total / (1 << 20))

        def fetch(part: tuple[int, int]) -> bytes | None:
            """Returns the range bytes, or None if S3 refused the range
            (caller abandons the S3 path mid-fetch and falls back)."""
            off, length = part
            r = _s3_get(log_label, Key=key,
                        Range=f"bytes={off}-{off + length - 1}")
            if r is None:
                return None
            return r["Body"].read()

        # Stream each fetched range straight to .tmp as it completes —
        # bounds memory use (only ~S3_CONCURRENT_RANGES bodies in flight,
        # not the whole selection) and makes the partial file visible on
        # disk for the duration of a long download.
        body_missing = False
        with open(tmp, "wb") as f, \
             concurrent.futures.ThreadPoolExecutor(max_workers=S3_CONCURRENT_RANGES) as pool:
            for body in pool.map(fetch, ranges):
                if body is None:
                    body_missing = True
                    break
                f.write(body)
        if body_missing:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(target)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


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


def _parse_index_lines(text: str, params: list[str]) -> list[tuple[int, int]]:
    """Parse an ECMWF .index document, return raw (offset, length) pairs
    for matching params. Each canonical code is decoded via
    ``Param.from_code``: pressure-level ``@``-codes match by (short,
    levelist) so we only fetch the requested level; flat WMO IDs match
    by short and require the index entry's ``levtype`` to be anything
    other than ``pl`` (every flat WMO ID we ingest lives outside the
    pressure-level world).

    Shared by the httpx and boto3 fetch paths.
    """
    parsed = [Param.from_code(p) for p in params]
    pl_wants = {(p.wmo_short, str(p.level)) for p in parsed if p.leveltype == "isobaricInhPa"}
    flat_wants = {p.wmo_short for p in parsed if p.leveltype != "isobaricInhPa"}

    parts = []
    for line in text.splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        short = entry.get("param")
        levtype = entry.get("levtype")
        if levtype == "pl":
            if (short, entry.get("levelist")) in pl_wants:
                parts.append((entry["_offset"], entry["_length"]))
        elif short in flat_wants:
            parts.append((entry["_offset"], entry["_length"]))

    if not parts:
        raise ValueError(f"No index entries for params={params}")
    return parts


def _fetch_index(
    http: httpx.Client, index_url: str, params: list[str],
) -> list[tuple[int, int]]:
    """Fetch .index over HTTP, return compressed ranges for matching params."""
    r = http.get(index_url)
    r.raise_for_status()
    return _compress_parts(_parse_index_lines(r.text, params))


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
    total_mib = sum(length for _, length in parts) / (1 << 20)
    label = url.rsplit("/", 1)[-1]
    log.info("Downloading %s (%.1f MiB, %d ranges, %d %s)",
             label, total_mib, len(parts),
             len(groups), "request" if len(groups) == 1 else "requests")
    _download_parts(http, url, parts, target)


class ECMWFSource:
    """ECMWF open data — index-based byte-range downloads, CCSDS→grid_simple."""

    def __init__(
        self,
        office,
        model: str,
        stream: str | dict[int, str],
        member_types: list[str],
        params: list[str],
    ):
        self._office = office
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
        expected = frozenset(self.params)
        files = []
        for step in steps:
            for mt in self.member_types:
                ref = _GribRef(self.model, stream, init_time, step, mt)
                stored_mt = "pf" if mt == "ef" else mt
                files.append(RemoteFile(
                    url=ref.url,
                    relative_path=f"{mt}_{step:03d}.grib2",
                    member_type=mt,
                    dedup_key=ref.url,
                    expected_params=expected,
                    expected_outputs=forecast_outputs([stored_mt], expected, step),
                ))
        return files

    def download(self, file: RemoteFile, target: Path) -> None:
        """Try the S3 mirror first (fast on a server in Europe, offloads
        ECMWF's origin); fall back to data.ecmwf.int when S3 hasn't
        replicated yet (typically for freshly-published runs).

        Per file:
          - Ensemble files (member_type ef/pf) are 6+ GB each — too big to
            pull whole, so we byterange-select our params from the .index.
          - Single-member files (fc/cf) are small enough to GET whole and
            let the conversion-time expected_params filter drop the rest.

        After the 50r1 cutover ECMWF's multipart byterange serving on the
        origin became too slow to use; S3 single-range GETs work fine and
        boto3's adaptive retry handles the cold-key 503 SlowDown bursts
        that show up before S3 auto-scales the partition.
        """
        key = file.url.removeprefix(f"{ECMWF_BASE}/")
        filename = key.rsplit("/", 1)[-1]
        storage_model = "aifs" if self.model.startswith("aifs") else self.model
        prefix = f"[{storage_model}]"
        if file.member_type in ("ef", "pf"):
            success = _s3_byterange(
                key, target, list(file.expected_params),
                log_label=f"{prefix} S3 byterange {filename}",
            )
        else:
            success = _s3_full_file(
                key, target, log_label=f"{prefix} S3 full {filename}",
            )
        if success:
            return
        # S3 hasn't replicated yet (we're keeping pace with publication
        # faster than the mirror) — pull from data.ecmwf.int origin.
        _fetch_plain(self._office.http, file.url, target, log_label=f"{prefix} ECMWF full {filename}")


# -- Office runtime --

class _ECMWFOffice(Office):
    """ECMWF runtime entrypoint.

    ECMWF is sensitive to concurrent connections per IP and serves
    multipart byterange responses far slower than full-file GETs since
    50r1 — hence the tight downloader pool (2 conns) and the 2s scheduler
    keepalive so idle HEAD slots free up quickly between hosts.
    """

    name = "ecmwf"
    downloader_limits = httpx.Limits(max_connections=2)
    scheduler_limits = httpx.Limits(max_connections=1, keepalive_expiry=2.0)


ECMWFOffice = _ECMWFOffice()


# -- ProductConfigs --

_ECMWF_PARAMS = [
    "2t", "2d", "10u", "10v", "tp", "tcc",
    "t@850hPa", "u@850hPa", "v@850hPa", "q@850hPa",
]
# IFS and AIFS only diverge on column moisture: IFS has total column
# water vapour ``tcwv``; AIFS exposes only total column water ``tcw``
# (vapour + condensate, a few percent looser). Both publish ``q``
# (specific humidity) at PL — Td850 is Magnus-derived from q + t for
# both. (ECMWF's PL shortName ``d`` is divergence in the WMO table,
# not dew point — neither feed has a native dewpoint-at-PL field.)
_IFS_PARAMS = _ECMWF_PARAMS + ["tcwv"]
_AIFS_PARAMS = _ECMWF_PARAMS + ["tcw"]

_IFS_STEPS_LONG = list(range(0, 147, 3)) + list(range(150, 366, 6))
_IFS_STEPS_SHORT = list(range(0, 147, 3))

AIFS_ENS = ProductConfig(
    name="aifs-ens",
    model="aifs",
    steps=list(range(0, 366, 6)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=325,       # observed min ~330m
    initial_detect_interval_seconds=60,
    detect_interval_seconds=180,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=ECMWFSource(
        office=ECMWFOffice,
        model="aifs-ens", stream="enfo",
        member_types=["cf", "pf"], params=_AIFS_PARAMS,
    ),
)

IFS_ENS = ProductConfig(
    name="ifs-ens",
    model="ifs",
    steps={0: _IFS_STEPS_LONG, 6: _IFS_STEPS_SHORT,
           12: _IFS_STEPS_LONG, 18: _IFS_STEPS_SHORT},
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 461, 6: 423, 12: 461, 18: 423},
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=ECMWFSource(
        office=ECMWFOffice,
        model="ifs", stream="enfo",
        member_types=["ef"], params=_IFS_PARAMS,
    ),
)

IFS_SINGLE = ProductConfig(
    name="ifs-single",
    model="ifs",
    steps={0: _IFS_STEPS_LONG, 6: _IFS_STEPS_SHORT,
           12: _IFS_STEPS_LONG, 18: _IFS_STEPS_SHORT},
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 453, 6: 386, 12: 453, 18: 386},
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=ECMWFSource(
        office=ECMWFOffice,
        model="ifs", stream="oper",
        member_types=["fc"], params=_IFS_PARAMS,
    ),
    analysis_steps=[0, 3],
)

AIFS_SINGLE = ProductConfig(
    name="aifs-single",
    model="aifs",
    steps=list(range(0, 366, 6)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=305,       # observed min ~308m
    initial_detect_interval_seconds=60,
    detect_interval_seconds=180,
    chase_file_timeout_seconds=180,      # 3 min per-file polling budget
    source=ECMWFSource(
        office=ECMWFOffice,
        model="aifs-single", stream="oper",
        member_types=["fc"], params=_ECMWF_PARAMS,
    ),
)

ECMWFOffice.products = [IFS_SINGLE, IFS_ENS, AIFS_SINGLE, AIFS_ENS]
