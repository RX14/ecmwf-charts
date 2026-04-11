"""Async GRIB downloader — fetches specific params via index-based byte-range requests.

Replaces ecmwf-opendata + multiurl with native httpx async HTTP.
Index parsing adapted from ecmwf-opendata (Apache 2.0).
Multipart response parsing adapted from multiurl (Apache 2.0).

Data flow:
  1. Fetch .index file (NDJSON), filter by requested params
  2. Merge contiguous byte ranges
  3. Build Range header, GET the GRIB URL
  4. Parse multipart/byteranges response, write chunks directly to disk
"""

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

ECMWF_BASE = "https://data.ecmwf.int/forecasts"


class DownloadError(Exception):
    """Raised when the multipart response doesn't match expectations."""


@dataclass(frozen=True)
class GribRef:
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

    @property
    def index_url(self) -> str:
        base, _ = self.url.rsplit(".", 1)
        return f"{base}.index"

    @property
    def label(self) -> str:
        return f"{self.model} step={self.step} {self.member_type}"


async def fetch_index(
    http: httpx.AsyncClient, index_url: str, params: list[str],
) -> list[tuple[int, int]]:
    """Fetch .index file, return compressed (offset, length) pairs for matching params.

    The index is NDJSON — one JSON object per GRIB message. Each line has
    a ``param`` field plus ``_offset`` and ``_length`` for byte positions.
    Index files are scoped to a single step and member type, so filtering
    by param alone is sufficient.
    """
    r = await http.get(index_url)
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

    return compress_parts(parts)


def compress_parts(parts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge contiguous byte ranges. Sorts by offset first."""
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


def build_range_header(parts: list[tuple[int, int]]) -> str:
    """Build HTTP Range header from (offset, length) pairs."""
    ranges = [f"{offset}-{offset + length - 1}" for offset, length in parts]
    return f"bytes={','.join(ranges)}"


def split_parts(parts: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Split parts into groups whose Range headers each fit in 4KB.

    Nginx default header size limit is 4KB. Recursively halves until
    each group fits. Adapted from multiurl.http.split_large_requests.
    """
    header = build_range_header(parts)
    if len(header) <= 4000:
        return [parts]
    mid = len(parts) // 2
    return split_parts(parts[:mid]) + split_parts(parts[mid:])


async def download_parts(
    http: httpx.AsyncClient, ref: GribRef,
    parts: list[tuple[int, int]], target: Path,
) -> None:
    """Download specific byte ranges from a GRIB file to disk."""
    groups = split_parts(parts)
    with open(target, "wb") as f:
        for group in groups:
            range_header = build_range_header(group)
            async with http.stream(
                "GET", ref.url, headers={"Range": range_header},
            ) as r:
                r.raise_for_status()

                content_type = r.headers.get("content-type", "")
                if "multipart/byteranges" in content_type:
                    boundary = content_type.split("boundary=")[1]
                    await _parse_multipart(r, boundary, group, f)
                else:
                    async for chunk in r.aiter_bytes(1024 * 1024):
                        f.write(chunk)


async def _parse_multipart(response, boundary: str, parts, f) -> None:
    """Parse multipart/byteranges response, writing payload to f.

    Adapted from multiurl.multipart.MultiPartStreamer (Apache 2.0).
    Made async: ``next(iter_content)`` → ``await anext(aiter)``.
    """
    marker = f"--{boundary}\r\n".encode()
    end_marker = f"--{boundary}--".encode()
    end_header = b"\r\n\r\n"
    end_data = b"\r\n"

    buf = b""
    aiter = response.aiter_bytes(1024 * 1024)

    async def fill():
        nonlocal buf
        buf += await anext(aiter)

    await fill()

    # Some servers start with \r\n
    if buf[:2] == end_data:
        buf = buf[2:]

    part_idx = 0
    while True:
        # Ensure enough data for marker check
        while len(buf) < max(len(marker), len(end_marker)):
            await fill()

        if buf.startswith(end_marker):
            break

        if not buf.startswith(marker):
            raise DownloadError(f"Expected boundary, got {buf[:80]!r}")
        buf = buf[len(marker):]

        # Read until end of headers
        while (pos := buf.find(end_header)) == -1:
            await fill()

        header_text = buf[:pos].decode()
        buf = buf[pos + len(end_header):]

        # Parse Content-Range: bytes START-END/TOTAL
        m = re.search(
            r"content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)",
            header_text, re.IGNORECASE,
        )
        if not m:
            raise DownloadError(f"No Content-Range in: {header_text}")
        start, end = int(m.group(1)), int(m.group(2))
        size = end - start + 1

        # Verify offset against expected parts
        if part_idx < len(parts):
            expected = parts[part_idx][0]
            if start != expected:
                raise DownloadError(f"Offset mismatch: got {start}, expected {expected}")

        # Write payload
        remaining = size
        while remaining > 0:
            if not buf:
                await fill()
            take = min(remaining, len(buf))
            f.write(buf[:take])
            buf = buf[take:]
            remaining -= take

        # Skip trailing \r\n between parts
        while len(buf) < len(end_data):
            await fill()
        if buf.startswith(end_data):
            buf = buf[len(end_data):]

        part_idx += 1


async def download_step(
    http: httpx.AsyncClient, ref: GribRef,
    params: list[str], target: Path,
) -> None:
    """High-level: fetch index, resolve byte ranges, download to file."""
    parts = await fetch_index(http, ref.index_url, params)
    groups = split_parts(parts)
    total_mb = sum(length for _, length in parts) / 1024 / 1024
    log.info("Downloading %s (%.1fMB, %d ranges, %d %s)",
             ref.label, total_mb, len(parts),
             len(groups), "request" if len(groups) == 1 else "requests")
    await download_parts(http, ref, parts, target)
