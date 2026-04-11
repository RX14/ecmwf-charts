"""Tests for the downloader module.

Pure functions tested directly. Async HTTP functions tested with
httpx.MockTransport and crafted multipart responses.
"""

import io

import httpx
import pytest

from ecmwf_charts.downloader import (
    GribRef,
    _parse_multipart,
    build_range_header,
    compress_parts,
    download_parts,
    download_step,
    fetch_index,
    split_parts,
)

from datetime import datetime

REF = GribRef("test-model", "enfo", datetime(2026, 4, 10, 0), 24, "cf")


# -- compress_parts --

class TestCompressParts:
    def test_empty(self):
        assert compress_parts([]) == []

    def test_no_merge_needed(self):
        parts = [(0, 100), (200, 50)]
        assert compress_parts(parts) == [(0, 100), (200, 50)]

    def test_merges_contiguous(self):
        parts = [(0, 100), (100, 50)]
        assert compress_parts(parts) == [(0, 150)]

    def test_merges_multiple_contiguous(self):
        parts = [(0, 100), (100, 50), (150, 25)]
        assert compress_parts(parts) == [(0, 175)]

    def test_mixed_contiguous_and_gaps(self):
        parts = [(0, 100), (100, 50), (300, 25), (325, 75)]
        assert compress_parts(parts) == [(0, 150), (300, 100)]

    def test_sorts_by_offset(self):
        parts = [(200, 50), (0, 100)]
        assert compress_parts(parts) == [(0, 100), (200, 50)]

    def test_sorts_then_merges(self):
        parts = [(100, 50), (0, 100)]
        assert compress_parts(parts) == [(0, 150)]


# -- build_range_header --

class TestBuildRangeHeader:
    def test_single_part(self):
        assert build_range_header([(0, 100)]) == "bytes=0-99"

    def test_multiple_parts(self):
        result = build_range_header([(0, 100), (200, 50)])
        assert result == "bytes=0-99,200-249"

    def test_large_header_not_truncated(self):
        parts = [(i * 1000000, 100) for i in range(300)]
        header = build_range_header(parts)
        assert header.startswith("bytes=")
        assert len(header) > 4000


# -- split_parts --

class TestSplitParts:
    def test_small_fits_in_one_group(self):
        parts = [(0, 100), (200, 50)]
        assert split_parts(parts) == [parts]

    def test_splits_when_exceeds_4kb(self):
        parts = [(i * 1000000, 100) for i in range(300)]
        groups = split_parts(parts)
        assert len(groups) > 1
        # All parts accounted for
        assert sum(len(g) for g in groups) == 300
        # Each group's header fits in 4KB
        for group in groups:
            assert len(build_range_header(group)) <= 4000


# -- fetch_index --

SAMPLE_INDEX = (
    '{"param": "2t", "_offset": 0, "_length": 100, "step": "0", "type": "cf"}\n'
    '{"param": "q", "_offset": 100, "_length": 200, "step": "0", "type": "cf"}\n'
    '{"param": "2d", "_offset": 300, "_length": 150, "step": "0", "type": "cf"}\n'
    '{"param": "tp", "_offset": 500, "_length": 80, "step": "0", "type": "cf"}\n'
)


class TestFetchIndex:
    @pytest.mark.asyncio
    async def test_filters_by_param(self):
        def handler(request):
            return httpx.Response(200, text=SAMPLE_INDEX)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            parts = await fetch_index(http, "https://x.com/test.index", ["2t", "2d"])

        assert parts == [(0, 100), (300, 150)]

    @pytest.mark.asyncio
    async def test_merges_contiguous_params(self):
        # 2t ends at 100, q starts at 100 — contiguous if both requested
        def handler(request):
            return httpx.Response(200, text=SAMPLE_INDEX)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            parts = await fetch_index(http, "https://x.com/test.index", ["2t", "q"])

        assert parts == [(0, 300)]

    @pytest.mark.asyncio
    async def test_raises_on_no_match(self):
        def handler(request):
            return httpx.Response(200, text=SAMPLE_INDEX)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            with pytest.raises(ValueError, match="No index entries"):
                await fetch_index(http, "https://x.com/test.index", ["msl"])

    @pytest.mark.asyncio
    async def test_raises_on_http_error(self):
        def handler(request):
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            with pytest.raises(httpx.HTTPStatusError):
                await fetch_index(http, "https://x.com/test.index", ["2t"])


# -- _parse_multipart --

def build_multipart_body(boundary, parts_data, total=10000):
    """Build a multipart/byteranges body.

    parts_data: list of (offset, data) tuples.
    """
    body = b""
    for offset, data in parts_data:
        end = offset + len(data) - 1
        body += f"--{boundary}\r\n".encode()
        body += b"Content-Type: application/octet-stream\r\n"
        body += f"Content-Range: bytes {offset}-{end}/{total}\r\n".encode()
        body += b"\r\n"
        body += data
        body += b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return body


class MockStreamResponse:
    """Mock httpx streaming response that yields data in chunks."""

    def __init__(self, data: bytes, chunk_size: int = 0):
        self._data = data
        self._chunk_size = chunk_size  # 0 = use caller's chunk_size

    def aiter_bytes(self, chunk_size=1024):
        cs = self._chunk_size or chunk_size
        data = self._data

        async def gen():
            for i in range(0, len(data), cs):
                yield data[i:i + cs]

        return gen()


class TestParseMultipart:
    @pytest.mark.asyncio
    async def test_two_parts(self, tmp_path):
        boundary = "test_boundary_123"
        part1 = b"A" * 100
        part2 = b"B" * 50
        parts = [(0, 100), (200, 50)]

        body = build_multipart_body(boundary, [(0, part1), (200, part2)])
        response = MockStreamResponse(body)

        target = tmp_path / "test.grib2"
        with open(target, "wb") as f:
            await _parse_multipart(response, boundary, parts, f)

        assert target.read_bytes() == part1 + part2

    @pytest.mark.asyncio
    async def test_single_part(self, tmp_path):
        boundary = "b"
        data = b"X" * 200
        parts = [(500, 200)]

        body = build_multipart_body(boundary, [(500, data)])
        response = MockStreamResponse(body)

        target = tmp_path / "test.grib2"
        with open(target, "wb") as f:
            await _parse_multipart(response, boundary, parts, f)

        assert target.read_bytes() == data

    @pytest.mark.asyncio
    async def test_small_chunks(self, tmp_path):
        """Multipart parsing works even with very small chunk sizes."""
        boundary = "chunked_test"
        part1 = b"C" * 80
        part2 = b"D" * 40
        parts = [(0, 80), (200, 40)]

        body = build_multipart_body(boundary, [(0, part1), (200, part2)])
        # Force tiny chunks to stress the buffer logic
        response = MockStreamResponse(body, chunk_size=17)

        target = tmp_path / "test.grib2"
        with open(target, "wb") as f:
            await _parse_multipart(response, boundary, parts, f)

        assert target.read_bytes() == part1 + part2

    @pytest.mark.asyncio
    async def test_leading_crlf(self, tmp_path):
        """Some servers start the response with \\r\\n before the first boundary."""
        boundary = "b"
        data = b"Z" * 50
        parts = [(0, 50)]

        body = b"\r\n" + build_multipart_body(boundary, [(0, data)])
        response = MockStreamResponse(body)

        target = tmp_path / "test.grib2"
        with open(target, "wb") as f:
            await _parse_multipart(response, boundary, parts, f)

        assert target.read_bytes() == data


# -- download_parts --

class TestDownloadParts:
    @pytest.mark.asyncio
    async def test_single_range(self, tmp_path):
        """Single byte range — no multipart, just Content-Range response."""
        payload = b"GRIB_DATA_HERE"

        def handler(request):
            assert "range" in request.headers
            return httpx.Response(
                206, content=payload,
                headers={"Content-Range": "bytes 0-13/1000"},
            )

        transport = httpx.MockTransport(handler)
        target = tmp_path / "test.grib2"
        async with httpx.AsyncClient(transport=transport) as http:
            await download_parts(http, REF, [(0, 14)], target)

        assert target.read_bytes() == payload

    @pytest.mark.asyncio
    async def test_multipart_range(self, tmp_path):
        """Multiple byte ranges — multipart/byteranges response."""
        boundary = "ecmwf_boundary"
        part1 = b"A" * 100
        part2 = b"B" * 50
        body = build_multipart_body(boundary, [(0, part1), (200, part2)])

        def handler(request):
            return httpx.Response(
                206, content=body,
                headers={
                    "Content-Type": f"multipart/byteranges; boundary={boundary}",
                },
            )

        transport = httpx.MockTransport(handler)
        target = tmp_path / "test.grib2"
        async with httpx.AsyncClient(transport=transport) as http:
            await download_parts(http, REF, [(0, 100), (200, 50)], target)

        assert target.read_bytes() == part1 + part2


# -- download_step --

class TestGribRef:
    def test_url(self):
        ref = GribRef("aifs-ens", "enfo", datetime(2026, 4, 10, 0), 24, "cf")
        assert ref.url == (
            "https://data.ecmwf.int/forecasts/20260410/00z/aifs-ens/0p25/enfo/"
            "20260410000000-24h-enfo-cf.grib2"
        )

    def test_index_url(self):
        ref = GribRef("aifs-ens", "enfo", datetime(2026, 4, 10, 12), 0, "pf")
        assert ref.index_url.endswith("-pf.index")

    def test_label(self):
        ref = GribRef("aifs-ens", "enfo", datetime(2026, 4, 10, 0), 24, "cf")
        assert ref.label == "aifs-ens step=24 cf"


class TestDownloadStep:
    @pytest.mark.asyncio
    async def test_end_to_end(self, tmp_path):
        """Fetches index, then downloads byte ranges."""
        index_text = (
            '{"param": "2t", "_offset": 0, "_length": 100}\n'
            '{"param": "q", "_offset": 100, "_length": 200}\n'
            '{"param": "2d", "_offset": 400, "_length": 50}\n'
        )
        grib_part1 = b"G" * 100
        grib_part2 = b"H" * 50
        boundary = "step_test"
        multipart_body = build_multipart_body(
            boundary, [(0, grib_part1), (400, grib_part2)],
        )

        ref = GribRef("test", "enfo", datetime(2026, 4, 10, 0), 0, "cf")

        def handler(request):
            if str(request.url).endswith(".index"):
                return httpx.Response(200, text=index_text)
            return httpx.Response(
                206, content=multipart_body,
                headers={
                    "Content-Type": f"multipart/byteranges; boundary={boundary}",
                },
            )

        transport = httpx.MockTransport(handler)
        target = tmp_path / "output.grib2"
        async with httpx.AsyncClient(transport=transport) as http:
            await download_step(http, ref, ["2t", "2d"], target)

        assert target.read_bytes() == grib_part1 + grib_part2
