"""Tests for source.py — RemoteFile, EcmwfSource, and its internal download plumbing.

Pure functions tested directly. HTTP functions tested with
httpx.MockTransport and crafted multipart responses.
End-to-end EcmwfSource.download is tested with a real eccodes fixture
to verify the reencode and atomic-write behaviour.
"""

from datetime import datetime
from pathlib import Path

import eccodes
import httpx
import pytest

from ecmwf_charts.source import (
    EcmwfSource,
    RemoteFile,
    _GribRef,
    _build_range_header,
    _compress_parts,
    _download_parts,
    _download_step,
    _fetch_index,
    _parse_multipart,
    _split_parts,
)

FIXTURES = Path(__file__).parent / "fixtures"


# -- compress_parts --

class TestCompressParts:
    def test_empty(self):
        assert _compress_parts([]) == []

    def test_no_merge_needed(self):
        parts = [(0, 100), (200, 50)]
        assert _compress_parts(parts) == [(0, 100), (200, 50)]

    def test_merges_contiguous(self):
        parts = [(0, 100), (100, 50)]
        assert _compress_parts(parts) == [(0, 150)]

    def test_merges_multiple_contiguous(self):
        parts = [(0, 100), (100, 50), (150, 25)]
        assert _compress_parts(parts) == [(0, 175)]

    def test_mixed_contiguous_and_gaps(self):
        parts = [(0, 100), (100, 50), (300, 25), (325, 75)]
        assert _compress_parts(parts) == [(0, 150), (300, 100)]

    def test_sorts_by_offset(self):
        parts = [(200, 50), (0, 100)]
        assert _compress_parts(parts) == [(0, 100), (200, 50)]

    def test_sorts_then_merges(self):
        parts = [(100, 50), (0, 100)]
        assert _compress_parts(parts) == [(0, 150)]


# -- build_range_header --

class TestBuildRangeHeader:
    def test_single_part(self):
        assert _build_range_header([(0, 100)]) == "bytes=0-99"

    def test_multiple_parts(self):
        result = _build_range_header([(0, 100), (200, 50)])
        assert result == "bytes=0-99,200-249"

    def test_large_header_not_truncated(self):
        parts = [(i * 1000000, 100) for i in range(300)]
        header = _build_range_header(parts)
        assert header.startswith("bytes=")
        assert len(header) > 4000


# -- split_parts --

class TestSplitParts:
    def test_small_fits_in_one_group(self):
        parts = [(0, 100), (200, 50)]
        assert _split_parts(parts) == [parts]

    def test_splits_when_exceeds_4kb(self):
        parts = [(i * 1000000, 100) for i in range(300)]
        groups = _split_parts(parts)
        assert len(groups) > 1
        # All parts accounted for
        assert sum(len(g) for g in groups) == 300
        # Each group's header fits in 4KB
        for group in groups:
            assert len(_build_range_header(group)) <= 4000


# -- fetch_index --

SAMPLE_INDEX = (
    '{"param": "2t", "_offset": 0, "_length": 100, "step": "0", "type": "cf"}\n'
    '{"param": "q", "_offset": 100, "_length": 200, "step": "0", "type": "cf"}\n'
    '{"param": "2d", "_offset": 300, "_length": 150, "step": "0", "type": "cf"}\n'
    '{"param": "tp", "_offset": 500, "_length": 80, "step": "0", "type": "cf"}\n'
)


class TestFetchIndex:
    def test_filters_by_param(self):
        transport = httpx.MockTransport(lambda r: httpx.Response(200, text=SAMPLE_INDEX))
        with httpx.Client(transport=transport) as http:
            parts = _fetch_index(http, "https://x.com/test.index", ["2t", "2d"])
        assert parts == [(0, 100), (300, 150)]

    def test_merges_contiguous_params(self):
        transport = httpx.MockTransport(lambda r: httpx.Response(200, text=SAMPLE_INDEX))
        with httpx.Client(transport=transport) as http:
            parts = _fetch_index(http, "https://x.com/test.index", ["2t", "q"])
        assert parts == [(0, 300)]

    def test_raises_on_no_match(self):
        transport = httpx.MockTransport(lambda r: httpx.Response(200, text=SAMPLE_INDEX))
        with httpx.Client(transport=transport) as http:
            with pytest.raises(ValueError, match="No index entries"):
                _fetch_index(http, "https://x.com/test.index", ["msl"])

    def test_raises_on_http_error(self):
        transport = httpx.MockTransport(lambda r: httpx.Response(404))
        with httpx.Client(transport=transport) as http:
            with pytest.raises(httpx.HTTPStatusError):
                _fetch_index(http, "https://x.com/test.index", ["2t"])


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
        self._chunk_size = chunk_size

    def iter_bytes(self, chunk_size=1024):
        cs = self._chunk_size or chunk_size
        data = self._data
        for i in range(0, len(data), cs):
            yield data[i:i + cs]


class TestParseMultipart:
    def test_two_parts(self, tmp_path):
        boundary = "test_boundary_123"
        part1 = b"A" * 100
        part2 = b"B" * 50
        parts = [(0, 100), (200, 50)]

        body = build_multipart_body(boundary, [(0, part1), (200, part2)])
        response = MockStreamResponse(body)

        target = tmp_path / "test.grib2"
        with open(target, "wb") as f:
            _parse_multipart(response, boundary, parts, f)

        assert target.read_bytes() == part1 + part2

    def test_single_part(self, tmp_path):
        boundary = "b"
        data = b"X" * 200
        parts = [(500, 200)]

        body = build_multipart_body(boundary, [(500, data)])
        response = MockStreamResponse(body)

        target = tmp_path / "test.grib2"
        with open(target, "wb") as f:
            _parse_multipart(response, boundary, parts, f)

        assert target.read_bytes() == data

    def test_small_chunks(self, tmp_path):
        """Multipart parsing works even with very small chunk sizes."""
        boundary = "chunked_test"
        part1 = b"C" * 80
        part2 = b"D" * 40
        parts = [(0, 80), (200, 40)]

        body = build_multipart_body(boundary, [(0, part1), (200, part2)])
        response = MockStreamResponse(body, chunk_size=17)

        target = tmp_path / "test.grib2"
        with open(target, "wb") as f:
            _parse_multipart(response, boundary, parts, f)

        assert target.read_bytes() == part1 + part2

    def test_leading_crlf(self, tmp_path):
        """Some servers start the response with \\r\\n before the first boundary."""
        boundary = "b"
        data = b"Z" * 50
        parts = [(0, 50)]

        body = b"\r\n" + build_multipart_body(boundary, [(0, data)])
        response = MockStreamResponse(body)

        target = tmp_path / "test.grib2"
        with open(target, "wb") as f:
            _parse_multipart(response, boundary, parts, f)

        assert target.read_bytes() == data


# -- download_parts --

class TestDownloadParts:
    def test_single_range(self, tmp_path):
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
        with httpx.Client(transport=transport) as http:
            _download_parts(http, "http://fake/test.grib2", [(0, 14)], target)

        assert target.read_bytes() == payload

    def test_multipart_range(self, tmp_path):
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
        with httpx.Client(transport=transport) as http:
            _download_parts(http, "http://fake/test.grib2", [(0, 100), (200, 50)], target)

        assert target.read_bytes() == part1 + part2


# -- EcmwfSource URL generation --

class TestEcmwfSourceUrls:
    def test_aifs_ens_cf(self):
        source = EcmwfSource("aifs-ens", "enfo", ["cf", "pf"], ["2t"])
        files = source.files_for_run(datetime(2026, 4, 10, 0), [0])
        cf = next(f for f in files if f.member_type == "cf")
        assert cf.url == (
            "https://data.ecmwf.int/forecasts/20260410/00z/aifs-ens/0p25/enfo/"
            "20260410000000-0h-enfo-cf.grib2"
        )

    def test_step_and_member_type_in_relative_path(self):
        source = EcmwfSource("aifs-ens", "enfo", ["cf", "pf"], ["2t"])
        files = source.files_for_run(datetime(2026, 4, 10, 12), [24])
        cf = next(f for f in files if f.member_type == "cf")
        assert cf.relative_path == "cf_024.grib2"
        assert cf.step == 24

    def test_publication_order(self):
        source = EcmwfSource("aifs-ens", "enfo", ["cf", "pf"], ["2t"])
        files = source.files_for_run(datetime(2026, 4, 10, 0), [0, 6])
        order = [(f.step, f.member_type) for f in files]
        assert order == [(0, "cf"), (0, "pf"), (6, "cf"), (6, "pf")]

    def test_stream_per_hour(self):
        source = EcmwfSource("ifs", {0: "oper", 6: "scda"}, ["fc"], ["2t"])
        files_00z = source.files_for_run(datetime(2026, 4, 10, 0), [0])
        files_06z = source.files_for_run(datetime(2026, 4, 10, 6), [0])
        assert "/oper/" in files_00z[0].url
        assert "/scda/" in files_06z[0].url


# -- _download_step --

class TestDownloadStep:
    def test_end_to_end(self, tmp_path):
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

        url = (
            "https://data.ecmwf.int/forecasts/20260410/00z/test/0p25/enfo/"
            "20260410000000-0h-enfo-cf.grib2"
        )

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
        with httpx.Client(transport=transport) as http:
            _download_step(http, url, ["2t", "2d"], target)

        assert target.read_bytes() == grib_part1 + grib_part2


# -- EcmwfSource.download end-to-end --

def _build_ecmwf_index(fixture_path: Path) -> str:
    """Build a matching .index document for a real GRIB fixture."""
    lines = []
    offset = 0
    with open(fixture_path, "rb") as f:
        while (msgid := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                param = eccodes.codes_get(msgid, "shortName")
                msg_bytes = eccodes.codes_get_message(msgid)
                length = len(msg_bytes)
                lines.append(
                    f'{{"param": "{param}", "_offset": {offset}, "_length": {length}}}'
                )
                offset += length
            finally:
                eccodes.codes_release(msgid)
    return "\n".join(lines) + "\n"


class TestEcmwfSourceDownload:
    """End-to-end: serve a real CCSDS GRIB over mock HTTP, verify EcmwfSource
    downloads, reencodes to grid_simple, writes atomically, and cleans up tmp."""

    def _mock_http(self, index_text: str, grib_bytes: bytes):
        """Serve index on *.index URLs, grib bytes (or byte-range slices) otherwise."""
        def handler(request):
            if str(request.url).endswith(".index"):
                return httpx.Response(200, text=index_text)

            # Honour the Range header and return the requested slice(s).
            range_hdr = request.headers.get("range", "")
            assert range_hdr.startswith("bytes=")
            spec = range_hdr[len("bytes="):]
            ranges = []
            for part in spec.split(","):
                start, end = part.split("-")
                ranges.append((int(start), int(end)))

            if len(ranges) == 1:
                start, end = ranges[0]
                return httpx.Response(
                    206, content=grib_bytes[start:end + 1],
                    headers={"Content-Range": f"bytes {start}-{end}/{len(grib_bytes)}"},
                )

            boundary = "test_boundary"
            body = b""
            for start, end in ranges:
                body += f"--{boundary}\r\n".encode()
                body += b"Content-Type: application/octet-stream\r\n"
                body += f"Content-Range: bytes {start}-{end}/{len(grib_bytes)}\r\n".encode()
                body += b"\r\n"
                body += grib_bytes[start:end + 1]
                body += b"\r\n"
            body += f"--{boundary}--\r\n".encode()
            return httpx.Response(
                206, content=body,
                headers={"Content-Type": f"multipart/byteranges; boundary={boundary}"},
            )

        return httpx.MockTransport(handler)

    def test_downloads_reencodes_and_cleans_tmp(self, tmp_path):
        fixture = FIXTURES / "cf_000_ccsds.grib2"
        grib_bytes = fixture.read_bytes()
        index_text = _build_ecmwf_index(fixture)

        # Sanity: the fixture really is CCSDS so we're exercising a reencode,
        # not just watching a grid_simple file stay grid_simple.
        with open(fixture, "rb") as f:
            msgid = eccodes.codes_grib_new_from_file(f)
            assert eccodes.codes_get(msgid, "packingType") == "grid_ccsds"
            eccodes.codes_release(msgid)

        source = EcmwfSource("aifs-ens", "enfo", ["cf"], ["2t", "2d"])
        file = source.files_for_run(datetime(2026, 4, 10, 0), [0])[0]
        target = tmp_path / "cf_000.grib2"
        tmp = target.with_suffix(".tmp")

        with httpx.Client(transport=self._mock_http(index_text, grib_bytes)) as http:
            source.download(http, file, target)

        # Target exists and tmp was cleaned up
        assert target.exists()
        assert not tmp.exists()

        # All messages reencoded to grid_simple
        with open(target, "rb") as f:
            count = 0
            while (msgid := eccodes.codes_grib_new_from_file(f)) is not None:
                try:
                    assert eccodes.codes_get(msgid, "packingType") == "grid_simple"
                    count += 1
                finally:
                    eccodes.codes_release(msgid)
        assert count == 2  # 2t + 2d, 1 member

    def test_download_failure_cleans_tmp(self, tmp_path):
        """If the download raises, the tmp file must be removed."""
        def handler(request):
            if str(request.url).endswith(".index"):
                return httpx.Response(500)
            return httpx.Response(500)

        source = EcmwfSource("aifs-ens", "enfo", ["cf"], ["2t"])
        file = source.files_for_run(datetime(2026, 4, 10, 0), [0])[0]
        target = tmp_path / "cf_000.grib2"
        tmp = target.with_suffix(".tmp")

        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            with pytest.raises(httpx.HTTPStatusError):
                source.download(http, file, target)

        assert not tmp.exists()
        assert not target.exists()
