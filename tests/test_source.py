"""Tests for source.py — RemoteFile, ECMWFSource, and its internal download plumbing.

Pure functions tested directly. HTTP functions tested with
httpx.MockTransport and crafted multipart responses.
End-to-end ECMWFSource.download is tested with a real eccodes fixture
to verify the reencode and atomic-write behaviour.
"""

import bz2
from datetime import datetime
from pathlib import Path

import eccodes
import httpx
import pytest

from ecmwf_charts.cmc import CMCSource
from ecmwf_charts.cmc.sources import LogMatch as CMCLogMatch
from ecmwf_charts.dwd import DWDSource, _fetch_bz2
from ecmwf_charts.ecmwf import (
    ECMWFSource,
    _GribRef,
    _build_range_header,
    _compress_parts,
    _download_parts,
    _download_step,
    _fetch_index,
    _parse_multipart,
    _split_parts,
)
from ecmwf_charts.source import RemoteFile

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
    '{"param": "2t", "levtype": "sfc", "_offset": 0, "_length": 100, "step": "0", "type": "cf"}\n'
    '{"param": "q",  "levtype": "pl", "levelist": "850", "_offset": 100, "_length": 200, "step": "0", "type": "cf"}\n'
    '{"param": "2d", "levtype": "sfc", "_offset": 300, "_length": 150, "step": "0", "type": "cf"}\n'
    '{"param": "tp", "levtype": "sfc", "_offset": 500, "_length": 80, "step": "0", "type": "cf"}\n'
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
            parts = _fetch_index(http, "https://x.com/test.index", ["2t", "q@850hPa"])
        assert parts == [(0, 300)]

    def test_raises_on_no_match(self):
        transport = httpx.MockTransport(lambda r: httpx.Response(200, text=SAMPLE_INDEX))
        with httpx.Client(transport=transport) as http:
            with pytest.raises(ValueError, match="No index entries"):
                _fetch_index(http, "https://x.com/test.index", ["tcwv"])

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


class TestParseIndexLinesPressureLevels:
    """``_parse_index_lines`` selects byte ranges from an ECMWF .index
    document. For pressure-level ``@``-coded params it must match by
    (param, levelist) — picking ``t`` at level 850 only, not every
    level of t. For flat WMO IDs it matches by short alone since those
    aren't on pressure levels."""

    def _idx_line(self, *, param, levtype, offset, length, **extra):
        import json
        d = {"param": param, "levtype": levtype,
             "_offset": offset, "_length": length}
        d.update(extra)
        return json.dumps(d)

    def test_at_code_matches_only_specified_level(self):
        from ecmwf_charts.ecmwf import _parse_index_lines
        text = "\n".join([
            self._idx_line(param="t", levtype="pl", levelist="850", offset=100, length=10),
            self._idx_line(param="t", levtype="pl", levelist="500", offset=200, length=10),
            self._idx_line(param="t", levtype="pl", levelist="50",  offset=300, length=10),
        ])
        assert _parse_index_lines(text, ["t@850hPa"]) == [(100, 10)]

    def test_flat_wmo_id_matches_sfc_levtype(self):
        from ecmwf_charts.ecmwf import _parse_index_lines
        text = "\n".join([
            self._idx_line(param="tcwv", levtype="sfc", offset=100, length=10),
            self._idx_line(param="t",    levtype="pl",  levelist="850", offset=200, length=10),
        ])
        assert _parse_index_lines(text, ["tcwv"]) == [(100, 10)]

    def test_mixed_flat_and_at_codes(self):
        from ecmwf_charts.ecmwf import _parse_index_lines
        text = "\n".join([
            self._idx_line(param="2t",   levtype="sfc", offset=100, length=10),
            self._idx_line(param="t",    levtype="pl",  levelist="850", offset=200, length=10),
            self._idx_line(param="t",    levtype="pl",  levelist="500", offset=300, length=10),
        ])
        result = _parse_index_lines(text, ["2t", "t@850hPa"])
        assert sorted(result) == [(100, 10), (200, 10)]


# -- ECMWFSource URL generation --

class TestECMWFSourceUrls:
    def test_aifs_ens_cf(self, mock_office):
        source = ECMWFSource(mock_office(), "aifs-ens", "enfo", ["cf", "pf"], ["2t"])
        files = source.files_for_run(datetime(2026, 4, 10, 0), [0])
        cf = next(f for f in files if f.member_type == "cf")
        assert cf.url == (
            "https://data.ecmwf.int/forecasts/20260410/00z/aifs-ens/0p25/enfo/"
            "20260410000000-0h-enfo-cf.grib2"
        )

    def test_step_and_member_type_in_relative_path(self, mock_office):
        source = ECMWFSource(mock_office(), "aifs-ens", "enfo", ["cf", "pf"], ["2t"])
        files = source.files_for_run(datetime(2026, 4, 10, 12), [24])
        cf = next(f for f in files if f.member_type == "cf")
        assert cf.relative_path == "cf_024.grib2"

    def test_publication_order(self, mock_office):
        source = ECMWFSource(mock_office(), "aifs-ens", "enfo", ["cf", "pf"], ["2t"])
        files = source.files_for_run(datetime(2026, 4, 10, 0), [0, 6])
        order = [(f.relative_path, f.member_type) for f in files]
        assert order == [
            ("cf_000.grib2", "cf"), ("pf_000.grib2", "pf"),
            ("cf_006.grib2", "cf"), ("pf_006.grib2", "pf"),
        ]

    def test_stream_per_hour(self, mock_office):
        source = ECMWFSource(mock_office(), "ifs", {0: "oper", 6: "scda"}, ["fc"], ["2t"])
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


# -- ECMWFSource.download end-to-end --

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


class TestECMWFSourceDownloadFallback:
    """The data.ecmwf.int fallback path — exercised when the S3 mirror
    returns NoSuchKey (the bucket is empty by default via conftest's
    autouse moto fixture, so source.download falls through to _fetch_plain
    against the httpx MockTransport handler)."""

    def test_fallback_pulls_full_file_in_single_get(self, tmp_path, s3, mock_office):
        """When S3 hasn't replicated yet, the fallback issues a single full
        GET to data.ecmwf.int — no .index probe, no Range header. The
        conversion-time expected_params filter drops unwanted params."""
        fixture = FIXTURES / "cf_000_ccsds.grib2"
        grib_bytes = fixture.read_bytes()

        requests_made: list[httpx.Request] = []

        def handler(request):
            requests_made.append(request)
            return httpx.Response(200, content=grib_bytes)

        office = mock_office(handler=handler)
        source = ECMWFSource(office=office, model="aifs-ens", stream="enfo",
                             member_types=["cf"], params=["2t", "2d"])
        file = source.files_for_run(datetime(2026, 4, 10, 0), [0])[0]
        target = tmp_path / "cf_000.grib2"
        source.download(file, target)

        # Exactly one request, to data.ecmwf.int's .grib2 URL, no Range header.
        assert len(requests_made) == 1
        assert "data.ecmwf.int" in str(requests_made[0].url)
        assert str(requests_made[0].url).endswith(".grib2")
        assert "range" not in {k.lower() for k in requests_made[0].headers}
        assert target.read_bytes() == grib_bytes
        # And the downloaded file is a readable GRIB with the expected messages
        with open(target, "rb") as f:
            count = 0
            while (msgid := eccodes.codes_grib_new_from_file(f)) is not None:
                count += 1
                eccodes.codes_release(msgid)
        assert count == 2  # 2t + 2d, 1 member

    def test_fallback_failure_leaves_no_target(self, tmp_path, s3, mock_office):
        """When the fallback download itself fails (500), no file (and no
        .tmp) is left on disk — atomic-write semantics preserved across
        the S3 → httpx fallthrough."""
        def handler(request):
            return httpx.Response(500)

        office = mock_office(handler=handler)
        source = ECMWFSource(office=office, model="aifs-ens", stream="enfo",
                             member_types=["cf"], params=["2t"])
        file = source.files_for_run(datetime(2026, 4, 10, 0), [0])[0]
        target = tmp_path / "cf_000.grib2"

        with pytest.raises(httpx.HTTPStatusError):
            source.download(file, target)

        assert not target.exists()
        assert not target.with_suffix(target.suffix + ".tmp").exists()


class TestECMWFSourceS3Mirror:
    """ECMWFSource.download prefers the ecmwf-forecasts S3 mirror (boto3 +
    adaptive retry) and falls back to data.ecmwf.int when S3 hasn't
    replicated yet.

    Strategy per member_type:
      - single-member files (fc, cf) → S3 full-file GET (small)
      - ensemble files (ef, pf)      → S3 parallel single-range GETs
                                       (~228 MB selection out of ~6 GB file)

    Tests opt into the `s3` fixture (conftest), which spins up moto's
    in-memory S3 mock with an empty ecmwf-forecasts bucket configured for
    public-read — real boto3 calls, real S3 response shape including
    NoSuchKey on missing objects, no network traffic.
    """

    def _key(self, file):
        return file.url.removeprefix("https://data.ecmwf.int/forecasts/")

    def test_single_member_uses_s3_full_file(self, tmp_path, s3, mock_office):
        """fc/cf files are small (one member); single full-file get_object."""
        grib_bytes = b"GRIB-single-bytes"
        office = mock_office()
        source = ECMWFSource(office=office, model="aifs-single", stream="oper",
                             member_types=["fc"], params=["2t"])
        file = source.files_for_run(datetime(2026, 4, 10, 0), [0])[0]
        s3.put_object(Bucket="ecmwf-forecasts", Key=self._key(file), Body=grib_bytes)

        target = tmp_path / "fc_000.grib2"
        source.download(file, target)
        assert target.read_bytes() == grib_bytes

    def test_ensemble_uses_s3_byterange(self, tmp_path, s3, mock_office):
        """ef/pf files are huge — fetch .index, select param ranges, parallel
        single-range GETs, concat (GRIB messages self-contained, order
        irrelevant)."""
        # Build a 2000-byte object with known bytes at the offsets we'll select
        full = bytearray(2000)
        full[0:150] = b"A" * 150     # "2t" (two contiguous index entries that coalesce)
        full[500:700] = b"B" * 200   # "2d"
        full[1000:1999] = b"Z" * 999  # ignored param — must not appear in output
        index = (
            '{"param": "2t", "_offset": 0,   "_length": 100}\n'
            '{"param": "2t", "_offset": 100, "_length": 50}\n'
            '{"param": "2d", "_offset": 500, "_length": 200}\n'
            '{"param": "ignored", "_offset": 1000, "_length": 999}\n'
        )
        office = mock_office()
        source = ECMWFSource(office=office, model="ifs", stream="enfo",
                             member_types=["ef"], params=["2t", "2d"])
        file = source.files_for_run(datetime(2026, 4, 10, 0), [0])[0]
        key = self._key(file)
        s3.put_object(Bucket="ecmwf-forecasts", Key=key, Body=bytes(full))
        s3.put_object(Bucket="ecmwf-forecasts",
                      Key=key.replace(".grib2", ".index"),
                      Body=index.encode())

        target = tmp_path / "ef_000.grib2"
        source.download(file, target)

        out = target.read_bytes()
        assert len(out) == 150 + 200
        assert out.count(b"A") == 150
        assert out.count(b"B") == 200
        assert b"Z" not in out

    def test_falls_back_when_s3_index_present_but_body_missing(self, tmp_path, s3, mock_office):
        """The .index file replicates to S3 before the .grib2 body does --
        a real publication race we see on fresh runs. Without the fix, the
        byterange path catches NoSuchKey on the index but propagates it
        from each body range GET, exhausting ingester retries instead of
        falling back to the ECMWF origin."""
        ecmwf_bytes = b"x" * 200_000  # plausible ef/pf-shaped payload
        def handler(request):
            assert "data.ecmwf.int" in str(request.url)
            return httpx.Response(200, content=ecmwf_bytes)

        office = mock_office(handler=handler)
        source = ECMWFSource(office=office, model="ifs", stream="enfo",
                             member_types=["ef"], params=["2t"])
        file = source.files_for_run(datetime(2026, 4, 10, 0), [0])[0]
        key = self._key(file)

        # Index landed in S3 but body is still missing on the mirror.
        s3.put_object(
            Bucket="ecmwf-forecasts",
            Key=key.replace(".grib2", ".index"),
            Body=b'{"param": "2t", "_offset": 0, "_length": 100}\n',
        )

        target = tmp_path / "ef_000.grib2"
        source.download(file, target)

        # The httpx fallback served the body, not the absent S3 mirror.
        assert target.read_bytes() == ecmwf_bytes

    def test_falls_back_to_ecmwf_when_s3_returns_404(self, tmp_path, s3, mock_office):
        """S3 mirror hasn't replicated yet (empty bucket → NoSuchKey) → fall
        back to httpx against data.ecmwf.int."""
        ecmwf_bytes = b"data-ecmwf-int-bytes"
        def handler(request):
            assert "data.ecmwf.int" in str(request.url)
            return httpx.Response(200, content=ecmwf_bytes)

        office = mock_office(handler=handler)
        source = ECMWFSource(office=office, model="aifs-single", stream="oper",
                             member_types=["fc"], params=["2t"])
        file = source.files_for_run(datetime(2026, 4, 10, 0), [0])[0]
        target = tmp_path / "fc_000.grib2"

        source.download(file, target)

        assert target.read_bytes() == ecmwf_bytes

    def test_s3_mid_stream_failure_leaves_no_target(self, tmp_path, monkeypatch, mock_office):
        """If the S3 download raises after the .tmp file has been opened
        (mid-stream iter_chunks error), the .tmp is cleaned up — atomic-write
        semantics preserved on the S3 path. The byterange path uses the same
        try/finally shape; testing the full-file path is the canary."""
        from unittest.mock import MagicMock
        from ecmwf_charts import ecmwf

        def raising_chunks(chunk_size):
            yield b"partial-bytes"
            raise RuntimeError("simulated network failure")

        body = MagicMock()
        body.iter_chunks.side_effect = raising_chunks
        monkeypatch.setattr(
            ecmwf._s3, "get_object",
            lambda **kw: {"Body": body, "ContentLength": 1024},
        )

        office = mock_office()
        source = ECMWFSource(office=office, model="aifs-single", stream="oper",
                             member_types=["fc"], params=["2t"])
        file = source.files_for_run(datetime(2026, 4, 10, 0), [0])[0]
        target = tmp_path / "fc_000.grib2"

        with pytest.raises(RuntimeError):
            source.download(file, target)

        assert not target.exists()
        assert not target.with_suffix(target.suffix + ".tmp").exists()


# -- DWDSource --

class TestDWDSourceUrls:
    """files_for_run URL pattern, ordering, member_type stamping, and
    the WMO→DWD param name translation applied at the URL boundary."""

    def test_forecast_url_icon_d2_single(self, mock_office):
        source = DWDSource(mock_office(), "icon-d2", "fc", ["2t"])
        file = source.files_for_run(datetime(2026, 4, 13, 0), [6])[0]
        assert file.url == (
            "https://opendata.dwd.de/weather/nwp/icon-d2/grib/00/t_2m/"
            "icon-d2_germany_icosahedral_single-level_2026041300_006_2d_t_2m.grib2.bz2"
        )

    def test_forecast_url_icon_d2_eps(self, mock_office):
        source = DWDSource(mock_office(), "icon-d2-eps", "pf", ["2t"])
        file = source.files_for_run(datetime(2026, 4, 13, 12), [0])[0]
        assert file.url == (
            "https://opendata.dwd.de/weather/nwp/icon-d2-eps/grib/12/t_2m/"
            "icon-d2-eps_germany_icosahedral_single-level_2026041312_000_2d_t_2m.grib2.bz2"
        )

    def test_forecast_url_icon_global_deterministic(self, mock_office):
        """ICON global: ``global`` domain, no ``_2d_`` infix, uppercase
        filename param."""
        source = DWDSource(
            mock_office(), "icon", "fc", ["2t"],
            domain="global", filename_param_case="upper",
            legacy_d2_infix=False,
        )
        file = source.files_for_run(datetime(2026, 5, 17, 0), [0])[0]
        assert file.url == (
            "https://opendata.dwd.de/weather/nwp/icon/grib/00/t_2m/"
            "icon_global_icosahedral_single-level_2026051700_000_T_2M.grib2.bz2"
        )

    def test_forecast_url_icon_eu_regular_lat_lon(self, mock_office):
        """ICON-EU: regular-lat-lon grid (post-processed), ``europe``
        domain, uppercase filename param."""
        source = DWDSource(
            mock_office(), "icon-eu", "fc", ["2t"],
            domain="europe", grid_layout="regular-lat-lon",
            filename_param_case="upper", legacy_d2_infix=False,
        )
        file = source.files_for_run(datetime(2026, 5, 17, 0), [12])[0]
        assert file.url == (
            "https://opendata.dwd.de/weather/nwp/icon-eu/grib/00/t_2m/"
            "icon-eu_europe_regular-lat-lon_single-level_2026051700_012_T_2M.grib2.bz2"
        )

    def test_forecast_url_icon_eu_eps_ensemble(self, mock_office):
        """ICON-EU-EPS: icosahedral europe, lowercase filename param,
        no legacy infix."""
        source = DWDSource(
            mock_office(), "icon-eu-eps", "pf", ["10u"],
            domain="europe", legacy_d2_infix=False,
        )
        file = source.files_for_run(datetime(2026, 5, 17, 6), [0])[0]
        assert file.url == (
            "https://opendata.dwd.de/weather/nwp/icon-eu-eps/grib/06/u_10m/"
            "icon-eu-eps_europe_icosahedral_single-level_2026051706_000_u_10m.grib2.bz2"
        )

    def test_url_translates_wmo_shortname_to_dwd_path(self, mock_office):
        """WMO ``10u`` must map to DWD ``u_10m`` in both the path segment and
        the filename — the rest of the system only speaks WMO."""
        source = DWDSource(mock_office(), "icon-d2", "fc", ["10u", "tcc"])
        urls = [f.url for f in source.files_for_run(datetime(2026, 4, 13, 0), [0])]
        assert "/u_10m/" in urls[0]
        assert "_u_10m.grib2.bz2" in urls[0]
        assert "/clct/" in urls[1]
        assert "_clct.grib2.bz2" in urls[1]

    def test_relative_path_prefixed_by_member_type(self, mock_office):
        """Both icon-d2 and icon-d2-eps share model='icon-d2' in the store;
        member_type in the filename prevents on-disk collisions between the
        deterministic and ensemble products at the same (step, param)."""
        single = DWDSource(mock_office(), "icon-d2", "fc", ["2t"])
        ens = DWDSource(mock_office(), "icon-d2-eps", "pf", ["2t"])
        single_file = single.files_for_run(datetime(2026, 4, 13, 0), [24])[0]
        ens_file = ens.files_for_run(datetime(2026, 4, 13, 0), [24])[0]
        assert single_file.relative_path == "fc_2t_024.grib2"
        assert ens_file.relative_path == "pf_2t_024.grib2"
        assert single_file.relative_path != ens_file.relative_path

    def test_publication_order_step_first_param_second(self, mock_office):
        """DWD publishes all params of a step together; iterating step-major
        keeps the scheduler's sequential cursor aligned with upload order."""
        source = DWDSource(mock_office(), "icon-d2", "fc", ["2t", "2d", "tp"])
        files = source.files_for_run(datetime(2026, 4, 13, 0), [0, 1, 2])
        # Expect step 0 × 3 params, then step 1 × 3 params, then step 2.
        # Relative path encodes step; ordering reflects the iteration shape.
        steps_in_relative_path = [
            int(f.relative_path.rsplit("_", 1)[-1].removesuffix(".grib2"))
            for f in files
        ]
        assert steps_in_relative_path == [0, 0, 0, 1, 1, 1, 2, 2, 2]
        # Within a step, params appear in config order (URL path has /<dwd>/).
        assert [f.url for f in files[:3]] == [
            "https://opendata.dwd.de/weather/nwp/icon-d2/grib/00/t_2m/"
            "icon-d2_germany_icosahedral_single-level_2026041300_000_2d_t_2m.grib2.bz2",
            "https://opendata.dwd.de/weather/nwp/icon-d2/grib/00/td_2m/"
            "icon-d2_germany_icosahedral_single-level_2026041300_000_2d_td_2m.grib2.bz2",
            "https://opendata.dwd.de/weather/nwp/icon-d2/grib/00/tot_prec/"
            "icon-d2_germany_icosahedral_single-level_2026041300_000_2d_tot_prec.grib2.bz2",
        ]

    def test_member_type_stamped_on_every_remote_file(self, mock_office):
        source = DWDSource(mock_office(), "icon-d2-eps", "pf", ["2t", "2d"])
        files = source.files_for_run(datetime(2026, 4, 13, 0), [0, 6])
        assert {f.member_type for f in files} == {"pf"}


class TestDWDSourceDownload:
    """End-to-end DWDSource.download via _fetch_bz2 — atomic write, tmp cleanup."""

    def test_download_writes_target(self, tmp_path, mock_office):
        original = b"icon-d2-grib2-bytes"
        compressed = bz2.compress(original)
        office = mock_office(handler=lambda r: httpx.Response(200, content=compressed))
        source = DWDSource(office, "icon-d2", "fc", ["2t"])
        file = source.files_for_run(datetime(2026, 4, 13, 0), [0])[0]
        target = tmp_path / file.relative_path

        source.download(file, target)

        assert target.read_bytes() == original

    def test_tmp_cleaned_on_error(self, tmp_path, mock_office):
        office = mock_office(handler=lambda r: httpx.Response(500))
        source = DWDSource(office, "icon-d2", "fc", ["2t"])
        file = source.files_for_run(datetime(2026, 4, 13, 0), [0])[0]
        target = tmp_path / file.relative_path

        with pytest.raises(httpx.HTTPStatusError):
            source.download(file, target)

        assert not target.exists()
        assert not target.with_suffix(target.suffix + ".tmp").exists()


# -- DWDSource.path_to_remote_file --

class TestDWDSourcePathToRemoteFile:
    """Inverse of files_for_run: given a published alda.log path, recognise
    if it belongs to this source and return a LogMatch carrying the parsed
    init_time and a RemoteFile bit-identical to what files_for_run would
    have produced for the same (init_time, step, param).

    Critical invariant: the URL on the returned RemoteFile must match what
    files_for_run produces, so dedup via is_source_registered(url) works
    consistently between the reactive flow and the rebuild flow.
    """

    def test_parses_valid_icon_d2_path(self, mock_office):
        from ecmwf_charts.dwd.sources import LogMatch
        source = DWDSource(mock_office(), "icon-d2", "fc", ["2t"])
        path = (
            "nwp/icon-d2/grib/00/t_2m/"
            "icon-d2_germany_icosahedral_single-level_2026041300_006_2d_t_2m.grib2.bz2"
        )
        match = source.path_to_remote_file(path)
        assert isinstance(match, LogMatch)
        assert match.init_time == datetime(2026, 4, 13, 0)
        assert match.file.relative_path == "fc_2t_006.grib2"
        assert match.file.member_type == "fc"
        assert match.file.expected_params == frozenset({"2t"})

    def test_parses_icon_d2_eps_path(self, mock_office):
        """icon-d2-eps shares the path scheme but uses the eps endpoint and
        member_type=pf. Same DWDSource class, different config."""
        source = DWDSource(mock_office(), "icon-d2-eps", "pf", ["2t"])
        path = (
            "nwp/icon-d2-eps/grib/12/t_2m/"
            "icon-d2-eps_germany_icosahedral_single-level_2026041312_000_2d_t_2m.grib2.bz2"
        )
        match = source.path_to_remote_file(path)
        assert match is not None
        assert match.init_time == datetime(2026, 4, 13, 12)
        assert match.file.member_type == "pf"
        assert match.file.relative_path == "pf_2t_000.grib2"

    def test_returns_none_for_wrong_endpoint(self, mock_office):
        """A source for icon-d2 must not claim icon-d2-eps paths and vice
        versa, even though they share the same scheme."""
        det = DWDSource(mock_office(), "icon-d2", "fc", ["2t"])
        ens_path = (
            "nwp/icon-d2-eps/grib/00/t_2m/"
            "icon-d2-eps_germany_icosahedral_single-level_2026041300_006_2d_t_2m.grib2.bz2"
        )
        assert det.path_to_remote_file(ens_path) is None

    def test_returns_none_for_unrelated_param(self, mock_office):
        """A source configured with only {2t} must not match a u_10m path."""
        source = DWDSource(mock_office(), "icon-d2", "fc", ["2t"])
        path = (
            "nwp/icon-d2/grib/00/u_10m/"
            "icon-d2_germany_icosahedral_single-level_2026041300_006_2d_u_10m.grib2.bz2"
        )
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_unrelated_path_shapes(self, mock_office):
        """Radar, satellite, v1, gibberish — none of these match the DWDSource
        scheme. Path parser must be strict to its scheme."""
        source = DWDSource(mock_office(), "icon-d2", "fc", ["2t"])
        assert source.path_to_remote_file("radar/sites/something.hd5") is None
        assert source.path_to_remote_file(
            "v1/m/icon-d2-ruc/p/T_2M/r/2026-04-13T00:00/s/PT006H00M.grib2"
        ) is None
        assert source.path_to_remote_file("not a path at all") is None
        assert source.path_to_remote_file("") is None

    def test_round_trip_with_files_for_run(self, mock_office):
        """For every file produced by files_for_run, stripping the URL prefix
        and feeding the path back into path_to_remote_file recovers the same
        init_time and an equal RemoteFile. Guards against drift between the
        URL builder and the path parser."""
        source = DWDSource(mock_office(), "icon-d2", "fc", ["2t", "10u", "tcc"])
        init = datetime(2026, 4, 13, 0)
        steps = [0, 6, 24, 48]
        for original in source.files_for_run(init, steps):
            path = original.url.removeprefix("https://opendata.dwd.de/weather/")
            match = source.path_to_remote_file(path)
            assert match is not None, f"Failed to parse {path}"
            assert match.init_time == init
            assert match.file == original

    def test_returns_none_for_unparseable_timestamp(self, mock_office):
        """A path whose 10-digit timestamp field is not a valid date (e.g.
        month=99) must return None rather than crashing on ValueError."""
        source = DWDSource(mock_office(), "icon-d2", "fc", ["2t"])
        # 2026-99-99 99 is shaped like the regex but is not a real datetime
        path = (
            "nwp/icon-d2/grib/00/t_2m/"
            "icon-d2_germany_icosahedral_single-level_2026999999_006_2d_t_2m.grib2.bz2"
        )
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_inconsistent_directory_hour(self, mock_office):
        """The directory hh and the timestamp's hour are redundant in DWD's
        scheme. If they disagree, the path is malformed; return None rather
        than silently trusting one over the other."""
        source = DWDSource(mock_office(), "icon-d2", "fc", ["2t"])
        # Directory says hh=12 but timestamp says 00z
        path = (
            "nwp/icon-d2/grib/12/t_2m/"
            "icon-d2_germany_icosahedral_single-level_2026041300_006_2d_t_2m.grib2.bz2"
        )
        assert source.path_to_remote_file(path) is None


# -- CMCSource.path_to_remote_file --

def _make_gdps_source(office, params):
    """GDPS-configured CMCSource: 15 km deterministic, single-member."""
    return CMCSource(
        office, params,
        endpoint="model_gem_global/15km/grib2/lat_lon",
        filename_prefix="CMC_glb",
        grid_string="latlon.15x.15",
        binding_steps=list(range(0, 241, 3)),
        member_type="fc",
    )


def _make_geps_source(office, params):
    """GEPS-configured CMCSource: 0.5° ensemble, 21 members per allmbrs file.
    Step list covers the extended Mon/Thu 00Z horizon -- non-extended runs
    publish a strict subset, so binding to the larger union is harmless."""
    extended_steps = list(range(0, 193, 3)) + list(range(198, 937, 6))
    return CMCSource(
        office, params,
        endpoint="ensemble/geps/grib2/raw",
        filename_prefix="CMC_geps-raw",
        grid_string="latlon0p5x0p5",
        binding_steps=extended_steps,
        filename_suffix="_allmbrs",
        member_type="ef",
    )


class TestCMCSourcePathToRemoteFile:
    """Inverse of files_for_run for CMC's MSC Datamart scheme. Given a
    published AMQP path, recognise if it belongs to this source and
    return a LogMatch carrying the parsed init_time and a RemoteFile.

    CMC publishes per-(param, level, step) files under
    ``{YYYYMMDD}/WXO-DD/model_gem_global/15km/grib2/lat_lon/{HH}/{step:03d}/``
    with filenames carrying their own (param, leveltype, level, init,
    step) metadata. The parser cross-checks the directory cycle hour
    against the filename's init timestamp and rejects mismatches.
    """

    _GDPS_PARAMS = [
        "2t", "2d", "10u", "10v", "tp", "tcc",
        "t@850hPa", "u@850hPa", "v@850hPa", "q@850hPa", "r@850hPa",
        "t@700hPa", "u@700hPa", "v@700hPa", "q@700hPa", "r@700hPa",
    ]

    def test_parses_surface_2t_path(self, mock_office):
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        path = (
            "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/003/"
            "CMC_glb_TMP_TGL_2_latlon.15x.15_2026052000_P003.grib2"
        )
        match = source.path_to_remote_file(path)
        assert isinstance(match, CMCLogMatch)
        assert match.init_time == datetime(2026, 5, 20, 0)
        assert match.file.relative_path == "fc_2t_003.grib2"
        assert match.file.member_type == "fc"
        assert match.file.expected_params == frozenset({"2t"})
        assert match.file.url.endswith(path)

    def test_parses_pressure_level_t850_path(self, mock_office):
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        path = (
            "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/12/024/"
            "CMC_glb_TMP_ISBL_850_latlon.15x.15_2026052012_P024.grib2"
        )
        match = source.path_to_remote_file(path)
        assert match is not None
        assert match.init_time == datetime(2026, 5, 20, 12)
        assert match.file.relative_path == "fc_t@850hPa_024.grib2"
        assert match.file.expected_params == frozenset({"t@850hPa"})

    def test_parses_pressure_level_at_700(self, mock_office):
        """The level integer is variable -- not a fixed substring -- so
        the parser must extract it correctly for any level we care about."""
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        path = (
            "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/006/"
            "CMC_glb_UGRD_ISBL_700_latlon.15x.15_2026052000_P006.grib2"
        )
        match = source.path_to_remote_file(path)
        assert match is not None
        assert match.file.expected_params == frozenset({"u@700hPa"})

    def test_returns_none_for_pressure_level_outside_our_set(self, mock_office):
        """GDPS publishes 33 pressure levels; we only ingest 850 and 700.
        A path for an unconfigured level (1000, 500, etc.) must not be
        claimed -- even though the file shape matches our regex."""
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        path = (
            "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/003/"
            "CMC_glb_TMP_ISBL_500_latlon.15x.15_2026052000_P003.grib2"
        )
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_apcp_window_accumulation(self, mock_office):
        """CMC publishes three precip variants per step: APCP_SFC_0
        (cumulative since init), APCP-Accum1h_SFC_0, APCP-Accum3h_SFC_0
        (rolling windows). We ingest only the cumulative one -- the
        window variants would collide in the OM filename and have
        different deaccumulation semantics."""
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        path = (
            "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/024/"
            "CMC_glb_APCP-Accum3h_SFC_0_latlon.15x.15_2026052000_P024.grib2"
        )
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_unconfigured_param(self, mock_office):
        """A source configured with our day-1 list must not match params
        like ABSV or DEPR that CMC also publishes but we don't want."""
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        path = (
            "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/003/"
            "CMC_glb_ABSV_ISBL_850_latlon.15x.15_2026052000_P003.grib2"
        )
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_geps_path_on_det_source(self, mock_office):
        """The GDPS source must not claim GEPS ensemble paths, even though
        the filename portion (TMP_ISBL_850, etc.) is shared between the
        two product types."""
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        path = (
            "20260520/WXO-DD/ensemble/geps/grib2/raw/00/003/"
            "CMC_geps-raw_TMP_ISBL_850_latlon0p5x0p5_2026052000_P003_allmbrs.grib2"
        )
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_unrelated_path_shapes(self, mock_office):
        """Citypage, alda.log, gibberish -- none of these match the CMC
        Datamart scheme. Path parser must be strict to its scheme."""
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        assert source.path_to_remote_file(
            "20260520/WXO-DD/citypage_weather/BC/19/something.xml",
        ) is None
        assert source.path_to_remote_file("not a path at all") is None
        assert source.path_to_remote_file("") is None

    def test_returns_none_for_inconsistent_cycle_hour(self, mock_office):
        """The cycle directory and the filename's init timestamp are
        redundant in CMC's scheme. If they disagree, the path is
        malformed; return None rather than silently trusting one."""
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        path = (
            "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/12/003/"
            "CMC_glb_TMP_TGL_2_latlon.15x.15_2026052000_P003.grib2"
        )
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_inconsistent_step(self, mock_office):
        """Step appears twice in the path (directory and filename's P-suffix);
        a mismatch implies a corrupt or out-of-scheme path."""
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        path = (
            "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/003/"
            "CMC_glb_TMP_TGL_2_latlon.15x.15_2026052000_P006.grib2"
        )
        assert source.path_to_remote_file(path) is None

    def test_round_trip_with_files_for_run(self, mock_office):
        """For every file produced by files_for_run, stripping the URL
        prefix and feeding the path back into path_to_remote_file must
        recover an equal RemoteFile. Guards against drift between the
        URL builder (used by CLI rebuild) and the path parser (used by
        AMQP dispatch)."""
        source = _make_gdps_source(mock_office(), self._GDPS_PARAMS)
        init = datetime(2026, 5, 20, 0)
        steps = [0, 3, 24, 240]
        files = source.files_for_run(init, steps)
        # Sanity: we should get one file per (param, step) for params
        # we know how to encode in a URL.
        assert len(files) == len(steps) * len(self._GDPS_PARAMS)
        for original in files:
            path = original.url.removeprefix("https://dd.weather.gc.ca/")
            match = source.path_to_remote_file(path)
            assert match is not None, f"Failed to parse {path}"
            assert match.init_time == init
            assert match.file == original


class TestCMCEnsSourcePathToRemoteFile:
    """GEPS variant of CMCSource: 0.5° ensemble with all members in one
    ``allmbrs`` GRIB per (param, step). Same filename token convention
    (TMP_ISBL_850 etc.) but a different URL surrounding -- different
    endpoint tree, different grid string, ``CMC_geps-raw`` prefix,
    trailing ``_allmbrs`` suffix.

    These tests pin the same shape of behaviour as the GDPS class:
    surface params, PL params, level filtering, GDPS-on-ens isolation,
    cycle/step consistency, files_for_run round-trip.
    """

    _GEM_PARAMS = [
        "2t", "2r", "10u", "10v", "tp", "tcc",
        "t@850hPa", "u@850hPa", "v@850hPa", "r@850hPa",
        "t@700hPa", "u@700hPa", "v@700hPa", "r@700hPa",
    ]

    def test_parses_surface_2t_path(self, mock_office):
        """GEPS encodes the level units in the filename token --
        ``TMP_TGL_2m`` rather than GDPS's bare ``TMP_TGL_2``. Same WMO
        short (2t), different surface-token convention per product."""
        from ecmwf_charts.cmc.sources import LogMatch as CMCLogMatch
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        path = (
            "20260520/WXO-DD/ensemble/geps/grib2/raw/00/003/"
            "CMC_geps-raw_TMP_TGL_2m_latlon0p5x0p5_2026052000_P003_allmbrs.grib2"
        )
        match = source.path_to_remote_file(path)
        assert isinstance(match, CMCLogMatch)
        assert match.init_time == datetime(2026, 5, 20, 0)
        assert match.file.relative_path == "ef_2t_003.grib2"
        assert match.file.member_type == "ef"
        assert match.file.expected_params == frozenset({"2t"})
        assert match.file.url.endswith(path)

    def test_parses_10u_with_m_suffix(self, mock_office):
        """``UGRD_TGL_10m`` -- 10m wind also carries the unit suffix."""
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        path = (
            "20260520/WXO-DD/ensemble/geps/grib2/raw/00/003/"
            "CMC_geps-raw_UGRD_TGL_10m_latlon0p5x0p5_2026052000_P003_allmbrs.grib2"
        )
        match = source.path_to_remote_file(path)
        assert match is not None
        assert match.file.expected_params == frozenset({"10u"})

    def test_parses_rh_with_m_suffix_for_2d_derivation(self, mock_office):
        """``RH_TGL_2m`` is GEPS's 2m relative humidity. We ingest it as
        2r so the existing _bolton_2d recipe (deps=[2t, 2r]) can derive
        the 2m dewpoint -- GEPS doesn't publish DPT_TGL natively."""
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        path = (
            "20260520/WXO-DD/ensemble/geps/grib2/raw/00/003/"
            "CMC_geps-raw_RH_TGL_2m_latlon0p5x0p5_2026052000_P003_allmbrs.grib2"
        )
        match = source.path_to_remote_file(path)
        assert match is not None
        assert match.file.expected_params == frozenset({"2r"})

    def test_parses_pressure_level_t850_path(self, mock_office):
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        path = (
            "20260520/WXO-DD/ensemble/geps/grib2/raw/12/024/"
            "CMC_geps-raw_TMP_ISBL_850_latlon0p5x0p5_2026052012_P024_allmbrs.grib2"
        )
        match = source.path_to_remote_file(path)
        assert match is not None
        assert match.file.expected_params == frozenset({"t@850hPa"})
        assert match.file.member_type == "ef"

    def test_returns_none_for_pressure_level_outside_our_set(self, mock_office):
        """GEPS publishes a limited PL set (10, 50, 100, 200, 250, 500,
        700, 850, 925, 1000 hPa). We only ingest 850 and 700."""
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        path = (
            "20260520/WXO-DD/ensemble/geps/grib2/raw/00/003/"
            "CMC_geps-raw_TMP_ISBL_500_latlon0p5x0p5_2026052000_P003_allmbrs.grib2"
        )
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_gdps_path_on_ens_source(self, mock_office):
        """The GEPS source must not claim GDPS deterministic paths, even
        though the filename token (TMP_ISBL_850, etc.) is shared."""
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        path = (
            "20260520/WXO-DD/model_gem_global/15km/grib2/lat_lon/00/003/"
            "CMC_glb_TMP_ISBL_850_latlon.15x.15_2026052000_P003.grib2"
        )
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_inconsistent_cycle_hour(self, mock_office):
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        path = (
            "20260520/WXO-DD/ensemble/geps/grib2/raw/12/003/"
            "CMC_geps-raw_TMP_TGL_2_latlon0p5x0p5_2026052000_P003_allmbrs.grib2"
        )
        assert source.path_to_remote_file(path) is None

    def test_round_trip_with_files_for_run(self, mock_office):
        """Same round-trip contract as GDPS: URLs that files_for_run
        builds must parse back through path_to_remote_file to an equal
        RemoteFile. The GEPS knobs (filename_prefix, grid_string,
        filename_suffix) must agree across the build/parse direction."""
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        init = datetime(2026, 5, 21, 0)
        steps = [0, 3, 6, 246, 384]
        files = source.files_for_run(init, steps)
        assert len(files) == len(steps) * len(self._GEM_PARAMS)
        for original in files:
            path = original.url.removeprefix("https://dd.weather.gc.ca/")
            match = source.path_to_remote_file(path)
            assert match is not None, f"Failed to parse {path}"
            assert match.init_time == init
            assert match.file == original

    def test_files_for_run_populates_expected_outputs(self, mock_office):
        """files_for_run populates expected_outputs with the forecast
        slots this file will produce: stored_member_types × expected_params
        × {step}. The ingester uses this to preallocate TargetFiles."""
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        init = datetime(2026, 5, 21, 0)
        files = source.files_for_run(init, [3])
        # GEPS stored_member_types = ["cf","pf"], one param per file, step=3
        for f in files:
            (param,) = f.expected_params
            assert ("cf", param, 3) in f.expected_outputs
            assert ("pf", param, 3) in f.expected_outputs
            assert len(f.expected_outputs) == 2  # cf+pf, one param, one step

    def test_path_to_remote_file_populates_expected_outputs(self, mock_office):
        """path_to_remote_file must populate expected_outputs with the
        same slots as files_for_run so the round-trip equality holds."""
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        path = (
            "20260521/WXO-DD/ensemble/geps/grib2/raw/00/003/"
            "CMC_geps-raw_TMP_TGL_2m_latlon0p5x0p5_2026052100_P003_allmbrs.grib2"
        )
        match = source.path_to_remote_file(path)
        assert match is not None
        assert ("cf", "2t", 3) in match.file.expected_outputs
        assert ("pf", "2t", 3) in match.file.expected_outputs

    def test_stored_member_types_splits_ef_into_cf_and_pf(self, mock_office):
        """The ingester splits each GEPS file into two storage buckets:
        member 0 (the unperturbed control) lands as cf, members 1..N
        as pf. ``stored_member_types`` must advertise both so the
        Reader's expected set covers cf-* keys too -- otherwise the cf
        control trace would be silently filtered out of every chart."""
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        assert source.member_types == ["ef"]
        assert sorted(source.stored_member_types) == ["cf", "pf"]

    def test_routing_key_patterns_target_geps_topic_tree(self, mock_office):
        """Bindings target ``ensemble.geps.grib2.raw.{cycle}.{step}``
        with wildcarded date+cycle. The pattern set covers the extended
        Mon/Thu 00Z step range (out to 936h); standard runs publish a
        subset of those folders, which the broker simply doesn't route
        to anything that day."""
        source = _make_geps_source(mock_office(), self._GEM_PARAMS)
        patterns = source.routing_key_patterns()
        assert all(p.startswith("v02.post.*.WXO-DD.ensemble.geps.grib2.raw.*.")
                   for p in patterns)
        # 0..192 by 3h (65 steps) + 198..936 by 6h (124 steps) = 189
        assert len(patterns) == 189
        # Spot-check the boundary: step 192 is the last 3h-cadence entry,
        # step 198 is the first 6h-cadence entry.
        assert patterns[-1].endswith(".936")
        assert any(p.endswith(".192") for p in patterns)
        assert any(p.endswith(".198") for p in patterns)


# -- _fetch_bz2 --

class TestFetchBz2:
    """Streaming download + bz2 decompress + atomic rename + tmp cleanup."""

    def _mock_ok(self, payload: bytes) -> httpx.MockTransport:
        return httpx.MockTransport(lambda r: httpx.Response(200, content=payload))

    def test_decompresses_and_writes_to_target(self, tmp_path):
        original = b"hello icon-d2 " * 10_000
        compressed = bz2.compress(original)
        target = tmp_path / "out.grib2"

        with httpx.Client(transport=self._mock_ok(compressed)) as http:
            _fetch_bz2(http, "https://x.com/file.grib2.bz2", target)

        assert target.read_bytes() == original

    def test_atomic_write_leaves_no_tmp_on_success(self, tmp_path):
        compressed = bz2.compress(b"payload")
        target = tmp_path / "out.grib2"
        tmp = target.with_suffix(target.suffix + ".tmp")

        with httpx.Client(transport=self._mock_ok(compressed)) as http:
            _fetch_bz2(http, "https://x.com/file.grib2.bz2", target)

        assert target.exists()
        assert not tmp.exists()

    def test_tmp_cleaned_on_http_error(self, tmp_path):
        transport = httpx.MockTransport(lambda r: httpx.Response(500))
        target = tmp_path / "out.grib2"
        tmp = target.with_suffix(target.suffix + ".tmp")

        with httpx.Client(transport=transport) as http:
            with pytest.raises(httpx.HTTPStatusError):
                _fetch_bz2(http, "https://x.com/file.grib2.bz2", target)

        assert not tmp.exists()
        assert not target.exists()

    def test_tmp_cleaned_on_malformed_bz2(self, tmp_path):
        """A garbage body that isn't valid bz2 must propagate as an error
        and leave neither target nor tmp behind."""
        transport = httpx.MockTransport(
            lambda r: httpx.Response(200, content=b"not a bz2 stream"),
        )
        target = tmp_path / "out.grib2"
        tmp = target.with_suffix(target.suffix + ".tmp")

        with httpx.Client(transport=transport) as http:
            with pytest.raises(OSError):  # bz2 raises OSError subclass
                _fetch_bz2(http, "https://x.com/file.grib2.bz2", target)

        assert not tmp.exists()
        assert not target.exists()


# -- DWDV1Source --

from ecmwf_charts.dwd import DWDV1Source
from ecmwf_charts.source import _fetch_plain


class TestDWDV1SourceUrls:
    """v1 URL scheme: ISO timestamps, uppercase DWD param names."""

    def test_deterministic_url(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        file = source.files_for_run(datetime(2026, 4, 21, 9), [0])[0]
        assert file.url == (
            "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2-ruc/p/T_2M/"
            "r/2026-04-21T09:00/s/PT000H00M.grib2"
        )

    def test_ensemble_url_targets_member_01(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=20)
        file = source.files_for_run(datetime(2026, 4, 21, 0), [6])[0]
        assert "/e/01/s/" in file.url
        assert file.url.endswith("PT006H00M.grib2")

    def test_param_translation(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["10u", "tcc"])
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0])
        assert "/p/U_10M/" in files[0].url
        assert "/p/CLCT/" in files[1].url

    def test_step_in_filename(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0, 7, 14])
        assert files[0].url.endswith("PT000H00M.grib2")
        assert files[1].url.endswith("PT007H00M.grib2")
        assert files[2].url.endswith("PT014H00M.grib2")

    def test_publication_order(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t", "2d"])
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0, 1])
        # Step embedded in relative_path; ordering is step-major then param.
        steps = [
            int(f.relative_path.rsplit("_", 1)[-1].removesuffix(".grib2"))
            for f in files
        ]
        assert steps == [0, 0, 1, 1]

    def test_relative_path(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        file = source.files_for_run(datetime(2026, 4, 21, 0), [3])[0]
        assert file.relative_path == "fc_2t_003.grib2"
        assert file.member_type == "fc"


class TestFetchPlain:
    """Plain HTTP GET download with atomic write."""

    def test_writes_to_target(self, tmp_path):
        content = b"fake grib data"
        transport = httpx.MockTransport(lambda r: httpx.Response(200, content=content))
        target = tmp_path / "out.grib2"

        with httpx.Client(transport=transport) as http:
            _fetch_plain(http, "https://x.com/file.grib2", target)

        assert target.read_bytes() == content

    def test_atomic_write_no_tmp_on_success(self, tmp_path):
        transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b"data"))
        target = tmp_path / "out.grib2"

        with httpx.Client(transport=transport) as http:
            _fetch_plain(http, "https://x.com/file.grib2", target)

        assert not target.with_suffix(target.suffix + ".tmp").exists()

    def test_tmp_cleaned_on_error(self, tmp_path):
        transport = httpx.MockTransport(lambda r: httpx.Response(500))
        target = tmp_path / "out.grib2"

        with httpx.Client(transport=transport) as http:
            with pytest.raises(httpx.HTTPStatusError):
                _fetch_plain(http, "https://x.com/file.grib2", target)

        assert not target.exists()
        assert not target.with_suffix(target.suffix + ".tmp").exists()


class TestDWDV1DedupKey:
    """Per-member URLs all collapse to one bucket-identity key via
    ``RemoteFile.dedup_key``. The store uses ``source_url`` solely as a
    dedup identifier (not as authoritative provenance), so normalising
    the ``/e/NN/`` segment to ``/e/*/`` lets a single forecast row cover
    every member of an ensemble bucket — no schema change, no row
    bloat, fast indexed exact-match lookup unchanged."""

    def test_normalises_member_segment_for_ensemble_sources(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=20)
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0])
        keys = {f.dedup_key for f in files}
        # All 20 member URLs hash to the same dedup identity.
        assert len(keys) == 1
        assert "/e/*/" in next(iter(keys))

    def test_identity_for_deterministic_source(self, mock_office):
        # Deterministic v1 source has no /e/NN/ segment — dedup_key
        # equals the file's url.
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0])
        assert files[0].dedup_key == files[0].url

    def test_one_member_registration_dedups_all(self, tmp_path, mock_office):
        """End-to-end outcome: registering ONE member's bucket via its
        ``dedup_key`` makes ``is_source_registered`` return True for
        every other member of the same bucket. This is what the alda.log
        dispatch relies on to skip the remaining 19 redundant downloads
        after one ensemble member has been ingested as part of a
        completed bucket."""
        from ecmwf_charts.store import MemberType, Run, Store
        store = Store(tmp_path / "test.db", tmp_path / "gribs")
        source = DWDV1Source(mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=20)
        init_time = datetime(2026, 4, 21, 0)
        files = source.files_for_run(init_time, [0])
        run = store.create_run("icon-d2-ruc-eps", init_time)

        store.register_forecasts(
            run, init_time.isoformat(), MemberType.PF,
            files[0].dedup_key,  # member 01's URL → bucket key
            [("2t", tmp_path / "pf_2t_000.om")],
        )

        # Dispatch looks up by dedup_key — any of the 20 member files
        # returns True against the single bucket row.
        for f in files:
            assert store.is_source_registered(f.dedup_key) is True
        store.close()


class TestDWDV1EnsembleFiles:
    """Per-member RemoteFile generation for ensemble products."""

    def test_returns_per_member_files(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=3)
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0])
        assert len(files) == 3  # 1 param × 1 step × 3 members
        assert [f.member for f in files] == [1, 2, 3]
        assert all(f.n_members == 3 for f in files)

    def test_member_urls_differ(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=3)
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0])
        urls = [f.url for f in files]
        assert "/e/01/" in urls[0]
        assert "/e/02/" in urls[1]
        assert "/e/03/" in urls[2]

    def test_member_relative_paths_differ(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=3)
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0])
        paths = [f.relative_path for f in files]
        assert paths == ["pf_2t_000_m01.grib2", "pf_2t_000_m02.grib2", "pf_2t_000_m03.grib2"]

    def test_file_count_with_multiple_params_and_steps(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc-eps", "pf", ["2t", "2d"], n_members=3)
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0, 1])
        # 2 steps × 2 params × 3 members = 12
        assert len(files) == 12

    def test_download_is_plain_get(self, tmp_path, mock_office):
        """Each member is a plain download, no concatenation."""
        office = mock_office(handler=lambda r: httpx.Response(200, content=b"member1"))
        source = DWDV1Source(office, "icon-d2-ruc-eps", "pf", ["2t"], n_members=3)
        file = source.files_for_run(datetime(2026, 4, 21, 0), [0])[0]
        target = tmp_path / file.relative_path
        source.download(file, target)

        assert target.read_bytes() == b"member1"

    def test_deterministic_has_no_members(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"], n_members=0)
        files = source.files_for_run(datetime(2026, 4, 21, 0), [0])
        assert len(files) == 1
        assert files[0].member is None
        assert files[0].n_members is None

    def test_tmp_cleaned_on_error(self, tmp_path, mock_office):
        """DWDV1Source.download → _fetch_plain; HTTP 500 leaves no target or .tmp."""
        office = mock_office(handler=lambda r: httpx.Response(500))
        source = DWDV1Source(office, "icon-d2-ruc", "fc", ["2t"])
        file = source.files_for_run(datetime(2026, 4, 21, 0), [0])[0]
        target = tmp_path / file.relative_path

        with pytest.raises(httpx.HTTPStatusError):
            source.download(file, target)

        assert not target.exists()
        assert not target.with_suffix(target.suffix + ".tmp").exists()


# -- DWDV1Source.path_to_remote_file --

class TestDWDV1SourcePathToRemoteFile:
    """Inverse of files_for_run for the v1 scheme. Two shapes:

    - Deterministic: v1/m/<endpoint>/p/<DWD_PARAM>/r/<ISO>/s/PT<step>H00M.grib2
    - Ensemble:      v1/m/<endpoint>/p/<DWD_PARAM>/r/<ISO>/e/<mm>/s/PT<step>H00M.grib2

    The source's ``n_members`` config decides which shape it accepts: a
    deterministic source (n_members=0) only claims paths without /e/<mm>/;
    an ensemble source only claims paths with it.
    """

    def test_parses_real_alda_log_path_without_nwp_prefix(self, mock_office):
        """DWD's alda.log writes v1 entries without the leading ``nwp/``
        segment that the actual download URL has -- a quirk of how DWD
        emits paths into the log (icon-d2 entries DO include ``nwp/``).
        The parser must accept the bare ``v1/m/...`` shape; otherwise we
        miss every single ICON-D2-RUC event."""
        from ecmwf_charts.dwd.sources import LogMatch
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        path = "v1/m/icon-d2-ruc/p/T_2M/r/2026-04-13T00:00/s/PT006H00M.grib2"
        match = source.path_to_remote_file(path)
        assert isinstance(match, LogMatch)
        assert match.init_time == datetime(2026, 4, 13, 0)
        assert match.file.relative_path == "fc_2t_006.grib2"

    def test_parses_valid_deterministic_path(self, mock_office):
        from ecmwf_charts.dwd.sources import LogMatch
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        path = "v1/m/icon-d2-ruc/p/T_2M/r/2026-04-13T00:00/s/PT006H00M.grib2"
        match = source.path_to_remote_file(path)
        assert isinstance(match, LogMatch)
        assert match.init_time == datetime(2026, 4, 13, 0)
        assert match.file.relative_path == "fc_2t_006.grib2"
        assert match.file.member_type == "fc"
        assert match.file.member is None
        assert match.file.n_members is None
        assert match.file.expected_params == frozenset({"2t"})

    def test_parses_valid_ensemble_path(self, mock_office):
        """An ensemble source claims paths with /e/<mm>/ and reports the
        member number plus n_members from its own config."""
        source = DWDV1Source(
            mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=20,
        )
        path = "v1/m/icon-d2-ruc-eps/p/T_2M/r/2026-04-13T00:00/e/07/s/PT006H00M.grib2"
        match = source.path_to_remote_file(path)
        assert match is not None
        assert match.init_time == datetime(2026, 4, 13, 0)
        assert match.file.relative_path == "pf_2t_006_m07.grib2"
        assert match.file.member == 7
        assert match.file.n_members == 20
        assert match.file.member_type == "pf"

    def test_returns_none_for_wrong_endpoint(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        path = "v1/m/icon-d2-ruc-eps/p/T_2M/r/2026-04-13T00:00/s/PT006H00M.grib2"
        assert source.path_to_remote_file(path) is None

    def test_returns_none_for_unrelated_param(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        path = "v1/m/icon-d2-ruc/p/U_10M/r/2026-04-13T00:00/s/PT006H00M.grib2"
        assert source.path_to_remote_file(path) is None

    def test_det_source_rejects_ensemble_path(self, mock_office):
        """A deterministic source must not claim ensemble paths -- the /e/
        segment marks ownership."""
        det = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        ens_path = "v1/m/icon-d2-ruc/p/T_2M/r/2026-04-13T00:00/e/01/s/PT006H00M.grib2"
        assert det.path_to_remote_file(ens_path) is None

    def test_ensemble_source_rejects_deterministic_path(self, mock_office):
        """An ensemble source must not claim deterministic paths -- the lack
        of /e/ marks the wrong shape for an ensemble config."""
        ens = DWDV1Source(
            mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=20,
        )
        det_path = "v1/m/icon-d2-ruc-eps/p/T_2M/r/2026-04-13T00:00/s/PT006H00M.grib2"
        assert ens.path_to_remote_file(det_path) is None

    def test_returns_none_for_unrelated_path_shapes(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t"])
        assert source.path_to_remote_file("radar/sites/something.hd5") is None
        # Old (non-v1) DWDSource scheme
        assert source.path_to_remote_file(
            "nwp/icon-d2/grib/00/t_2m/icon-d2_germany_icosahedral_single-level_2026041300_006_2d_t_2m.grib2.bz2"
        ) is None
        assert source.path_to_remote_file("") is None

    def test_round_trip_deterministic(self, mock_office):
        source = DWDV1Source(mock_office(), "icon-d2-ruc", "fc", ["2t", "10u"])
        init = datetime(2026, 4, 13, 9)
        steps = [0, 7, 14]
        for original in source.files_for_run(init, steps):
            # alda.log v1 paths are relative to /weather/nwp/, not /weather/
            # like the non-v1 paths -- DWD asymmetry.
            path = original.url.removeprefix("https://opendata.dwd.de/weather/nwp/")
            match = source.path_to_remote_file(path)
            assert match is not None, f"Failed to parse {path}"
            assert match.init_time == init
            assert match.file == original

    def test_round_trip_ensemble(self, mock_office):
        source = DWDV1Source(
            mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=3,
        )
        init = datetime(2026, 4, 13, 0)
        for original in source.files_for_run(init, [0, 6]):
            path = original.url.removeprefix("https://opendata.dwd.de/weather/nwp/")
            match = source.path_to_remote_file(path)
            assert match is not None, f"Failed to parse {path}"
            assert match.init_time == init
            assert match.file == original

    def test_member_above_n_members_returns_none_and_warns(self, mock_office, caplog):
        """If DWD silently extends the ensemble (publishes more members than
        our config knows about), the parser must reject the extra members so
        the accumulator doesn't fire early with a wrong member count, AND
        log a warning so the operator notices and bumps n_members."""
        source = DWDV1Source(
            mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=20,
        )
        path = "v1/m/icon-d2-ruc-eps/p/T_2M/r/2026-04-13T00:00/e/25/s/PT006H00M.grib2"
        with caplog.at_level("WARNING"):
            result = source.path_to_remote_file(path)
        assert result is None
        assert any(
            "25" in msg and ("ensemble" in msg.lower() or "member" in msg.lower())
            for msg in caplog.messages
        ), f"Expected a warning about member 25 in: {caplog.messages}"

    def test_member_zero_returns_none_silently(self, mock_office, caplog):
        """member 00 in the path isn't part of DWD's v1 ensemble convention
        (members are 01..n_members). Reject silently -- it's a not-our-shape
        path, not config drift worth warning about."""
        source = DWDV1Source(
            mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=20,
        )
        path = "v1/m/icon-d2-ruc-eps/p/T_2M/r/2026-04-13T00:00/e/00/s/PT006H00M.grib2"
        with caplog.at_level("WARNING"):
            result = source.path_to_remote_file(path)
        assert result is None
        assert caplog.records == []

    def test_member_at_boundary_accepted(self, mock_office):
        """member == n_members is the last valid member, must be accepted."""
        source = DWDV1Source(
            mock_office(), "icon-d2-ruc-eps", "pf", ["2t"], n_members=20,
        )
        path = "v1/m/icon-d2-ruc-eps/p/T_2M/r/2026-04-13T00:00/e/20/s/PT006H00M.grib2"
        match = source.path_to_remote_file(path)
        assert match is not None
        assert match.file.member == 20


# -- MeteoFranceAromeSource --

from ecmwf_charts.meteofrance import (
    MeteoFranceAromeSource,
    MeteoFranceArpegeSource,
    MeteoFrancePEArpegeSource,
)


class TestMeteoFranceAromeSourceUrls:
    """Météo-France data.gouv.fr bulk-download URL scheme: ISO timestamps with
    Z suffix, double-underscore separators, fixed-width step in HH form."""

    def test_url_pattern(self, mock_office):
        source = MeteoFranceAromeSource(
            office=mock_office(),
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        file = source.files_for_run(datetime(2026, 5, 1, 6), [3])[0]
        assert file.url == (
            "https://files.data.gouv.fr/meteofrance-pnt/pnt/"
            "2026-05-01T06:00:00Z/arome/001/SP1/"
            "arome__001__SP1__03H__2026-05-01T06:00:00Z.grib2"
        )

    def test_step_zero_padded_to_two_digits(self, mock_office):
        source = MeteoFranceAromeSource(
            office=mock_office(),
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        files = source.files_for_run(datetime(2026, 5, 1, 0), [0, 9, 51])
        assert "__00H__" in files[0].url
        assert "__09H__" in files[1].url
        assert "__51H__" in files[2].url

    def test_one_file_per_package_per_step(self, mock_office):
        source = MeteoFranceAromeSource(
            office=mock_office(),
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["2t"], "SP2": ["sp"]},
        )
        files = source.files_for_run(datetime(2026, 5, 1, 0), [0, 1])
        # 2 packages × 2 steps
        assert len(files) == 4

    def test_publication_order_step_first_package_second(self, mock_office):
        source = MeteoFranceAromeSource(
            office=mock_office(),
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["2t"], "SP2": ["sp"]},
        )
        files = source.files_for_run(datetime(2026, 5, 1, 0), [0, 1])
        # Step embedded in url (e.g. __00H__, __01H__); ordering is
        # step-major then package.
        import re
        def step(url):
            return int(re.search(r"__(\d+)H__", url).group(1))
        assert [(step(f.url), "SP1" if "SP1" in f.url else "SP2") for f in files] == [
            (0, "SP1"), (0, "SP2"), (1, "SP1"), (1, "SP2"),
        ]

    def test_relative_path_includes_package(self, mock_office):
        source = MeteoFranceAromeSource(
            office=mock_office(),
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["2t"], "SP2": ["sp"]},
        )
        files = source.files_for_run(datetime(2026, 5, 1, 0), [3])
        paths = sorted(f.relative_path for f in files)
        assert paths == ["fc_SP1_003.grib2", "fc_SP2_003.grib2"]

    def test_member_type_stamped(self, mock_office):
        source = MeteoFranceAromeSource(
            office=mock_office(),
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        files = source.files_for_run(datetime(2026, 5, 1, 0), [0, 1])
        assert all(f.member_type == "fc" for f in files)

    def test_stored_member_types_passthrough(self, mock_office):
        source = MeteoFranceAromeSource(
            office=mock_office(),
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        assert source.stored_member_types == ["fc"]


class TestMeteoFranceAromeSourceDownload:
    """End-to-end download via _fetch_plain: atomic write, tmp cleanup."""

    def test_download_writes_target(self, tmp_path, mock_office):
        content = b"GRIB...fake..."
        office = mock_office(handler=lambda r: httpx.Response(200, content=content))
        source = MeteoFranceAromeSource(
            office=office,
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        file = source.files_for_run(datetime(2026, 5, 1, 0), [0])[0]
        target = tmp_path / file.relative_path
        source.download(file, target)

        assert target.read_bytes() == content

    def test_tmp_cleaned_on_error(self, tmp_path, mock_office):
        office = mock_office(handler=lambda r: httpx.Response(500))
        source = MeteoFranceAromeSource(
            office=office,
            endpoint="arome", subgroup="001", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        file = source.files_for_run(datetime(2026, 5, 1, 0), [0])[0]
        target = tmp_path / file.relative_path

        with pytest.raises(httpx.HTTPStatusError):
            source.download(file, target)

        assert not target.exists()
        assert not target.with_suffix(target.suffix + ".tmp").exists()


class TestMeteoFranceArpegeSourceUrls:
    """Météo-France deterministic ARPEGE publishes step-range packages:
    one .grib2 file per (package, step-range), bundling 12 forecast hours
    of every param in the package. The source's job is to map each
    requested step to its containing range and emit one RemoteFile per
    (range, package) -- no duplicates, no per-step files."""

    def test_url_pattern_for_first_range(self, mock_office):
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        # Step 5 falls in range 000H012H.
        files = source.files_for_run(datetime(2026, 5, 18, 6), [5])
        assert len(files) == 1
        assert files[0].url == (
            "https://files.data.gouv.fr/meteofrance-pnt/pnt/"
            "2026-05-18T06:00:00Z/arpege/01/SP1/"
            "arpege__01__SP1__000H012H__2026-05-18T06:00:00Z.grib2"
        )

    def test_step_resolves_to_correct_range(self, mock_office):
        """Several requested steps in the same range collapse to one file --
        the range is the natural unit, not the step. ARPEGE 0.1° has 9
        ranges spanning 0..102h."""
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        # Steps 0, 5, 12 all live in 000H012H -> 1 file.
        files = source.files_for_run(datetime(2026, 5, 18, 0), [0, 5, 12])
        assert len(files) == 1
        assert "__000H012H__" in files[0].url

    def test_steps_across_two_ranges_yield_two_files(self, mock_office):
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        # Step 12 is in 000H012H, step 13 is in 013H024H.
        files = source.files_for_run(datetime(2026, 5, 18, 0), [12, 13])
        ranges = sorted(f.url.split("__")[-2] for f in files)
        assert ranges == ["000H012H", "013H024H"]

    def test_full_step_horizon_covers_nine_ranges(self, mock_office):
        """All 103 steps (0..102) map to exactly 9 ranges, one file per
        range per package."""
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t"], "SP2": ["sp"]},
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), list(range(103)))
        assert len(files) == 9 * 2  # 9 ranges × 2 packages

    def test_last_range_is_short(self, mock_office):
        """The 9th range covers only 097..102 (6 steps) rather than 12.
        Step 102 is the final step ARPEGE publishes."""
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [102])
        assert len(files) == 1
        assert "__097H102H__" in files[0].url

    def test_publication_order_range_first_package_second(self, mock_office):
        """Files come back range-major, package-within-range -- matches
        the scheduler's sequential cursor expectation that adjacent files
        in the list are temporally close in publication order."""
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t"], "SP2": ["sp"]},
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [0, 13])
        import re
        def range_label(url):
            return re.search(r"__(\d+H\d+H)__", url).group(1)
        pkg_of = lambda url: "SP1" if "SP1" in url else "SP2"
        labels = [(range_label(f.url), pkg_of(f.url)) for f in files]
        assert labels == [
            ("000H012H", "SP1"), ("000H012H", "SP2"),
            ("013H024H", "SP1"), ("013H024H", "SP2"),
        ]

    def test_relative_path_encodes_range_and_package(self, mock_office):
        """relative_path must be unique per RemoteFile so the scheduler's
        target-on-disk path doesn't collide across (range, package)."""
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t"], "SP2": ["sp"]},
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [13])
        paths = sorted(f.relative_path for f in files)
        assert paths == ["fc_SP1_013H024H.grib2", "fc_SP2_013H024H.grib2"]

    def test_per_package_expected_params(self, mock_office):
        """Each RemoteFile carries only its own package's params; the
        ingester's per-file expected_params filter then drops the rest
        from the bulk-grib package."""
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t", "2r"], "SP2": ["lcc"]},
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [0])
        sp1 = next(f for f in files if "SP1" in f.url)
        sp2 = next(f for f in files if "SP2" in f.url)
        assert sp1.expected_params == frozenset({"2t", "2r"})
        assert sp2.expected_params == frozenset({"lcc"})

    def test_source_params_union_of_packages(self, mock_office):
        """Source.params is the flat union -- the reader uses this for
        stored_params(model). Per-package subsets live on each RemoteFile,
        not here."""
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t", "2r"], "SP2": ["lcc", "mcc"]},
        )
        assert sorted(source.params) == ["2r", "2t", "lcc", "mcc"]

    def test_stored_member_types_passthrough(self, mock_office):
        source = MeteoFranceArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="01", member_type="fc",
            packages={"SP1": ["2t"]},
        )
        assert source.stored_member_types == ["fc"]


class TestMeteoFrancePEArpegeSourceUrls:
    """PE-ARPEGE publishes per-step ensemble bundles on a different
    backend (meteofrance-pe S3) with a flat ``arpege/eurat01/{run}/``
    layout: one .grib file per step, every step contains all 35
    members. files_for_run emits one RemoteFile per step; the per-file
    expected_params declares the params present in that step's file
    (full set for full steps, just ``10u``/``10v`` for the thin
    intermediate steps after hour 48)."""

    def test_url_pattern(self, mock_office):
        source = MeteoFrancePEArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=["2t"],
        )
        files = source.files_for_run(datetime(2026, 5, 18, 6), [5])
        assert files[0].url == (
            "https://meteofrance-pe.s3.rbx.io.cloud.ovh.net/prod/data/"
            "arpege/eurat01/202605180600/arpege_eurat01_202605180600_05:00.grib"
        )

    def test_step_zero_padded_below_100(self, mock_office):
        source = MeteoFrancePEArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=["2t"],
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [0, 5, 48])
        assert "_00:00.grib" in files[0].url
        assert "_05:00.grib" in files[1].url
        assert "_48:00.grib" in files[2].url

    def test_step_three_digits_above_99(self, mock_office):
        """Steps 100..102 break out of two-digit padding -- MF's filename
        uses minimum-2-but-not-truncating format so 100 stays "100".
        Step 100 is a thin step (not a multiple of 3) so we declare
        thin_params to keep it in the file list."""
        source = MeteoFrancePEArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=["2t"], thin_params=["10u"],
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [100, 102])
        assert "_100:00.grib" in files[0].url
        assert "_102:00.grib" in files[1].url

    def test_one_file_per_step(self, mock_office):
        source = MeteoFrancePEArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=["2t"], thin_params=["10u"],
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [0, 49, 51])
        assert len(files) == 3

    def test_full_step_expected_params(self, mock_office):
        """Steps 0..48 and every-3rd-step after that carry the full param
        set; the RemoteFile declares them so the ingester filter passes
        them through."""
        source = MeteoFrancePEArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=["2t", "lcc", "crr"],
            thin_params=["10u", "10v"],
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [0, 48, 51])
        for f in files:
            assert f.expected_params == frozenset({"2t", "lcc", "crr"})

    def test_thin_step_expected_params(self, mock_office):
        """Steps 49, 50, 52, 53, ... are MF's thin shape: only ``10u``,
        ``10v``, ``prmsl`` are present in the file. The RemoteFile
        declares just the subset of thin_params we care about (typically
        wind only) so the ingester filter drops the rest."""
        source = MeteoFrancePEArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=["2t", "lcc", "crr"],
            thin_params=["10u", "10v"],
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [49, 50, 52, 53])
        for f in files:
            assert f.expected_params == frozenset({"10u", "10v"})

    def test_member_type_stamped(self, mock_office):
        source = MeteoFrancePEArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=["2t"],
        )
        files = source.files_for_run(datetime(2026, 5, 18, 0), [0, 49, 51])
        assert all(f.member_type == "pf" for f in files)

    def test_source_params_union(self, mock_office):
        """``Source.params`` -- the flat union the reader uses for
        stored_params(model) -- is full ∪ thin."""
        source = MeteoFrancePEArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=["2t", "lcc"],
            thin_params=["10u", "10v"],
        )
        assert sorted(source.params) == ["10u", "10v", "2t", "lcc"]

    def test_stored_member_types_passthrough(self, mock_office):
        source = MeteoFrancePEArpegeSource(
            office=mock_office(),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=["2t"],
        )
        assert source.stored_member_types == ["pf"]


def _read_messages(grib_path):
    """Yield (shortName, member) for each message in a GRIB file -- the
    surface we assert against when verifying the walker's output."""
    with open(grib_path, "rb") as f:
        while (msgid := eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                param = eccodes.codes_get(msgid, "shortName")
                try:
                    member = eccodes.codes_get(msgid, "number")
                except eccodes.KeyValueNotFoundError:
                    member = 0
                yield param, member
            finally:
                eccodes.codes_release(msgid)


def _range_handler(
    file_bytes,
    *,
    force_status=None,
    omit_content_range=False,
    corrupt_at=None,
    fail_after_n_calls=None,
):
    """httpx MockTransport handler that serves byte ranges from
    ``file_bytes`` with optional pathology injection. Each test picks
    the failure mode it wants.

    Args:
        force_status: if set, always return this status code instead of 206
        omit_content_range: return 206 but no Content-Range header
        corrupt_at: dict[int, bytes] -- if request start offset is a key,
            return these bytes instead of the real slice (used to inject
            non-GRIB-magic at offset 0 for the lost-sync test)
        fail_after_n_calls: raise httpx.ConnectError after this many
            successful calls (used for mid-walk failure test)
    """
    import re
    call_count = [0]

    def handler(request):
        call_count[0] += 1
        if fail_after_n_calls is not None and call_count[0] > fail_after_n_calls:
            raise httpx.ConnectError("simulated mid-walk failure")
        rng = request.headers.get("Range", "")
        m = re.match(r"bytes=(\d+)-(\d+)", rng)
        if not m:
            return httpx.Response(200, content=file_bytes)
        start, end = int(m.group(1)), int(m.group(2))
        end = min(end, len(file_bytes) - 1)
        sliced = file_bytes[start:end + 1]
        if corrupt_at is not None and start in corrupt_at:
            sliced = corrupt_at[start]
            end = start + len(sliced) - 1
        status = force_status if force_status is not None else 206
        headers = {}
        if status == 206 and not omit_content_range:
            headers["Content-Range"] = f"bytes {start}-{end}/{len(file_bytes)}"
        return httpx.Response(status, content=sliced, headers=headers)

    return handler


class TestMeteoFrancePEArpegeSourceDownload:
    """The byterange walker: sequential range GETs over the remote .grib
    file, parsing each message's section-0 length + section-4 metadata
    via the truncation trick, fetching only the messages whose
    (shortName, number) match the per-file expected_params and have
    member > 0 (the control comes via the deterministic config). Tests
    use ef_000.grib2 as a stand-in PE bundle: members 0..3 × params
    2t, 2d -- so we can exercise member-0 exclusion and per-param
    filtering against a known message set."""

    EF_FIXTURE_BYTES = (FIXTURES / "ef_000.grib2").read_bytes()

    def _make_source(self, mock_office, handler, *, full_params=("2t",)):
        return MeteoFrancePEArpegeSource(
            office=mock_office(handler=handler),
            endpoint="arpege", subgroup="eurat01", member_type="pf",
            full_params=list(full_params),
        )

    def _file_and_target(self, source, tmp_path):
        file = source.files_for_run(datetime(2026, 5, 18, 0), [0])[0]
        return file, tmp_path / file.relative_path

    def test_extracts_only_wanted_param_and_members_above_zero(self, tmp_path, mock_office):
        """ef_000 has 2t and 2d × members 0..3 (8 messages). Asking
        for {2t} should produce 3 messages: 2t × members 1, 2, 3.
        Member 0 (the control) is dropped because PE_ARPEGE doesn't
        store it; the deterministic config covers that role."""
        source = self._make_source(
            mock_office, _range_handler(self.EF_FIXTURE_BYTES),
            full_params=["2t"],
        )
        file, target = self._file_and_target(source, tmp_path)
        source.download(file, target)

        messages = list(_read_messages(target))
        assert sorted(messages) == [("2t", 1), ("2t", 2), ("2t", 3)]

    def test_multiple_wanted_params_each_excludes_member_0(self, tmp_path, mock_office):
        """Asking for {2t, 2d} extracts both params, each across
        members 1, 2, 3 -- the member-0 exclusion applies per-message
        regardless of which param it is."""
        source = self._make_source(
            mock_office, _range_handler(self.EF_FIXTURE_BYTES),
            full_params=["2t", "2d"],
        )
        file, target = self._file_and_target(source, tmp_path)
        source.download(file, target)

        messages = list(_read_messages(target))
        assert sorted(messages) == [
            ("2d", 1), ("2d", 2), ("2d", 3),
            ("2t", 1), ("2t", 2), ("2t", 3),
        ]

    def test_no_wanted_params_yields_empty_target(self, tmp_path, mock_office):
        """If expected_params doesn't intersect any param in the file,
        the walker still completes (no messages match the filter) and
        produces an empty target file. Atomicity is preserved: tmp ->
        target rename happens once the walk finishes cleanly."""
        source = self._make_source(
            mock_office, _range_handler(self.EF_FIXTURE_BYTES),
            full_params=["nonexistent"],
        )
        file, target = self._file_and_target(source, tmp_path)
        source.download(file, target)

        assert target.exists()
        assert target.stat().st_size == 0

    def test_200_ok_raises_without_buffering_body(self, tmp_path, mock_office):
        """If the backend ignores the Range header and returns 200 with
        the full body, the walker must raise immediately on status
        check -- BEFORE reading the body -- so we don't OOM on a
        multi-GB file. Implementation uses http.stream() to inspect
        status/headers ahead of body read; this test pins that contract."""
        source = self._make_source(
            mock_office,
            _range_handler(self.EF_FIXTURE_BYTES, force_status=200),
        )
        file, target = self._file_and_target(source, tmp_path)
        with pytest.raises(ValueError, match="206"):
            source.download(file, target)
        assert not target.exists()
        assert list(target.parent.glob("*.tmp")) == []

    def test_missing_content_range_raises(self, tmp_path, mock_office):
        """A 206 response without a Content-Range header is malformed:
        we need that header to know the file's total size and bound
        the walk."""
        source = self._make_source(
            mock_office,
            _range_handler(self.EF_FIXTURE_BYTES, omit_content_range=True),
        )
        file, target = self._file_and_target(source, tmp_path)
        with pytest.raises(ValueError, match="Content-Range"):
            source.download(file, target)
        assert not target.exists()
        assert list(target.parent.glob("*.tmp")) == []

    def test_lost_grib_sync_raises(self, tmp_path, mock_office):
        """If the first range GET doesn't start with GRIB magic, the
        walker has lost sync (corrupt/wrong file) and raises rather
        than hopelessly advancing through random bytes."""
        source = self._make_source(
            mock_office,
            _range_handler(
                self.EF_FIXTURE_BYTES,
                corrupt_at={0: b"NOPE" + b"\x00" * 252},
            ),
        )
        file, target = self._file_and_target(source, tmp_path)
        with pytest.raises(ValueError, match="Lost GRIB sync"):
            source.download(file, target)
        assert not target.exists()
        assert list(target.parent.glob("*.tmp")) == []

    def test_mid_walk_failure_cleans_tmp(self, tmp_path, mock_office):
        """A failure mid-walk (after some messages have been written
        to .tmp) must leave the target absent and no .tmp file behind
        -- the atomic-write contract."""
        source = self._make_source(
            mock_office,
            _range_handler(self.EF_FIXTURE_BYTES, fail_after_n_calls=3),
            full_params=["2t", "2d"],
        )
        file, target = self._file_and_target(source, tmp_path)
        with pytest.raises(httpx.ConnectError):
            source.download(file, target)
        assert not target.exists()
        assert list(target.parent.glob("*.tmp")) == []

    def test_successful_walk_leaves_no_tmp(self, tmp_path, mock_office):
        """The happy-path counterpart to the cleanup test: a successful
        download leaves target on disk and no tmp file alongside."""
        source = self._make_source(
            mock_office, _range_handler(self.EF_FIXTURE_BYTES),
        )
        file, target = self._file_and_target(source, tmp_path)
        source.download(file, target)
        assert target.exists()
        assert list(target.parent.glob("*.tmp")) == []


# -- Per-file expected_params --

class TestRemoteFileExpectedParams:
    """Each Source attaches the params *that specific file* should contain to
    RemoteFile.expected_params. Drives the ingester's mismatch warning
    accurately: bulk files declare the full set, per-param files declare just
    the one param they carry."""

    def test_ecmwf_files_declare_full_source_params(self, mock_office):
        """Bulk grib2 — one file per (step, member_type) carries all params."""
        source = ECMWFSource(mock_office(), "aifs-ens", "enfo", ["cf"], ["2t", "2d", "10u"])
        files = source.files_for_run(datetime(2026, 4, 10, 0), [0])
        assert files[0].expected_params == frozenset({"2t", "2d", "10u"})

    def test_dwd_files_declare_only_their_param(self, mock_office):
        """DWD publishes one file per param — each file's expected_params is
        just {that param}, not the source's full list."""
        source = DWDSource(office=mock_office(), endpoint="icon-d2", member_type="fc", params=["2t", "2d"])
        files = source.files_for_run(datetime(2026, 4, 10, 0), [0])
        expecteds = {f.expected_params for f in files}
        assert expecteds == {frozenset({"2t"}), frozenset({"2d"})}

    def test_dwdv1_files_declare_only_their_param(self, mock_office):
        source = DWDV1Source(office=mock_office(), endpoint="icon-d2-ruc", member_type="fc", params=["2t", "2d"])
        files = source.files_for_run(datetime(2026, 4, 10, 0), [0])
        expecteds = {f.expected_params for f in files}
        assert expecteds == {frozenset({"2t"}), frozenset({"2d"})}

    def test_meteofrance_files_declare_only_their_packages_params(self, mock_office):
        """Each MF package is a bulk file but only carries its own subset of
        the source's params (SP1 is surface variables; SP2 is precip /
        cloud / pressure; HP1 is pressure levels). The per-file
        expected_params must reflect that subset -- declaring the union
        triggers spurious mismatch warnings on every ingest."""
        source = MeteoFranceAromeSource(
            office=mock_office(),
            endpoint="arome", subgroup="001", member_type="fc",
            packages={
                "SP1": ["2t", "10u", "10v"],
                "SP2": ["sp", "cape"],
            },
        )
        files = source.files_for_run(datetime(2026, 5, 1, 0), [0])
        sp1 = next(f for f in files if "SP1" in f.url)
        sp2 = next(f for f in files if "SP2" in f.url)
        assert sp1.expected_params == frozenset({"2t", "10u", "10v"})
        assert sp2.expected_params == frozenset({"sp", "cape"})
        # Union still surfaces as source.params so the reader can use it
        # to compute stored_params for the model.
        assert set(source.params) == {"2t", "10u", "10v", "sp", "cape"}
