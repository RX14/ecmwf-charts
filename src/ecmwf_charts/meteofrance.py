"""Météo-France open data Sources — one Source class per product.

``MeteoFranceAromeSource`` covers AROME-France: per-step bulk-package
GRIBs served from data.gouv.fr.

``MeteoFranceArpegeSource`` covers deterministic ARPEGE: per-step-range
bulk-package GRIBs, where one .grib2 covers a contiguous block of
forecast hours (e.g. 0..12) rather than a single step.

A "package" (e.g. SP1, SP2) bundles many params into a single GRIB
file. Filtering to the params we ingest happens at conversion time via
the ingester's expected_params defense; the download itself is a
single unfiltered streaming GET per package.
"""

import re
import struct
from datetime import datetime
from pathlib import Path

import eccodes
import httpx

from ecmwf_charts.products import Office, ProductConfig
from ecmwf_charts.source import RemoteFile, _fetch_plain


MF_DATA_GOUV_BASE = "https://files.data.gouv.fr/meteofrance-pnt/pnt"


# AROME's data.gouv.fr layout: one package per param family. The ingester
# uses each package's param subset as expected_params on its RemoteFile, so
# the mismatch warning reflects "what this file should have" rather than
# the source's full union (which would always look short on any single
# package). max_10efg/max_10nfg only appear from step 1 onward (gust
# diagnostics are max-since-previous-step) -- harmless under-delivery vs
# the SP1 declared set.
_AROME_FRANCE_PACKAGES = {
    "SP1": ["2t", "2r", "10u", "10v", "max_10efg", "max_10nfg"],
    "SP2": ["sp", "hcc", "mcc", "lcc", "tirf", "tsnowp", "tgrp", "CAPE_INS"],
}


class MeteoFranceAromeSource:
    """Météo-France open data via data.gouv.fr — bulk GRIB per (step, package).

    A "package" (e.g. SP1, SP2) bundles its declared subset of the model's
    native params at one step. The ingester uses each file's
    expected_params (the package's subset) to filter at conversion time
    and to log accurate mismatch warnings.

    URL pattern:
        {base}/{run_iso}Z/{endpoint}/{subgroup}/{package}/
        {endpoint}__{subgroup}__{package}__{step:02d}H__{run_iso}Z.grib2
    """

    def __init__(
        self,
        office,
        endpoint: str,
        subgroup: str,
        member_type: str,
        packages: dict[str, list[str]] | None = None,
    ):
        self._office = office
        self._endpoint = endpoint
        self._subgroup = subgroup
        self.member_types = [member_type]
        self._packages = packages if packages is not None else _AROME_FRANCE_PACKAGES
        # Flat union surfaces the Source.params Protocol -- the reader uses
        # this to compute native_params for the model. Per-package subsets
        # land on RemoteFile.expected_params, not here.
        self.params = sorted({p for ps in self._packages.values() for p in ps})

    @property
    def stored_member_types(self) -> list[str]:
        return self.member_types

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run, ordered step-first then package-within-step."""
        files = []
        for step in steps:
            for package, package_params in self._packages.items():
                files.append(RemoteFile(
                    url=self._forecast_url(init_time, step, package),
                    relative_path=f"{self.member_types[0]}_{package}_{step:03d}.grib2",
                    member_type=self.member_types[0],
                    expected_params=frozenset(package_params),
                ))
        return files

    def _forecast_url(self, init_time: datetime, step: int, package: str) -> str:
        iso = init_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        return (
            f"{MF_DATA_GOUV_BASE}/{iso}/{self._endpoint}/{self._subgroup}/{package}/"
            f"{self._endpoint}__{self._subgroup}__{package}__{step:02d}H__{iso}.grib2"
        )

    def download(self, file: RemoteFile, target: Path) -> None:
        _fetch_plain(self._office.http, file.url, target)


# ARPEGE 0.1° EURAT01 step-range layout (the 9 ranges MF publishes
# uniformly across all four cycles). Each range covers 12 forecast
# hours except the last (which covers 6, up through step 102).
_ARPEGE_EURAT01_RANGES: tuple[tuple[int, int], ...] = (
    (0, 12), (13, 24), (25, 36), (37, 48), (49, 60),
    (61, 72), (73, 84), (85, 96), (97, 102),
)


# Deterministic ARPEGE 0.1° EURAT01 packages: which native params each
# bulk package contains. The ingester uses each file's expected_params
# (the package's subset) to filter at conversion time.
_ARPEGE_EURAT01_PACKAGES = {
    "SP1": ["2t", "2r", "10u", "10v", "crr", "lsrr", "csfwe", "lsfwe"],
    "SP2": ["lcc", "mcc", "hcc"],
}


class MeteoFranceArpegeSource:
    """Météo-France open data via data.gouv.fr — bulk GRIB per
    (step-range, package). One .grib2 file bundles a contiguous block
    of forecast hours (e.g. 0..12) across every param in the package;
    the ingester reads step per message and emits one OM per
    (param, step).

    URL pattern:
        {base}/{run_iso}Z/{endpoint}/{subgroup}/{package}/
        {endpoint}__{subgroup}__{package}__{start:03d}H{end:03d}H__{run_iso}Z.grib2

    files_for_run resolves each requested step to its containing range
    and returns one RemoteFile per (range, package) -- no duplicates if
    multiple requested steps share a range.
    """

    def __init__(
        self,
        office,
        endpoint: str,
        subgroup: str,
        member_type: str,
        packages: dict[str, list[str]] | None = None,
        step_ranges: tuple[tuple[int, int], ...] = _ARPEGE_EURAT01_RANGES,
    ):
        self._office = office
        self._endpoint = endpoint
        self._subgroup = subgroup
        self.member_types = [member_type]
        self._packages = packages if packages is not None else _ARPEGE_EURAT01_PACKAGES
        self._step_ranges = step_ranges
        # Flat union surfaces the Source.params Protocol -- the reader
        # uses this to compute native_params for the model. Per-package
        # subsets land on RemoteFile.expected_params, not here.
        self.params = sorted({p for ps in self._packages.values() for p in ps})

    @property
    def stored_member_types(self) -> list[str]:
        return self.member_types

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run, ordered range-first then package-within-range.

        Each requested step is mapped to the range that contains it;
        duplicate ranges collapse so a request for [0, 5, 12] yields one
        RemoteFile per package, not three.
        """
        needed_ranges: list[tuple[int, int]] = []
        for r in self._step_ranges:
            if any(r[0] <= s <= r[1] for s in steps):
                needed_ranges.append(r)

        files: list[RemoteFile] = []
        for start, end in needed_ranges:
            for package, package_params in self._packages.items():
                label = f"{start:03d}H{end:03d}H"
                files.append(RemoteFile(
                    url=self._forecast_url(init_time, label, package),
                    relative_path=f"{self.member_types[0]}_{package}_{label}.grib2",
                    member_type=self.member_types[0],
                    expected_params=frozenset(package_params),
                ))
        return files

    def _forecast_url(
        self, init_time: datetime, range_label: str, package: str,
    ) -> str:
        iso = init_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        return (
            f"{MF_DATA_GOUV_BASE}/{iso}/{self._endpoint}/{self._subgroup}/{package}/"
            f"{self._endpoint}__{self._subgroup}__{package}__{range_label}__{iso}.grib2"
        )

    def download(self, file: RemoteFile, target: Path) -> None:
        _fetch_plain(self._office.http, file.url, target)


# Direct OVH backend for PE-ARPEGE -- no data.gouv.fr redirector exists
# for the meteofrance-pe bucket (only meteofrance-pnt has one). The OVH
# bucket name + path is the canonical address.
MF_PE_BASE = "https://meteofrance-pe.s3.rbx.io.cloud.ovh.net/prod/data"


# Minimal sections 5-8 substituted for the real data-representation +
# bitmap + data + terminator. Section 5 declares simple-packing (template
# 0) with zero data points and zero bits per value, so eccodes' eager
# template-field parse finds nothing to validate against section 7.
# Section 6 declares no bitmap (255). Section 7 is empty (just the
# 5-byte header). Section 8 is the GRIB2 terminator "7777".
#
# Without this substitution, eccodes parses the real section 5 (MF's
# "grid_second_order" template 50002) and tries to validate that its
# promised groupWidths bits fit in section 7. Section 7 is truncated
# in the metadata-only envelope, so eccodes spams ``ECCODES ERROR :
# Creating (dataValues)groupWidths ... over message boundary`` warnings
# via fprintf(stderr) -- which floods production logs because the C
# library bypasses Python-level stderr capture.
_FAKE_SECTION_5 = (
    struct.pack(">I", 21)         # length
    + bytes([5])                  # section number
    + struct.pack(">I", 0)        # numberOfDataPoints = 0
    + struct.pack(">H", 0)        # template number = 0 (simple packing)
    + struct.pack(">f", 0.0)      # reference value (IEEE float32)
    + struct.pack(">h", 0)        # binary scale factor
    + struct.pack(">h", 0)        # decimal scale factor
    + bytes([0])                  # bits per value
    + bytes([0])                  # type of original (0 = float)
)
_FAKE_SECTION_6 = (
    struct.pack(">I", 6)          # length
    + bytes([6])                  # section number
    + bytes([255])                # bitMapIndicator = 255 (no bitmap)
)
_FAKE_SECTION_7 = struct.pack(">I", 5) + bytes([7])  # empty data section
_GRIB_TERMINATOR = b"7777"


def _truncate_for_eccodes(header_buf: bytes) -> bytes | None:
    """Build a self-contained GRIB envelope from a message's
    sections-0..4 prefix so eccodes can parse the metadata
    (shortName, number, etc.) without fetching the data section.

    Walks the variable-length section length prefixes from offset 16
    until section 5 (data representation) is found. Replaces sections
    5-7 with self-consistent stubs that declare zero data, plus the
    "7777" terminator. Patches the section-0 total_length field to
    the new (much shorter) size.

    Returns None if section 5 isn't reached within ``header_buf`` --
    the caller's read window was too small. (For PE-ARPEGE the
    sections-0..4 prefix is ~146 bytes; the walker requests 256.)
    """
    p = 16
    section_5_start = None
    while p < len(header_buf) - 4:
        if header_buf[p:p + 4] == b"7777":
            break
        seclen = struct.unpack(">I", header_buf[p:p + 4])[0]
        secnum = header_buf[p + 4]
        if secnum == 5:
            section_5_start = p
            break
        p += seclen
    if section_5_start is None:
        return None
    prefix = bytearray(header_buf[:section_5_start])
    fake_suffix = (
        _FAKE_SECTION_5 + _FAKE_SECTION_6 + _FAKE_SECTION_7 + _GRIB_TERMINATOR
    )
    new_total_length = section_5_start + len(fake_suffix)
    prefix[8:16] = struct.pack(">Q", new_total_length)
    return bytes(prefix) + fake_suffix


class MeteoFrancePEArpegeSource:
    """Météo-France PE-ARPEGE -- per-step ensemble bundles on the
    meteofrance-pe S3 backend.

    Each step's .grib bundles all 35 members for every native param at
    that step (one .grib file per step, no per-package split). PE files
    come in two shapes: "full" steps (0..48 hourly + every 3rd step
    51..102) carry the full param set; "thin" steps (the remaining
    49..102 hours) carry only ``10u``/``10v``/``prmsl``. Per-file
    expected_params declares the subset we extract from each shape.

    URL pattern:
        {base}/{endpoint}/{subgroup}/{YYYYmmddHHMM}/
        {endpoint}_{subgroup}_{YYYYmmddHHMM}_{step:02d}:00.grib

    Step formatting: 2-digit-padded for 0..99, natural width for >=100
    (so step 100 stays "100", not "1000").
    """

    def __init__(
        self,
        office,
        endpoint: str,
        subgroup: str,
        member_type: str,
        full_params: list[str],
        thin_params: list[str] = (),
    ):
        self._office = office
        self._endpoint = endpoint
        self._subgroup = subgroup
        self.member_types = [member_type]
        self._full_params = sorted(set(full_params))
        self._thin_params = sorted(set(thin_params))
        # Flat union surfaces the Source.params Protocol -- the reader
        # uses this to compute native_params for the model.
        self.params = sorted(set(full_params) | set(thin_params))

    @property
    def stored_member_types(self) -> list[str]:
        return self.member_types

    @staticmethod
    def _is_full_step(step: int) -> bool:
        """MF publishes the full param set at hourly steps 0..48 and at
        every-3rd-step from 51 onward (51, 54, ..., 102). The remaining
        hourly steps after 48 are the "thin" shape."""
        return step <= 48 or step % 3 == 0

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """One RemoteFile per requested step. Thin steps with no
        requested params are skipped entirely (no point downloading)."""
        init_ts = init_time.strftime("%Y%m%d%H%M")
        files: list[RemoteFile] = []
        for step in steps:
            expected = (
                self._full_params if self._is_full_step(step)
                else self._thin_params
            )
            if not expected:
                continue
            files.append(RemoteFile(
                url=self._forecast_url(init_ts, step),
                relative_path=f"{self.member_types[0]}_{step:03d}.grib",
                member_type=self.member_types[0],
                expected_params=frozenset(expected),
            ))
        return files

    def _forecast_url(self, init_ts: str, step: int) -> str:
        return (
            f"{MF_PE_BASE}/{self._endpoint}/{self._subgroup}/{init_ts}/"
            f"{self._endpoint}_{self._subgroup}_{init_ts}_{step:02d}:00.grib"
        )

    def download(self, file: RemoteFile, target: Path) -> None:
        """Sequential byterange walk over the remote .grib file. For
        each message: range-GET ~256 bytes, parse section 0 for the
        message length and the metadata (shortName, number) via the
        truncation trick. If (param, member) is in our wanted set and
        member != 0, fetch the full message body and append to target.
        Otherwise advance to the next offset.

        The first range GET reports the total file size via Content-Range;
        we use that to bound the walk -- no separate HEAD request.

        Member 0 is the control (= deterministic ARPEGE, ingested via
        the ARPEGE_EURAT01 config) -- excluded by design so we don't
        double-store the same data under cf and pf.

        Atomic write: messages accumulate in target.tmp; on success we
        atomically rename to target. Any exception unlinks the tmp file
        before propagating, so a partial download never appears as a
        valid file on disk.
        """
        wanted_params = set(file.expected_params)
        tmp = target.with_suffix(target.suffix + ".tmp")
        http = self._office.http
        try:
            with open(tmp, "wb") as out:
                self._walk_and_extract(http, file.url, wanted_params, out)
            tmp.replace(target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    # Header window for the first per-message range GET. Observed
    # PE-ARPEGE header (sections 0-6) is ~191 bytes; 256 leaves comfortable
    # margin. If the truncation parser ever returns None for a real
    # message, the window is too small and needs widening.
    _HEADER_WINDOW = 256

    def _walk_and_extract(
        self, http: httpx.Client, url: str,
        wanted_params: set[str], out,
    ) -> None:
        offset = 0
        total_size: int | None = None
        while True:
            if total_size is not None and offset >= total_size:
                return

            header_buf, total_size = self._fetch_range(
                http, url,
                offset, offset + self._HEADER_WINDOW - 1,
                total_size,
            )
            if not header_buf.startswith(b"GRIB"):
                raise ValueError(
                    f"Lost GRIB sync at offset {offset}: first 8 bytes are "
                    f"{header_buf[:8]!r}"
                )
            msg_len = struct.unpack(">Q", header_buf[8:16])[0]

            if self._message_wanted(header_buf, wanted_params):
                body, _ = self._fetch_range(
                    http, url, offset, offset + msg_len - 1, total_size,
                )
                out.write(body)

            offset += msg_len

    @staticmethod
    def _fetch_range(
        http: httpx.Client, url: str,
        start: int, end_inclusive: int,
        total_size: int | None,
    ) -> tuple[bytes, int]:
        """Range GET that streams the response: we inspect status_code
        and Content-Range BEFORE reading any body. A 200 OK (server
        ignored Range and returned the whole file) raises immediately
        and httpx closes the connection without buffering the body --
        critical for multi-GB files where a 200 would OOM us.

        Returns (body_bytes, total_size). On the first call (total_size
        is None) we parse Content-Range to learn the file size; on
        subsequent calls we just pass it through.
        """
        with http.stream(
            "GET", url, headers={"Range": f"bytes={start}-{end_inclusive}"},
        ) as r:
            if r.status_code != 206:
                # raise_for_status would let 200 through; we need the
                # tighter check. The `with` exits without reading the
                # body, so httpx tears down the connection cleanly.
                r.raise_for_status()
                raise ValueError(
                    f"Expected 206 partial content, got {r.status_code} "
                    f"from {url} -- backend doesn't support range requests"
                )
            if total_size is None:
                content_range = r.headers.get("content-range", "")
                m = re.match(r"bytes \d+-\d+/(\d+)", content_range)
                if not m:
                    raise ValueError(
                        f"No parseable Content-Range header in 206 response: "
                        f"{content_range!r}"
                    )
                total_size = int(m.group(1))
            return r.read(), total_size

    @staticmethod
    def _message_wanted(header_buf: bytes, wanted_params: set[str]) -> bool:
        """Parse the message's metadata via the truncation trick and
        decide whether to fetch its body. Returns False for any of:
        param not in wanted_params, member == 0 (the control, served
        separately), or the truncation parser couldn't find section 7
        within the header window."""
        fake_msg = _truncate_for_eccodes(header_buf)
        if fake_msg is None:
            return False
        mid = eccodes.codes_new_from_message(fake_msg)
        try:
            param = eccodes.codes_get(mid, "shortName")
            try:
                member = eccodes.codes_get(mid, "number")
            except eccodes.KeyValueNotFoundError:
                member = 0
        finally:
            eccodes.codes_release(mid)
        return param in wanted_params and member > 0


# -- Office runtime --

class _MeteoFranceOffice(Office):
    """Météo-France runtime entrypoint — inherits all Office defaults."""

    name = "meteofrance"


MeteoFranceOffice = _MeteoFranceOffice()


# -- ProductConfig --

AROME_FRANCE = ProductConfig(
    name="arome-france",
    model="arome-france",
    steps=list(range(0, 52)),             # hourly, 0-51h
    run_hours=[0, 3, 6, 9, 12, 15, 18, 21],
    earliest_release_minutes=245,         # observed: full run published init+245m..init+300m
    initial_detect_interval_seconds=60,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=300,
    source=MeteoFranceAromeSource(
        office=MeteoFranceOffice,
        endpoint="arome", subgroup="001", member_type="fc",
    ),
    analysis_steps=[0, 1, 2],
)

# Deterministic ARPEGE 0.1° EURAT01: all 4 cycles publish 0..102h
# hourly via 9 step-range packages. Lowest first-file time observed
# per cycle, minus 10 min for margin.
ARPEGE_EURAT01 = ProductConfig(
    name="arpege-eurat01",
    model="arpege-eurat01",
    steps=list(range(0, 103)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 160, 6: 213, 12: 142, 18: 214},
    initial_detect_interval_seconds=60,
    detect_interval_seconds=60,
    chase_file_timeout_seconds=300,
    source=MeteoFranceArpegeSource(
        office=MeteoFranceOffice,
        endpoint="arpege", subgroup="01", member_type="fc",
    ),
    # Each cycle tiles the next 6h of valid_times as analysis -- one run
    # per (valid_time, model) wins, with the latest run for that valid
    # time always preferred.
    analysis_steps=[0, 1, 2, 3, 4, 5],
)

# PE-ARPEGE 0.1° EURAT01: the 35-member ensemble that shares the model
# name with the deterministic ARPEGE_EURAT01 config (AIFS/IFS pattern --
# one model in the store, complementary providers under it). Member 0
# of each PE file is the control = the deterministic forecast, so the
# walker drops it at fetch time and we store only members 1..34 as pf.
PE_ARPEGE_EURAT01 = ProductConfig(
    name="pe-arpege-eurat01",
    model="arpege-eurat01",
    steps=list(range(0, 103)),
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes={0: 183, 6: 238, 12: 165, 18: 231},
    initial_detect_interval_seconds=60,
    detect_interval_seconds=60,
    chase_file_timeout_seconds=300,
    source=MeteoFrancePEArpegeSource(
        office=MeteoFranceOffice,
        endpoint="arpege", subgroup="eurat01", member_type="pf",
        full_params=[
            "2t", "2r", "10u", "10v",
            "lcc", "mcc", "hcc",
            "crr", "lsrr", "csfwe", "lsfwe",
        ],
        thin_params=["10u", "10v"],
    ),
    # No analysis steps -- cf (= deterministic ARPEGE) comes from the
    # ARPEGE_EURAT01 config, which already tiles the analysis axis.
    analysis_steps=[],
)

MeteoFranceOffice.products = [AROME_FRANCE, ARPEGE_EURAT01, PE_ARPEGE_EURAT01]
