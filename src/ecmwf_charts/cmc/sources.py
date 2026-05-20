"""CMC Datamart Sources -- CMCSource for the GDPS deterministic feed.

CMC publishes GRIB2 files at ``https://dd.weather.gc.ca/{YYYYMMDD}/WXO-DD/...``
with per-(param, level, step) files. Internally the GRIBs use the WMO
parameter encoding, but the URL paths use CMC's local short-name
convention (``TMP_ISBL_850`` rather than ``t``); this module translates
between the two and validates that the path matches a configured
member type / pressure-level set before claiming it.
"""

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx

from ecmwf_charts.source import RemoteFile, _fetch_plain

log = logging.getLogger(__name__)


CMC_BASE = "https://dd.weather.gc.ca"


@dataclass(frozen=True)
class LogMatch:
    """Result of recognising a CMC datamart path as belonging to a Source.

    Carries ``init_time`` alongside the RemoteFile because the path is
    the carrier of init_time -- the office needs it to look up or
    create the Run row before dispatch. Mirrors DWD's LogMatch shape.
    """
    init_time: datetime
    file: RemoteFile


# CMC fixed-(param, leveltype, level) tokens to WMO canonical short.
# Used for surface and TGL params where the CMC filename token uniquely
# determines the WMO short. Pressure-level params are in _CMC_PL_PREFIX
# (their level varies per message).
_CMC_FIXED_PARAM = {
    "TMP_TGL_2":     "2t",
    "DPT_TGL_2":     "2d",
    "UGRD_TGL_10":   "10u",
    "VGRD_TGL_10":   "10v",
    "APCP_SFC_0":    "tp",
    "TCDC_SFC_0":    "tcc",
}

# CMC pressure-level prefixes -- ``{PREFIX}_{level}`` after stripping
# the trailing level integer. The level (in hPa) is captured separately
# and combined into the canonical ``{short}@{level}hPa`` Param code.
_CMC_PL_PREFIX = {
    "TMP_ISBL":  "t",
    "UGRD_ISBL": "u",
    "VGRD_ISBL": "v",
    "SPFH_ISBL": "q",
    "RH_ISBL":   "r",
}

# Reverse lookups used by ``files_for_run`` to build URLs from our
# canonical param codes. Built once at import; kept colocated with the
# forward tables so adding a CMC param updates both directions.
_CMC_SHORT_TO_FIXED = {v: k for k, v in _CMC_FIXED_PARAM.items()}
_CMC_SHORT_TO_PL_PREFIX = {v: k for k, v in _CMC_PL_PREFIX.items()}


# Datamart path patterns. GDPS (15km deterministic) lives under
# ``{date}/WXO-DD/model_gem_global/15km/grib2/lat_lon/{cycle:02d}/{step:03d}/``;
# the filename encodes the param + level type + level + grid + init + step.
# The cycle directory and the init-time timestamp inside the filename
# are redundant; we cross-check them and reject malformed paths.
_GDPS_PATH_RE = re.compile(
    r"^(?P<date>\d{8})/WXO-DD/model_gem_global/15km/grib2/lat_lon/"
    r"(?P<hh>\d{2})/(?P<step>\d{3})/"
    r"CMC_glb_(?P<filename_param>[A-Z0-9_-]+)"
    r"_latlon\.15x\.15_(?P<ts>\d{10})_P(?P<step2>\d{3})\.grib2$"
)


def _param_to_file_token(param: str) -> str | None:
    """Build the CMC filename token for a canonical Param code, or None
    if we don't know how to encode this param in a URL. Inverse of the
    parse in ``path_to_remote_file``."""
    if param in _CMC_SHORT_TO_FIXED:
        return _CMC_SHORT_TO_FIXED[param]
    if "@" in param:
        short, _, suffix = param.partition("@")
        if not suffix.endswith("hPa"):
            return None
        try:
            level = int(suffix.removesuffix("hPa"))
        except ValueError:
            return None
        prefix = _CMC_SHORT_TO_PL_PREFIX.get(short)
        if prefix is None:
            return None
        return f"{prefix}_{level}"
    return None


class CMCSource:
    """CMC GDPS deterministic source (15km global lat-lon).

    Event-driven: ``path_to_remote_file`` reverse-parses an AMQP-announced
    path into a RemoteFile + init_time when the path matches one of our
    configured params, returning None otherwise. The Office dispatch
    loop tries each product's source in turn until one claims the path.
    """

    name = "cmc"

    def __init__(self, office, params: list[str], member_type: str = "fc"):
        self._office = office
        self.params = params
        self.member_types = [member_type]
        self.http: httpx.Client | None = None  # set by Office.run

    @property
    def stored_member_types(self) -> list[str]:
        return self.member_types

    def download(self, file: RemoteFile, target: Path) -> None:
        _fetch_plain(self._office.http, file.url, target)

    def dedup_url(self, url: str) -> str:
        return url

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """Enumerate every (param, step) file we'd ingest for a run.

        Event-driven dispatch doesn't need this -- AMQP brings each file
        to us. But the CLI's rebuild path calls
        ``source_for_model(model).files_for_run(...)`` to reconstruct
        URLs from the on-disk OM filenames, so we satisfy the protocol.
        The URLs returned here must round-trip through
        ``path_to_remote_file`` to keep dedup consistent across the
        reactive and rebuild flows.
        """
        files: list[RemoteFile] = []
        mt = self.member_types[0]
        date_str = init_time.strftime("%Y%m%d")
        ts = init_time.strftime("%Y%m%d%H")
        cycle = init_time.hour
        for step in steps:
            for param in self.params:
                token = _param_to_file_token(param)
                if token is None:
                    continue
                url = (
                    f"{CMC_BASE}/{date_str}/WXO-DD/model_gem_global/"
                    f"15km/grib2/lat_lon/{cycle:02d}/{step:03d}/"
                    f"CMC_glb_{token}_latlon.15x.15_{ts}_P{step:03d}.grib2"
                )
                files.append(RemoteFile(
                    url=url,
                    relative_path=f"{mt}_{param}_{step:03d}.grib2",
                    member_type=mt,
                    expected_params=frozenset({param}),
                ))
        return files

    def routing_key_patterns(self) -> list[str]:
        """AMQP topic patterns this source binds to. Each pattern matches
        the *folder* level (broker routing keys don't include the
        filename), so all files for a given step folder land in one
        delivery. File-name filtering happens in ``path_to_remote_file``.

        Patterns wildcard the date segment (so day rollover doesn't
        require re-binding) and the cycle segment (we accept both 00
        and 12), targeting only the step folders 0..240 by 3h.
        """
        return [
            f"v02.post.*.WXO-DD.model_gem_global.15km.grib2.lat_lon.*.{step:03d}"
            for step in range(0, 241, 3)
        ]

    def path_to_remote_file(self, path: str) -> LogMatch | None:
        """Reverse-parse a datamart path into a LogMatch if it belongs
        to this source. Returns None for non-matching schemes, params we
        don't ingest, pressure levels we don't care about, or malformed
        timestamps."""
        m = _GDPS_PATH_RE.match(path)
        if m is None:
            return None
        if m["step"] != m["step2"]:
            return None
        fp = m["filename_param"]

        # Surface / TGL: fixed mapping
        param_code = _CMC_FIXED_PARAM.get(fp)
        if param_code is None:
            # Pressure-level: split off trailing level integer
            prefix, _, level_str = fp.rpartition("_")
            try:
                level = int(level_str)
            except ValueError:
                return None
            short = _CMC_PL_PREFIX.get(prefix)
            if short is None:
                return None
            param_code = f"{short}@{level}hPa"

        if param_code not in self.params:
            return None

        try:
            init_time = datetime.strptime(m["ts"], "%Y%m%d%H")
        except ValueError:
            return None
        if init_time.hour != int(m["hh"]):
            return None

        step = int(m["step"])
        mt = self.member_types[0]
        file = RemoteFile(
            url=f"{CMC_BASE}/{path}",
            relative_path=f"{mt}_{param_code}_{step:03d}.grib2",
            member_type=mt,
            expected_params=frozenset({param_code}),
        )
        return LogMatch(init_time=init_time, file=file)
