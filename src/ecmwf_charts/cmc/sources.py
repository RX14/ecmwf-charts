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

from ecmwf_charts.param import Param
from ecmwf_charts.source import RemoteFile, forecast_outputs, _fetch_plain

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


# CMC fixed-(param, leveltype, level) tokens to canonical Param code.
# Used for surface and TGL params where the CMC filename token uniquely
# determines the param identity. Pressure-level params are in
# _CMC_PL_PREFIX (their level varies per message). The values here are
# canonical Param code strings, handed to Param.from_code in the parser
# -- we never parse them locally.
_CMC_FIXED_PARAM = {
    "TMP_TGL_2":     "2t",
    "DPT_TGL_2":     "2d",
    "UGRD_TGL_10":   "10u",
    "VGRD_TGL_10":   "10v",
    "RH_TGL_2":      "2r",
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


def _compile_path_re(endpoint: str, filename_prefix: str, grid_string: str,
                     filename_suffix: str) -> re.Pattern:
    """Build the path regex from the per-product knobs. The endpoint
    (slash-separated path segment), filename prefix, grid string and
    optional ``_allmbrs``-style suffix come from the CMCSource ctor;
    the cycle directory, step folder, filename param token, init
    timestamp and trailing step number are extracted as named groups
    shared with the inverse URL builder.
    """
    return re.compile(
        r"^(?P<date>\d{8})/WXO-DD/" + re.escape(endpoint) + r"/"
        r"(?P<hh>\d{2})/(?P<step>\d{3})/"
        + re.escape(filename_prefix) + r"_(?P<filename_param>[A-Za-z0-9_-]+)"
        r"_" + re.escape(grid_string)
        + r"_(?P<ts>\d{10})_P(?P<step2>\d{3})"
        + re.escape(filename_suffix) + r"\.grib2$"
    )


def _param_to_file_token(param_code: str) -> str | None:
    """Build the CMC filename token for a canonical Param code, or None
    if we don't know how to encode this param in a URL. Inverse of the
    parse in ``path_to_remote_file``. The canonical code is parsed via
    ``Param.from_code`` -- we never split on ``@`` here."""
    if param_code in _CMC_SHORT_TO_FIXED:
        return _CMC_SHORT_TO_FIXED[param_code]
    try:
        p = Param.from_code(param_code)
    except ValueError:
        return None
    if p.leveltype != "isobaricInhPa":
        return None
    prefix = _CMC_SHORT_TO_PL_PREFIX.get(p.wmo_short)
    if prefix is None:
        return None
    return f"{prefix}_{p.level}"


class CMCSource:
    """Configurable source for any CMC MSC-Datamart product. One class
    covers both GDPS (15 km deterministic) and GEPS (0.5° ensemble with
    21 members per ``_allmbrs`` GRIB); the URL surroundings differ but
    the filename token convention (``TMP_ISBL_850`` etc.) is shared,
    and member-file shape (single vs allmbrs) is handled downstream in
    the ingester rather than here.

    Knobs:

    * ``endpoint`` -- path segment under ``{date}/WXO-DD/`` (slash-
      separated), e.g. ``model_gem_global/15km/grib2/lat_lon`` for GDPS
      or ``ensemble/geps/grib2/raw`` for GEPS.
    * ``filename_prefix`` -- ``CMC_glb`` (GDPS) or ``CMC_geps-raw`` (GEPS).
    * ``grid_string`` -- the grid spec inside the filename:
      ``latlon.15x.15`` for GDPS, ``latlon0p5x0p5`` for GEPS.
    * ``filename_suffix`` -- trailing token before ``.grib2``: ``""``
      for GDPS, ``_allmbrs`` for GEPS.
    * ``binding_steps`` -- which step folders to bind AMQP topics on.
    """

    name = "cmc"

    def __init__(
        self, office, params: list[str], *,
        endpoint: str,
        filename_prefix: str,
        grid_string: str,
        binding_steps: list[int],
        filename_suffix: str = "",
        member_type: str = "fc",
    ):
        self._office = office
        self.params = params
        self.member_types = [member_type]
        self.http: httpx.Client | None = None  # set by Office.run
        self._endpoint = endpoint
        self._filename_prefix = filename_prefix
        self._grid_string = grid_string
        self._filename_suffix = filename_suffix
        self._binding_steps = binding_steps
        self._path_re = _compile_path_re(
            endpoint, filename_prefix, grid_string, filename_suffix,
        )

    @property
    def stored_member_types(self) -> list[str]:
        # GEPS's ``_allmbrs`` file packs the unperturbed control (member
        # number 0) alongside the 20 perturbed members. The ingester
        # splits ef inputs into ``cf`` (member 0) and ``pf`` (the rest)
        # at storage time; the Reader keys its expected set on this
        # property, so it must advertise both buckets. Non-ef configs
        # pass through unchanged.
        out: list[str] = []
        for mt in self.member_types:
            if mt == "ef":
                out.extend(["cf", "pf"])
            else:
                out.append(mt)
        return out

    def download(self, file: RemoteFile, target: Path) -> None:
        _fetch_plain(self._office.http, file.url, target)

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
                    f"{CMC_BASE}/{date_str}/WXO-DD/{self._endpoint}/"
                    f"{cycle:02d}/{step:03d}/"
                    f"{self._filename_prefix}_{token}_{self._grid_string}"
                    f"_{ts}_P{step:03d}{self._filename_suffix}.grib2"
                )
                ep = frozenset({param})
                files.append(RemoteFile(
                    url=url,
                    relative_path=f"{mt}_{param}_{step:03d}.grib2",
                    member_type=mt,
                    dedup_key=url,
                    expected_params=ep,
                    expected_outputs=forecast_outputs(self.stored_member_types, ep, step),
                ))
        return files

    def routing_key_patterns(self) -> list[str]:
        """AMQP topic patterns this source binds to. Each pattern matches
        the *folder* level (broker routing keys don't include the
        filename), so all files for a given step folder land in one
        delivery. File-name filtering happens in ``path_to_remote_file``.

        Patterns wildcard the date segment (so day rollover doesn't
        require re-binding) and the cycle segment (we accept both 00
        and 12). The step set comes from ``binding_steps`` -- GEPS uses
        its extended-run union so Mon/Thu 00Z stepfolders > 384h are
        also bound; on non-extended cycles those folders just don't
        publish and the bindings sit idle.
        """
        topic_endpoint = self._endpoint.replace("/", ".")
        return [
            f"v02.post.*.WXO-DD.{topic_endpoint}.*.{step:03d}"
            for step in self._binding_steps
        ]

    def path_to_remote_file(self, path: str) -> LogMatch | None:
        """Reverse-parse a datamart path into a LogMatch if it belongs
        to this source. Returns None for non-matching schemes, params we
        don't ingest, pressure levels we don't care about, or malformed
        timestamps."""
        m = self._path_re.match(path)
        if m is None:
            return None
        if m["step"] != m["step2"]:
            return None

        # Normalize the level encoding variants once. GEPS suffixes TGL
        # levels with the unit (`TMP_TGL_2m`) and zero-pads ISBL levels
        # (`TMP_ISBL_0850`); both reduce to the canonical form via
        # rstrip('m') + int() before any dict lookup.
        prefix, _, level_str = m["filename_param"].rpartition("_")
        try:
            level = int(level_str.rstrip("m"))
        except ValueError:
            return None

        canonical_token = f"{prefix}_{level}"
        if canonical_token in _CMC_FIXED_PARAM:
            try:
                param = Param.from_code(_CMC_FIXED_PARAM[canonical_token])
            except ValueError:
                return None
        elif prefix in _CMC_PL_PREFIX:
            try:
                param = Param.from_grib(
                    _CMC_PL_PREFIX[prefix], "isobaricInhPa", level,
                )
            except ValueError:
                return None
        else:
            return None

        if param.code not in self.params:
            return None

        try:
            init_time = datetime.strptime(m["ts"], "%Y%m%d%H")
        except ValueError:
            return None
        if init_time.hour != int(m["hh"]):
            return None

        step = int(m["step"])
        mt = self.member_types[0]
        url = f"{CMC_BASE}/{path}"
        ep = frozenset({param.code})
        file = RemoteFile(
            url=url,
            relative_path=f"{mt}_{param.code}_{step:03d}.grib2",
            member_type=mt,
            dedup_key=url,
            expected_params=ep,
            expected_outputs=forecast_outputs(self.stored_member_types, ep, step),
        )
        return LogMatch(init_time=init_time, file=file)
