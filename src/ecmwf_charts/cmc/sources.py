"""CMC Datamart Sources: a base class plus one class per filename
scheme.

CMC publishes GRIB2 files at ``https://dd.weather.gc.ca/{YYYYMMDD}/WXO-DD/...``
with per-(param, level, step) files. Two schemes are live: the GDPS
deterministic feed uses the MSC standardized nomenclature
(``{ts}_MSC_GDPS_{var}_{level}_{grid}_PT{step}H.grib2``), the GEPS
ensemble feed the CMC local one (``CMC_geps-raw_{token}_{grid}_{ts}_P{step}_allmbrs.grib2``).
Internally the GRIBs use the WMO parameter encoding, but the URL paths
use CMC's naming; each class translates its scheme's file tokens to
canonical Param codes and validates that the path matches a configured
member type / param set before claiming it.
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
    "ARAIN_SFC_0":   "arain",
    "ASNOW_SFC_0":   "sfwe",
    "AFRAIN_SFC_0":  "fp",
    "AICEP_SFC_0":   "ip",
    "WEASD_SFC_0":   "sdwe",
    "SNOD_SFC_0":    "sd",
}

# CMC pressure-level prefixes -- ``{PREFIX}_{level}`` after stripping
# the trailing level integer. The level (in hPa) is captured separately
# and combined into the canonical ``{short}@{level}hPa`` Param code.
_CMC_PL_PREFIX = {
    "TMP_ISBL":  "t",
}

# MSC standardized nomenclature tokens to canonical Param code, keyed on
# the whole filename token (variable and level together). Authority: the
# MSC legacy-vs-standard correspondence table.
_GDPS_FIXED_PARAM = {
    "AirTemp_AGL-2m":             "2t",
    "DewPoint_AGL-2m":            "2d",
    "WindU_AGL-10m":              "10u",
    "WindV_AGL-10m":              "10v",
    "TotalCloudCover_Sfc":        "tcc",
    "Precip-Accum_Sfc":           "tp",
    "ConvectivePrecip-Accum_Sfc": "cp",
    "Rain-Accum_Sfc":             "arain",
    "Snow-Accum_Sfc":             "sfwe",
    "FreezingRain-Accum_Sfc":     "fp",
    "IcePellets-Accum_Sfc":       "ip",
    "SnowDepth_Sfc":              "sd",
    "SnowDensity_Sfc":            "sden",
    "PrecipType-Instant_Sfc":     "ptype",
}

# GDPS pressure-level prefixes: ``{PREFIX}-{level}`` after stripping the
# trailing level integer (``AirTemp_IsbL-0850``). The level (in hPa) is
# captured separately and combined into the canonical ``{short}@{level}hPa``
# Param code.
_GDPS_PL_PREFIX = {
    "AirTemp_IsbL":  "t",
}

def _compile_path_re(endpoint: str, filename_prefix: str, grid_string: str,
                     filename_suffix: str) -> re.Pattern:
    """Build the path regex from the per-product knobs. The endpoint
    (slash-separated path segment), filename prefix, grid string and
    optional ``_allmbrs``-style suffix come from the CMCSource ctor;
    the cycle directory, step folder, filename param token, init
    timestamp and trailing step number are extracted as named groups.
    """
    return re.compile(
        r"^(?P<date>\d{8})/WXO-DD/" + re.escape(endpoint) + r"/"
        r"(?P<hh>\d{2})/(?P<step>\d{3})/"
        + re.escape(filename_prefix) + r"_(?P<filename_param>[A-Za-z0-9_-]+)"
        r"_" + re.escape(grid_string)
        + r"_(?P<ts>\d{10})_P(?P<step2>\d{3})"
        + re.escape(filename_suffix) + r"\.grib2$"
    )



def _compile_gdps_path_re(endpoint: str) -> re.Pattern:
    """Build the path regex for the MSC standardized GDPS nomenclature.
    The init timestamp leads the filename, the token after ``MSC_GDPS_``
    spans variable and level as one string, and the step is ISO
    ``PT{hhh}H``; the directory cycle hour, step folder, filename
    timestamp and filename step are extracted as named groups.
    """
    return re.compile(
        r"^(?P<date>\d{8})/WXO-DD/" + re.escape(endpoint) + r"/"
        r"(?P<hh>\d{2})/(?P<step>\d{3})/"
        r"(?P<ts>\d{8}T\d{2})Z_MSC_GDPS_"
        r"(?P<filename_param>[A-Za-z0-9_-]+)"
        r"_LatLon0\.15_PT(?P<step2>\d{3})H\.grib2$"
    )

class _CMCSourceBase:
    """Shared machinery for CMC MSC Datamart sources.

    Subclasses own the filename scheme: path regex, token-to-Param
    translation, and ``path_to_remote_file``. Member handling (the GEPS
    allmbrs split into cf/pf), slot enumeration, download and AMQP topic
    bindings are common to every CMC product.
    """

    name = "cmc"

    def __init__(
        self, office, params: list[str], *,
        endpoint: str,
        binding_steps: list[int],
        member_type: str = "fc",
        param_steps: dict[str, frozenset[int]] | None = None,
    ):
        self._office = office
        self.params = params
        self.member_types = [member_type]
        self.http: httpx.Client | None = None  # set by Office.run
        self._endpoint = endpoint
        self._binding_steps = binding_steps
        self._param_steps = param_steps or {}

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

    def published_slots(
        self, init_time: datetime, steps: list[int],
    ) -> frozenset[tuple[str, str, int]]:
        """Every (member type, param, step) OM slot this run will produce.

        One file per (param, level, step). GEPS packs all realizations in
        one file that the ingester splits into cf and pf, which
        ``stored_member_types`` already reflects. Params listed in
        ``param_steps`` publish only at those steps (a product can run
        some params at a finer cadence than others); params absent from
        it publish at every step.
        """
        return frozenset(
            (mt, param, step)
            for step in steps
            for mt in self.stored_member_types
            for param in self.params
            if param not in self._param_steps or step in self._param_steps[param]
        )

    def download(self, file: RemoteFile, target: Path) -> None:
        _fetch_plain(self._office.http, file.url, target)

    def routing_key_patterns(self) -> list[str]:
        """AMQP topic patterns this source binds to. Each pattern matches
        the *folder* level (broker routing keys don't include the
        filename), so all files for a given step folder land in one
        delivery. File-name filtering happens in ``path_to_remote_file``.

        Patterns wildcard the date segment (so day rollover doesn't
        require re-binding) and the cycle segment (we accept both 00
        and 12). The step set comes from ``binding_steps``; folders that
        publish nothing we ingest just sit idle.
        """
        topic_endpoint = self._endpoint.replace("/", ".")
        return [
            f"v02.post.*.WXO-DD.{topic_endpoint}.*.{step:03d}"
            for step in self._binding_steps
        ]

    def _log_match(
        self, init_time: datetime, path: str, param: Param, step: int,
    ) -> LogMatch:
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


class CMCGepsSource(_CMCSourceBase):
    """CMC local filename scheme, used by the GEPS ensemble feed:
    ``{prefix}_{token}_{grid}_{ts}_P{step}[_allmbrs].grib2``.

    The filename token uses CMC's local short-name convention
    (``TMP_ISBL_850`` rather than ``t``), which ``_CMC_FIXED_PARAM`` and
    ``_CMC_PL_PREFIX`` translate to canonical Param codes.
    """

    def __init__(
        self, office, params: list[str], *,
        endpoint: str,
        filename_prefix: str,
        grid_string: str,
        binding_steps: list[int],
        filename_suffix: str = "",
        member_type: str = "fc",
        param_steps: dict[str, frozenset[int]] | None = None,
    ):
        super().__init__(office, params, endpoint=endpoint,
                         binding_steps=binding_steps, member_type=member_type,
                         param_steps=param_steps)
        self._filename_prefix = filename_prefix
        self._grid_string = grid_string
        self._filename_suffix = filename_suffix
        self._path_re = _compile_path_re(
            endpoint, filename_prefix, grid_string, filename_suffix,
        )

    def path_to_remote_file(self, path: str) -> LogMatch | None:
        """Reverse-parse a datamart path into a LogMatch if it belongs to
        this source. Returns None for non-matching schemes, params we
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

        return self._log_match(init_time, path, param, int(m["step"]))


class CMCGdpsSource(_CMCSourceBase):
    """MSC standardized GDPS nomenclature:
    ``{YYYYMMDD}T{HH}Z_MSC_GDPS_{token}_LatLon0.15_PT{step}H.grib2``.

    The init timestamp leads the filename and the step uses ISO period
    form. ``token`` spans variable and level as one string
    (``AirTemp_AGL-2m``, ``Precip-Accum_Sfc``), keyed whole in
    ``_GDPS_FIXED_PARAM``; pressure levels vary per message and resolve
    through ``_GDPS_PL_PREFIX`` (``AirTemp_IsbL-0850``).
    """

    def __init__(
        self, office, params: list[str], *,
        endpoint: str,
        binding_steps: list[int],
        member_type: str = "fc",
        param_steps: dict[str, frozenset[int]] | None = None,
    ):
        super().__init__(office, params, endpoint=endpoint,
                         binding_steps=binding_steps, member_type=member_type,
                         param_steps=param_steps)
        self._path_re = _compile_gdps_path_re(endpoint)

    def path_to_remote_file(self, path: str) -> LogMatch | None:
        """Reverse-parse a datamart path into a LogMatch if it belongs to
        this source. Returns None for non-matching schemes, tokens we
        don't ingest (including the rolling-window precip variants and
        the JSON sidecars), pressure levels we don't care about, or
        malformed timestamps."""
        m = self._path_re.match(path)
        if m is None:
            return None
        if m["step"] != m["step2"]:
            return None

        token = m["filename_param"]
        if token in _GDPS_FIXED_PARAM:
            try:
                param = Param.from_code(_GDPS_FIXED_PARAM[token])
            except ValueError:
                return None
        else:
            prefix, _, level_str = token.rpartition("-")
            if prefix not in _GDPS_PL_PREFIX:
                return None
            try:
                param = Param.from_grib(
                    _GDPS_PL_PREFIX[prefix], "isobaricInhPa", int(level_str),
                )
            except ValueError:
                return None

        if param.code not in self.params:
            return None

        try:
            init_time = datetime.strptime(m["ts"], "%Y%m%dT%H")
        except ValueError:
            return None
        if init_time.hour != int(m["hh"]):
            return None

        return self._log_match(init_time, path, param, int(m["step"]))
