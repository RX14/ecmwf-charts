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

    def published_slots(
        self, init_time: datetime, steps: list[int],
    ) -> frozenset[tuple[str, str, int]]:
        """Every (member type, param, step) OM slot this run will produce.

        CMC publishes one file per (param, level, step) with no step
        sparsity, so this is a plain cross product. GEPS packs all
        realizations in one file that the ingester splits into cf and pf,
        which ``stored_member_types`` already reflects.
        """
        return frozenset(
            (mt, param, step)
            for step in steps
            for mt in self.stored_member_types
            for param in self.params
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
