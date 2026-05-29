"""DWD ICON open data Sources — DWDSource (legacy bz2 scheme) and
DWDV1Source (v1 plain GRIB2 scheme, used for ICON-D2-RUC and its EPS).

Both schemes publish one GRIB per (step, param), with WMO shortNames in
the file body but DWD's local-table param names in the URL path
(_WMO_TO_DWD_PARAM). The unstructured-grid coordinate files (clat/clon)
are shipped in the repo under ``grids/icon-d2/``; the Reader loads them
directly.
"""

import bz2
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx

from ecmwf_charts.source import RemoteFile, forecast_outputs, _fetch_plain

log = logging.getLogger(__name__)


DWD_BASE = "https://opendata.dwd.de/weather/nwp"


@dataclass(frozen=True)
class LogMatch:
    """The result of recognising a published alda.log path as belonging
    to a Source. Carries ``init_time`` alongside the RemoteFile because
    the path is the carrier of init_time -- the office needs it to look
    up or create the Run row before dispatch.

    ``init_time`` is kept off RemoteFile (RemoteFile stays run-agnostic;
    the legacy files_for_run path threads init_time through the call
    context). This dataclass is the inverse-of-files_for_run output for
    event-driven flows.
    """
    init_time: datetime
    file: RemoteFile


def _fetch_bz2(http: httpx.Client, url: str, target: Path) -> None:
    """Stream-download a .bz2 URL, decompress, write atomically to target."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    decompressor = bz2.BZ2Decompressor()
    try:
        with http.stream("GET", url) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1024 * 1024):
                    f.write(decompressor.decompress(chunk))
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# WMO shortName -> DWD URL-path param name. DWD publishes per-param files
# under directories named after their local convention; the GRIB contents
# themselves use WMO shortNames (what the Store stores).
_WMO_TO_DWD_PARAM = {
    "2t": "t_2m",
    "2d": "td_2m",
    "10u": "u_10m",
    "10v": "v_10m",
    "tp": "tot_prec",
    "tcc": "clct",
}
_DWD_TO_WMO_PARAM = {v: k for k, v in _WMO_TO_DWD_PARAM.items()}


# alda.log path scheme for DWDSource. Wildcards over the bits that vary
# across the ICON family (domain: germany/global/europe; grid layout:
# icosahedral/regular-lat-lon; filename param case: lower/upper; the
# ICON-D2 ``_2d`` infix that's gone in newer models). The matcher just
# extracts endpoint, run hour, step, and param; the source validates
# endpoint and param against its own config before claiming the path.
_DWD_PATH_RE = re.compile(
    r"^nwp/(?P<endpoint>[a-z0-9-]+)/grib/(?P<hh>\d{2})/(?P<dwd_param>[a-z0-9_]+)/"
    r"(?P=endpoint)_[a-z]+_[a-z-]+_single-level_"
    r"(?P<ts>\d{10})_(?P<step>\d{3})(?:_2d)?_(?P<filename_param>[A-Za-z0-9_]+)"
    r"\.grib2\.bz2$"
)

# alda.log path scheme for DWDV1Source (v1 scheme; uppercase DWD param,
# ISO timestamp, optional /e/<mm>/ segment for ensemble members).
#
# DWD records v1 entries in alda.log as bare ``v1/...`` while the actual
# download URL has them under ``/weather/nwp/v1/...``. Entries under
# ``nwp/`` (icon-d2 etc.) do keep their ``nwp/`` prefix in alda.log -- v1
# is its own top-level namespace from DWD's logging perspective, so the
# regex starts at ``v1/m/...`` to match what alda.log actually emits.
_DWD_V1_PATH_RE = re.compile(
    r"^v1/m/(?P<endpoint>[a-z0-9-]+)/p/(?P<dwd_param>[A-Z0-9_]+)/"
    r"r/(?P<iso>\d{4}-\d{2}-\d{2}T\d{2}:\d{2})"
    r"(?:/e/(?P<member>\d{2}))?"
    r"/s/PT(?P<step>\d{3})H00M\.grib2$"
)


class _DWDSourceBase:
    """Base for DWD ICON open data sources.

    Subclasses provide URL construction and download mechanics.
    ``member_type`` labels every RemoteFile — ``"fc"`` for deterministic,
    ``"pf"`` for ensemble (no control member in DWD ensembles).
    """

    def __init__(
        self,
        office,
        endpoint: str,
        member_type: str,
        params: list[str],
        # The four URL-shape knobs that vary across the ICON family:
        # ICON-D2 (germany / icosahedral / lower / _2d_ infix),
        # ICON global (global / icosahedral / upper / no infix),
        # ICON-EPS (global / icosahedral / lower / no infix),
        # ICON-EU (europe / regular-lat-lon / upper / no infix),
        # ICON-EU-EPS (europe / icosahedral / lower / no infix).
        domain: str = "germany",
        grid_layout: str = "icosahedral",
        filename_param_case: str = "lower",
        legacy_d2_infix: bool = True,
    ):
        self._office = office
        self._endpoint = endpoint
        self.member_types = [member_type]
        self.params = params
        self._domain = domain
        self._grid_layout = grid_layout
        self._filename_param_case = filename_param_case
        self._legacy_d2_infix = legacy_d2_infix

    @property
    def stored_member_types(self) -> list[str]:
        return self.member_types

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run, ordered step-first then param-within-step."""
        files = []
        for step in steps:
            for param in self.params:
                url = self._forecast_url(init_time, step, param)
                ep = frozenset({param})
                files.append(RemoteFile(
                    url=url,
                    relative_path=f"{self.member_types[0]}_{param}_{step:03d}.grib2",
                    member_type=self.member_types[0],
                    dedup_key=url,
                    expected_params=ep,
                    expected_outputs=forecast_outputs(self.stored_member_types, ep, step),
                ))
        return files

    def _forecast_url(self, init_time: datetime, step: int, param: str) -> str:
        raise NotImplementedError

    def download(self, file: RemoteFile, target: Path) -> None:
        raise NotImplementedError


class DWDSource(_DWDSourceBase):
    """Legacy DWD URL scheme — bz2-compressed, flat directory per run hour."""

    def download(self, file: RemoteFile, target: Path) -> None:
        _fetch_bz2(self._office.http, file.url, target)

    def _forecast_url(self, init_time: datetime, step: int, param: str) -> str:
        dt = init_time.strftime("%Y%m%d%H")
        hh = init_time.strftime("%H")
        dwd_param = _WMO_TO_DWD_PARAM[param]
        filename_param = (
            dwd_param.upper() if self._filename_param_case == "upper"
            else dwd_param
        )
        infix = "_2d" if self._legacy_d2_infix else ""
        return (
            f"{DWD_BASE}/{self._endpoint}/grib/{hh}/{dwd_param}/"
            f"{self._endpoint}_{self._domain}_{self._grid_layout}_single-level_"
            f"{dt}_{step:03d}{infix}_{filename_param}.grib2.bz2"
        )

    def path_to_remote_file(self, path: str) -> LogMatch | None:
        """Inverse of files_for_run: parse an alda.log path and return a
        LogMatch if it belongs to this source. Returns None for paths
        from other endpoints, params not in our config, or unrelated
        schemes (radar, satellite, v1)."""
        m = _DWD_PATH_RE.match(path)
        if m is None or m["endpoint"] != self._endpoint:
            return None
        wmo = _DWD_TO_WMO_PARAM.get(m["dwd_param"])
        if wmo is None or wmo not in self.params:
            return None
        try:
            init_time = datetime.strptime(m["ts"], "%Y%m%d%H")
        except ValueError:
            return None
        # Directory hh and filename's hour are redundant; if they disagree
        # the path is malformed or from a scheme we don't understand.
        if init_time.hour != int(m["hh"]):
            return None
        step = int(m["step"])
        url = self._forecast_url(init_time, step, wmo)
        ep = frozenset({wmo})
        file = RemoteFile(
            url=url,
            relative_path=f"{self.member_types[0]}_{wmo}_{step:03d}.grib2",
            member_type=self.member_types[0],
            dedup_key=url,
            expected_params=ep,
            expected_outputs=forecast_outputs(self.stored_member_types, ep, step),
        )
        return LogMatch(init_time=init_time, file=file)


class DWDV1Source(_DWDSourceBase):
    """DWD v1 URL scheme — uncompressed GRIB2, ISO timestamps.

    Used by ICON-D2-RUC (deterministic) and ICON-D2-RUC-EPS (ensemble).
    For ensemble products, ``n_members`` > 0 and files_for_run returns
    one RemoteFile per member. Each member is downloaded independently;
    the ingester accumulates members on disk and reconverts the OM file
    after each arrival.
    """

    def __init__(
        self,
        office,
        endpoint: str,
        member_type: str,
        params: list[str],
        n_members: int = 0,
    ):
        super().__init__(office, endpoint, member_type, params)
        self._n_members = n_members

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run, ordered step-first then param-within-step.

        For ensemble products, each member is a separate RemoteFile.
        """
        files = []
        for step in steps:
            for param in self.params:
                param_expected = frozenset({param})
                eo = forecast_outputs(self.stored_member_types, param_expected, step)
                if self._n_members == 0:
                    url = self._forecast_url(init_time, step, param)
                    files.append(RemoteFile(
                        url=url,
                        relative_path=f"{self.member_types[0]}_{param}_{step:03d}.grib2",
                        member_type=self.member_types[0],
                        dedup_key=url,
                        expected_params=param_expected,
                        expected_outputs=eo,
                    ))
                else:
                    bucket_key = re.sub(
                        r"/e/\d+/", "/e/*/",
                        self._forecast_url(init_time, step, param, member=1),
                    )
                    for m in range(1, self._n_members + 1):
                        files.append(RemoteFile(
                            url=self._forecast_url(init_time, step, param, member=m),
                            relative_path=f"{self.member_types[0]}_{param}_{step:03d}_m{m:02d}.grib2",
                            member_type=self.member_types[0],
                            dedup_key=bucket_key,
                            member=m,
                            n_members=self._n_members,
                            expected_params=param_expected,
                            expected_outputs=eo,
                        ))
        return files

    def download(self, file: RemoteFile, target: Path) -> None:
        _fetch_plain(self._office.http, file.url, target)

    def _forecast_url(
        self, init_time: datetime, step: int, param: str, *, member: int | None = None,
    ) -> str:
        iso = init_time.strftime("%Y-%m-%dT%H:%M")
        dwd_param = _WMO_TO_DWD_PARAM[param].upper()
        if member is None:
            return (
                f"{DWD_BASE}/v1/m/{self._endpoint}/p/{dwd_param}/"
                f"r/{iso}/s/PT{step:03d}H00M.grib2"
            )
        return (
            f"{DWD_BASE}/v1/m/{self._endpoint}/p/{dwd_param}/"
            f"r/{iso}/e/{member:02d}/s/PT{step:03d}H00M.grib2"
        )

    def path_to_remote_file(self, path: str) -> LogMatch | None:
        """Inverse of files_for_run for the v1 scheme. A deterministic
        source (n_members=0) only claims paths without /e/<mm>/; an
        ensemble source only claims paths with it.
        """
        m = _DWD_V1_PATH_RE.match(path)
        if m is None or m["endpoint"] != self._endpoint:
            return None
        member_str = m["member"]
        is_ensemble_path = member_str is not None
        if is_ensemble_path != (self._n_members > 0):
            return None
        # v1 paths carry uppercase DWD names; translate back to WMO.
        wmo = _DWD_TO_WMO_PARAM.get(m["dwd_param"].lower())
        if wmo is None or wmo not in self.params:
            return None
        try:
            init_time = datetime.strptime(m["iso"], "%Y-%m-%dT%H:%M")
        except ValueError:
            return None
        step = int(m["step"])
        if is_ensemble_path:
            member = int(member_str)
            if member < 1 or member > self._n_members:
                # Above-range members surface as a warning: DWD may have
                # silently extended the ensemble and our config needs to
                # be bumped. Below-range (member 00) is rejected silently
                # because the v1 convention is members 01..n_members.
                if member > self._n_members:
                    log.warning(
                        "[%s] alda.log path has member %d but n_members=%d; "
                        "ignoring. DWD may have extended the ensemble -- "
                        "consider bumping n_members in config.",
                        self._endpoint, member, self._n_members,
                    )
                return None
            ep = frozenset({wmo})
            member_url = self._forecast_url(init_time, step, wmo, member=member)
            bucket_key = re.sub(r"/e/\d+/", "/e/*/", member_url)
            file = RemoteFile(
                url=member_url,
                relative_path=f"{self.member_types[0]}_{wmo}_{step:03d}_m{member:02d}.grib2",
                member_type=self.member_types[0],
                dedup_key=bucket_key,
                member=member,
                n_members=self._n_members,
                expected_params=ep,
                expected_outputs=forecast_outputs(self.stored_member_types, ep, step),
            )
        else:
            ep = frozenset({wmo})
            url = self._forecast_url(init_time, step, wmo)
            file = RemoteFile(
                url=url,
                relative_path=f"{self.member_types[0]}_{wmo}_{step:03d}.grib2",
                member_type=self.member_types[0],
                dedup_key=url,
                expected_params=ep,
                expected_outputs=forecast_outputs(self.stored_member_types, ep, step),
            )
        return LogMatch(init_time=init_time, file=file)
