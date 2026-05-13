"""DWD ICON open data Sources — DwdSource (legacy bz2 scheme) and
DwdV1Source (v1 plain GRIB2 scheme, used for ICON-D2-RUC and its EPS).

Both schemes publish one GRIB per (step, param), with WMO shortNames in
the file body but DWD's local-table param names in the URL path
(_WMO_TO_DWD_PARAM). The unstructured-grid coordinate files (clat/clon)
are shipped in the repo under ``grids/icon-d2/``; the Reader loads them
directly.
"""

import bz2
from datetime import datetime
from pathlib import Path

import httpx
from httpx_retries import Retry

from ecmwf_charts.products import Office, ProductConfig
from ecmwf_charts.source import RemoteFile, _fetch_plain


DWD_BASE = "https://opendata.dwd.de/weather/nwp"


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


# WMO shortName → DWD URL-path param name. DWD publishes per-param files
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


class _DwdSourceBase:
    """Base for DWD ICON open data sources.

    Subclasses provide URL construction and download mechanics.
    ``member_type`` labels every RemoteFile — ``"fc"`` for deterministic,
    ``"pf"`` for ensemble (no control member in DWD ensembles).
    """

    def __init__(
        self,
        endpoint: str,
        member_type: str,
        params: list[str],
    ):
        self._endpoint = endpoint
        self.member_types = [member_type]
        self.params = params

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
                files.append(RemoteFile(
                    url=self._forecast_url(init_time, step, param),
                    relative_path=f"{self.member_types[0]}_{param}_{step:03d}.grib2",
                    step=step,
                    member_type=self.member_types[0],
                    expected_params=frozenset({param}),
                ))
        return files

    def _forecast_url(self, init_time: datetime, step: int, param: str) -> str:
        raise NotImplementedError

    def download(self, http: httpx.Client, file: RemoteFile, target: Path) -> None:
        raise NotImplementedError


class DwdSource(_DwdSourceBase):
    """Legacy DWD URL scheme — bz2-compressed, flat directory per run hour."""

    def download(self, http: httpx.Client, file: RemoteFile, target: Path) -> None:
        _fetch_bz2(http, file.url, target)

    def _forecast_url(self, init_time: datetime, step: int, param: str) -> str:
        dt = init_time.strftime("%Y%m%d%H")
        hh = init_time.strftime("%H")
        dwd_param = _WMO_TO_DWD_PARAM[param]
        return (
            f"{DWD_BASE}/{self._endpoint}/grib/{hh}/{dwd_param}/"
            f"{self._endpoint}_germany_icosahedral_single-level_"
            f"{dt}_{step:03d}_2d_{dwd_param}.grib2.bz2"
        )


class DwdV1Source(_DwdSourceBase):
    """DWD v1 URL scheme — uncompressed GRIB2, ISO timestamps.

    Used by ICON-D2-RUC (deterministic) and ICON-D2-RUC-EPS (ensemble).
    For ensemble products, ``n_members`` > 0 and files_for_run returns
    one RemoteFile per member. Each member is downloaded independently;
    the ingester accumulates members on disk and reconverts the OM file
    after each arrival.
    """

    def __init__(
        self,
        endpoint: str,
        member_type: str,
        params: list[str],
        n_members: int = 0,
    ):
        super().__init__(endpoint, member_type, params)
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
                if self._n_members == 0:
                    files.append(RemoteFile(
                        url=self._forecast_url(init_time, step, param),
                        relative_path=f"{self.member_types[0]}_{param}_{step:03d}.grib2",
                        step=step,
                        member_type=self.member_types[0],
                        expected_params=param_expected,
                    ))
                else:
                    for m in range(1, self._n_members + 1):
                        files.append(RemoteFile(
                            url=self._forecast_url(init_time, step, param, member=m),
                            relative_path=f"{self.member_types[0]}_{param}_{step:03d}_m{m:02d}.grib2",
                            step=step,
                            member_type=self.member_types[0],
                            member=m,
                            n_members=self._n_members,
                            expected_params=param_expected,
                        ))
        return files

    def download(self, http: httpx.Client, file: RemoteFile, target: Path) -> None:
        _fetch_plain(http, file.url, target)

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


# -- ProductConfigs --

_ICON_D2_PARAMS = ["2t", "2d", "10u", "10v", "tp", "tcc"]  # same WMO shortNames; DwdSource translates at URL boundary
_ICON_D2_STEPS = list(range(0, 49))           # hourly, 0-48h
_ICON_D2_RUN_HOURS = [0, 3, 6, 9, 12, 15, 18, 21]

ICON_D2_SINGLE = ProductConfig(
    name="icon-d2-single",
    model="icon-d2",
    steps=_ICON_D2_STEPS,
    run_hours=_ICON_D2_RUN_HOURS,
    earliest_release_minutes=43,         # empirical: step 0 publishes ~44m after init
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=300,      # step 1 drops ~3min after step 0
    source=DwdSource(
        endpoint="icon-d2", member_type="fc", params=_ICON_D2_PARAMS,
    ),
    analysis_steps=[0, 1, 2],
)

ICON_D2_ENS = ProductConfig(
    name="icon-d2-ens",
    model="icon-d2",
    steps=_ICON_D2_STEPS,
    run_hours=_ICON_D2_RUN_HOURS,
    earliest_release_minutes=91,         # empirical: EPS step 0 publishes ~92m after init
    initial_detect_interval_seconds=30,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=300,      # step 1 drops ~3min after step 0
    source=DwdSource(
        endpoint="icon-d2-eps", member_type="pf", params=_ICON_D2_PARAMS,
    ),
)

ICON_D2_RUC = ProductConfig(
    name="icon-d2-ruc",
    model="icon-d2-ruc",
    steps=list(range(0, 15)),             # hourly, 0-14h
    run_hours=list(range(0, 24)),         # every hour
    earliest_release_minutes=29,          # empirical: median 30m, min 30m
    initial_detect_interval_seconds=30,
    detect_interval_seconds=60,
    chase_file_timeout_seconds=150,
    source=DwdV1Source(
        endpoint="icon-d2-ruc", member_type="fc", params=_ICON_D2_PARAMS,
    ),
    analysis_steps=[0],
)

ICON_D2_RUC_EPS = ProductConfig(
    name="icon-d2-ruc-eps",
    model="icon-d2-ruc",
    steps=list(range(0, 15)),             # hourly, 0-14h
    run_hours=list(range(0, 24)),         # every hour
    earliest_release_minutes=29,          # empirical: same as RUC det
    initial_detect_interval_seconds=30,
    detect_interval_seconds=60,
    chase_file_timeout_seconds=150,
    source=DwdV1Source(
        endpoint="icon-d2-ruc-eps", member_type="pf", params=_ICON_D2_PARAMS,
        n_members=20,
    ),
)


# -- Office config --

# DWD opendata is permissive on concurrent connections — bump the downloader
# pool to 4 conns, and let the scheduler client keep idle HEAD connections
# open for the httpx default 5s (no point thrashing).
DWDOffice = Office(
    name="dwd",
    products=[ICON_D2_SINGLE, ICON_D2_ENS, ICON_D2_RUC, ICON_D2_RUC_EPS],
    downloader_limits=httpx.Limits(max_connections=4),
    downloader_retry=Retry(
        total=5, backoff_factor=15, max_backoff_wait=600,
        status_forcelist=frozenset([429, 500, 502, 503, 504]),
    ),
    downloader_timeout=httpx.Timeout(connect=10.0, read=300.0, write=10.0, pool=600.0),
    scheduler_limits=httpx.Limits(max_connections=1, keepalive_expiry=5.0),
    scheduler_timeout=httpx.Timeout(10.0),
)
