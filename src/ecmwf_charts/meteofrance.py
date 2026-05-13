"""Météo-France open data Source — MeteoFranceDataGouvSource for AROME-France
served via data.gouv.fr's bulk-package scheme.

A "package" (e.g. SP1, SP2) bundles many params at one step into a single
GRIB file. Filtering to the params we actually ingest happens at conversion
time via the ingester's expected_params defense; the download itself is a
single unfiltered streaming GET per package.
"""

from datetime import datetime
from pathlib import Path

import httpx
from httpx_retries import Retry

from ecmwf_charts.products import Office, ProductConfig
from ecmwf_charts.source import RemoteFile, _fetch_plain


MF_DATA_GOUV_BASE = "https://object.files.data.gouv.fr/meteofrance-pnt/pnt"


_AROME_FRANCE_PARAMS = [
    "2t", "2r", "10u", "10v", "max_10efg", "max_10nfg",
    "sp", "hcc", "mcc", "lcc",
    "tirf", "tsnowp", "tgrp", "CAPE_INS",
]


class MeteoFranceDataGouvSource:
    """Météo-France open data via data.gouv.fr — bulk GRIB per (step, package).

    A "package" (e.g. SP1, SP2) bundles many params at one step into a single
    GRIB file. The ingester filters to `params` at conversion time using the
    expected_params defense; the download itself is unfiltered (a single
    streaming GET per package).

    URL pattern:
        {base}/{run_iso}Z/{endpoint}/{subgroup}/{package}/
        {endpoint}__{subgroup}__{package}__{step:02d}H__{run_iso}Z.grib2
    """

    def __init__(
        self,
        endpoint: str,
        subgroup: str,
        member_type: str,
        packages: list[str],
        params: list[str] | None = None,
    ):
        self._endpoint = endpoint
        self._subgroup = subgroup
        self.member_types = [member_type]
        self._packages = packages
        self.params = params if params is not None else list(_AROME_FRANCE_PARAMS)

    @property
    def stored_member_types(self) -> list[str]:
        return self.member_types

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """All files for a run, ordered step-first then package-within-step."""
        expected = frozenset(self.params)
        files = []
        for step in steps:
            for package in self._packages:
                files.append(RemoteFile(
                    url=self._forecast_url(init_time, step, package),
                    relative_path=f"{self.member_types[0]}_{package}_{step:03d}.grib2",
                    step=step,
                    member_type=self.member_types[0],
                    expected_params=expected,
                ))
        return files

    def _forecast_url(self, init_time: datetime, step: int, package: str) -> str:
        iso = init_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        return (
            f"{MF_DATA_GOUV_BASE}/{iso}/{self._endpoint}/{self._subgroup}/{package}/"
            f"{self._endpoint}__{self._subgroup}__{package}__{step:02d}H__{iso}.grib2"
        )

    def download(self, http: httpx.Client, file: RemoteFile, target: Path) -> None:
        _fetch_plain(http, file.url, target)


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
    source=MeteoFranceDataGouvSource(
        endpoint="arome", subgroup="001", member_type="fc",
        packages=["SP1", "SP2"],
    ),
    analysis_steps=[0, 1, 2],
)


# -- Office config --

METEOFRANCEOffice = Office(
    name="meteofrance",
    products=[AROME_FRANCE],
    downloader_limits=httpx.Limits(max_connections=4),
    downloader_retry=Retry(
        total=5, backoff_factor=15, max_backoff_wait=600,
        status_forcelist=frozenset([429, 500, 502, 503, 504]),
    ),
    downloader_timeout=httpx.Timeout(connect=10.0, read=300.0, write=10.0, pool=600.0),
    scheduler_limits=httpx.Limits(max_connections=1, keepalive_expiry=5.0),
    scheduler_timeout=httpx.Timeout(10.0),
)
