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


class MeteoFranceDataGouvSource:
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
                    step=step,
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
    source=MeteoFranceDataGouvSource(
        office=MeteoFranceOffice,
        endpoint="arome", subgroup="001", member_type="fc",
    ),
    analysis_steps=[0, 1, 2],
)

MeteoFranceOffice.products = [AROME_FRANCE]
