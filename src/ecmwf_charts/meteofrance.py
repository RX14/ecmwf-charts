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

MeteoFranceOffice.products = [AROME_FRANCE, ARPEGE_EURAT01]
