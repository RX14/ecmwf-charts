"""Met Office open-data Source — the Unified Model (UM) on public S3.

All four products are UM configurations, split along two axes: domain (global
lat/lon vs UK 2 km LAEA) and deterministic vs ensemble. Each publishes NetCDF
on public anonymous S3 buckets (eu-west-2), generally one file per
(param, step), with some files containing multiple level-qualified parameters.
The ingester reads each file's CF metadata to self-identify the params
(standard_name + height coord, forecast_period_bnds for accumulation windows),
so the source only has to enumerate keys and stream the bytes — it never tells
the reader what's inside a file.

Two model ids, each pairing a deterministic and an ensemble stream (the CMC
``gem`` pattern: det + spread on one chart):

* ``ukmo-global`` on lat/lon grids — global deterministic (``fc``, 10 km,
  ``met-office-atmospheric-model-data``) and MOGREPS-G (``ef`` → cf/pf split,
  20 km, ``met-office-global-ensemble-model-data``).
* ``ukmo-uk`` on the one 2 km LAEA grid — UKV (``fc``,
  ``met-office-atmospheric-model-data``, no net shortwave so no full UTCI) and
  MOGREPS-UK (``ef`` → cf/pf split, a time-lagged 3-member run with member 0 the
  control on the cycles that carry it, ``met-office-uk-ensemble-model-data``).

Layout differs per product: the deterministic streams are a flat ``{init}Z/``
run dir, the ensembles are date-hierarchical ``{YYYY}/{MM}/{DD}/T{HH}Z/``. All
name files by the *valid* time (init+step):
``{valid}Z-PT{step:04d}H00M-{mo_name}.nc``.

Precip is gap-derived, not separately configured: at each step S≥1 the
accumulation window equals the gap to the previous step (hourly steps →
PT01H → ``tp~1h``, 3-hourly → ``tp~3h``, 6-hourly → ``tp~6h``), matching how
the buckets publish ``precipitation_accumulation-PT0Nh`` files.
"""

from datetime import datetime, timedelta
from pathlib import Path

import boto3
import httpx
from botocore import UNSIGNED
from botocore.config import Config

from ecmwf_charts.param import Param
from ecmwf_charts.products import Office, ProductConfig
from ecmwf_charts.source import RemoteFile, _s3_full_file


_MO_REGION = "eu-west-2"
_DET_BUCKET = "met-office-atmospheric-model-data"       # UM global det + UKV
_ENS_BUCKET = "met-office-global-ensemble-model-data"   # MOGREPS-G
_UK_ENS_BUCKET = "met-office-uk-ensemble-model-data"    # MOGREPS-UK

# Anonymous S3 client for the public Met Office buckets. Adaptive retry rides
# out the cold-key 503 SlowDown bursts that show up before S3 auto-scales a
# partition; the client-wide RetryQuota is already defanged process-wide by
# ecmwf.py (imported via offices.py) so max_attempts is the sole cap.
_s3 = boto3.client(
    "s3",
    region_name=_MO_REGION,
    config=Config(
        signature_version=UNSIGNED,
        retries={"mode": "adaptive", "max_attempts": 10},
        max_pool_connections=32,
    ),
)


def _det_prefix(init_time: datetime) -> str:
    return f"global-deterministic-10km/{init_time:%Y%m%dT%H%M}Z/"


def _ens_prefix(init_time: datetime) -> str:
    return f"global-ensemble/{init_time:%Y/%m/%d}/T{init_time:%H%M}Z/"


# UK regional layouts mirror the global ones: UKV is a flat run dir (in the
# shared atmospheric bucket), MOGREPS-UK is date-hierarchical.
def _uk_det_prefix(init_time: datetime) -> str:
    return f"uk-deterministic-2km/{init_time:%Y%m%dT%H%M}Z/"


def _uk_ens_prefix(init_time: datetime) -> str:
    return f"uk-ensemble/{init_time:%Y/%m/%d}/T{init_time:%H%M}Z/"


# Canonical param code → Met Office descriptive filename stem. Only the
# instantaneous surface params; precip is handled via the gap-derived
# precipitation_accumulation files in files_for_run.
_METOFFICE_NAMES = {
    "2t":     "temperature_at_screen_level",
    "2d":     "temperature_of_dew_point_at_screen_level",
    "tcc":    "cloud_amount_of_total_cloud",
    "10si":   "wind_speed_at_10m",
    "10wdir": "wind_direction_at_10m",
    # Surface radiation + radiative skin temp for the MRT recipe. Present in
    # MOGREPS-G; the deterministic product lacks net shortwave, so it never
    # lists these (see _MOGREPS_G_PARAMS) and so never requests a stem.
    "ssrd":   "radiation_flux_in_shortwave_total_downward_at_surface",
    "fdir":   "radiation_flux_in_shortwave_direct_downward_at_surface",
    "ssr":    "radiation_flux_in_shortwave_net_at_surface",
    "strd":   "radiation_flux_in_longwave_downward_at_surface",
    "skt":    "temperature_at_surface",
}

_METOFFICE_LEVEL_NAMES = {
    ("cc", "isobaricInhPa"): "cloud_amount_on_pressure_levels",
    ("z", "isobaricInhPa"): "geopotential_height_on_pressure_levels",
}
_METOFFICE_PRESSURES = [
    1000, 975, 950, 925, 900, 850, 800, 750, 700, 650,
    600, 550, 500, 450, 400, 375, 350, 325, 300, 275,
    250, 225, 200, 175, 150, 125, 100, 70, 50, 40, 30,
    20, 10,
]
_METOFFICE_PRESSURE_PARAMS = [
    f"{short}@{pressure}hPa"
    for short in ("cc", "z")
    for pressure in _METOFFICE_PRESSURES
]


class MetOfficeSource:
    """Met Office NetCDF on public S3. Files may contain one or more logical
    parameters per step; downloads stream the whole object via the shared
    anonymous-S3 helper. The scheduler
    detects/chases via httpx HEAD on the same HTTPS URL.

    ``run_prefix`` is a callable mapping init_time to the bucket key prefix —
    the only structural difference between the flat det layout and the
    date-hierarchical ensemble one.
    """

    def __init__(
        self, office, bucket: str, run_prefix, member_type: str,
        params: list[str], no_step0_params: frozenset[str] = frozenset(),
        param_steps: dict[str, frozenset[int]] | None = None,
        control_hours: frozenset[int] = frozenset(),
    ):
        self._office = office
        self._bucket = bucket
        self._run_prefix = run_prefix
        self.member_types = [member_type]
        self.params = params
        # Params with no step-0 field. MOGREPS-UK omits the step-0 radiation
        # snapshot (fluxes + skin temp start at step 1), unlike MOGREPS-G which
        # carries them from step 0; enumerating them at step 0 would 404.
        self._no_step0_params = no_step0_params
        self._param_steps = param_steps or {}
        # Init hours whose cycle carries a control member. MOGREPS-UK is
        # time-lagged: only 05/11/17/23z carry realization 0 (→ cf); every
        # other cycle is three perturbed members (pf only). Empty means every
        # cycle has the full member set (fc streams, MOGREPS-G).
        self._control_hours = control_hours
        self.http: httpx.Client | None = None  # set by Office.run; unused (S3)

    @property
    def stored_member_types(self) -> list[str]:
        # MOGREPS-G packs all 18 realizations in one file; the ingester splits
        # ef into cf (member 0, the control) + pf (the rest), so advertise
        # both buckets. fc passes through unchanged.
        out: list[str] = []
        for mt in self.member_types:
            out.extend(["cf", "pf"] if mt == "ef" else [mt])
        return out

    def member_types_for(self, init_time: datetime) -> list[str]:
        """The member types this cycle actually publishes. Same as
        ``stored_member_types`` except a control-cycle stream drops cf on the
        cycles that carry no control member -- so neither the download
        expected-set nor the reader expect a cf file that never arrives."""
        mts = self.stored_member_types
        if self._control_hours and init_time.hour not in self._control_hours:
            return [mt for mt in mts if mt != "cf"]
        return mts

    def _slots(self, steps: list[int]) -> list[tuple[frozenset[str], str, int]]:
        """The (param codes, MO filename stem, step) this run publishes, in
        publication order. One entry per file -- a stem can carry several
        codes, as the pressure-level cloud files do.

        The single declaration of which params exist at which steps: the
        download enumeration below and the reader's expected set both read
        it, so sparsity is stated once. Instantaneous params appear at every
        step bar those a product omits at step 0 or publishes on its own
        cadence; precip is gap-derived.
        """
        out: list[tuple[frozenset[str], str, int]] = []

        instant: dict[str, set[str]] = {}
        for code in self.params:
            if code in _METOFFICE_NAMES:
                name = _METOFFICE_NAMES[code]
            else:
                param = Param.from_code(code)
                name = _METOFFICE_LEVEL_NAMES.get((param.wmo_short, param.leveltype))
            if name is not None:
                instant.setdefault(name, set()).add(code)

        for step in steps:
            for name, codes in instant.items():
                step_codes = frozenset(
                    code for code in codes
                    if (code not in self._param_steps or
                        step in self._param_steps[code])
                    and (step != 0 or code not in self._no_step0_params)
                )
                if not step_codes:
                    continue
                out.append((step_codes, name, step))

        # Precip windows we ingest, as hours (tp~1h → 1). A step gap produces
        # an accumulation file only for windows in this set, so a grid gap we
        # don't carry never emits a stray code. Nothing at step 0 -- an
        # accumulation needs a predecessor.
        precip_windows = {
            Param.from_code(p).period for p in self.params if p.startswith("tp~")
        }
        if precip_windows:
            prev: int | None = None
            for step in steps:
                if prev is not None:
                    window = step - prev
                    if window in precip_windows:
                        out.append((
                            frozenset({f"tp~{window}h"}),
                            f"precipitation_accumulation-PT{window:02d}H",
                            step,
                        ))
                prev = step
        return out

    def published_slots(
        self, init_time: datetime, steps: list[int],
    ) -> frozenset[tuple[str, str, int]]:
        """Every (member type, param, step) OM slot this run will produce."""
        mts = self.member_types_for(init_time)
        return frozenset(
            (mt, code, step)
            for codes, _, step in self._slots(steps)
            for code in codes
            for mt in mts
        )

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]:
        """One download per published slot.

        Each file's slots are the run's slots narrowed to the param and step
        that file carries, so what the ingester is told to produce can only
        ever be a subset of what the reader is told to expect.
        """
        mt = self.member_types[0]
        run_slots = self.published_slots(init_time, steps)
        return [
            self._file(init_time, step, mo_name, mt, codes, frozenset(
                s for s in run_slots if s[1] in codes and s[2] == step
            ))
            for codes, mo_name, step in self._slots(steps)
        ]

    def _file(
        self, init_time: datetime, step: int, mo_name: str, mt: str,
        codes: frozenset[str], outputs: frozenset[tuple[str, str, int]],
    ) -> RemoteFile:
        valid = init_time + timedelta(hours=step)
        filename = f"{valid:%Y%m%dT%H%M}Z-PT{step:04d}H00M-{mo_name}.nc"
        url = (
            f"https://{self._bucket}.s3.{_MO_REGION}.amazonaws.com/"
            f"{self._run_prefix(init_time)}{filename}"
        )
        return RemoteFile(
            url=url,
            relative_path=f"{mt}_{mo_name}_{step:03d}.nc",
            member_type=mt,
            dedup_key=url,
            expected_params=codes,
            expected_outputs=outputs,
        )

    def download(self, file: RemoteFile, target: Path) -> None:
        """Stream the S3 object whole. The key is the URL path after the
        bucket host. No HTTP-origin fallback (the bucket is the only source),
        so a miss raises and the ingester retries -- the ingester logs the
        failure with the file context, so we pass no log_label (no per-file
        size spam across a thousand-file run)."""
        key = file.url.split(".amazonaws.com/", 1)[1]
        if not _s3_full_file(_s3, self._bucket, key, target):
            raise FileNotFoundError(f"S3 object missing: {key}")


# -- Office runtime --

class _MetOfficeOffice(Office):
    """Met Office runtime entrypoint. Default detect-poll scheduler; downloads
    go through the anonymous S3 client, not the httpx downloader."""

    name = "metoffice"
    ingester_workers = 8
    scheduler_limits = httpx.Limits(max_connections=4, keepalive_expiry=5.0)


MetOfficeOffice = _MetOfficeOffice()


# -- ProductConfigs --

_METOFFICE_SURFACE = ["2t", "2d", "tcc", "10si", "10wdir"]
# Radiation + skin temp feeding the MRT recipe -> full UTCI. MOGREPS-G only:
# the deterministic product omits net shortwave, so it can't serve MRT and
# would 404 chasing a file that doesn't exist.
_METOFFICE_RADIATION = ["ssrd", "fdir", "ssr", "strd", "skt"]
_UM_DET_PARAMS = _METOFFICE_SURFACE + ["tp~1h", "tp~3h", "tp~6h"]
_MOGREPS_G_PARAMS = _METOFFICE_SURFACE + _METOFFICE_RADIATION + _METOFFICE_PRESSURE_PARAMS + ["tp~1h", "tp~3h"]  # no 6 h window
# UKV mirrors the global deterministic: no net shortwave, so no radiation / no
# full UTCI. All-hourly steps mean only the 1 h precip window ever occurs.
_UKV_PARAMS = _METOFFICE_SURFACE + ["tp~1h"]
# MOGREPS-UK carries net shortwave, so it serves the full radiation recipe.
_MOGREPS_UK_PARAMS = _METOFFICE_SURFACE + _METOFFICE_RADIATION + ["tp~1h"]

# UM-det: 00/12Z run to 168 h, 06/18Z to 69 h. Hourly out to 54 h, then
# 3-hourly, then 6-hourly on the long cycles.
_UM_DET_STEPS_LONG = list(range(0, 55)) + list(range(57, 145, 3)) + list(range(150, 169, 6))
_UM_DET_STEPS_SHORT = list(range(0, 55)) + list(range(57, 70, 3))

# MOGREPS-G: all four cycles identical, hourly to 132 h then 3-hourly to 246 h.
_MOGREPS_G_STEPS = list(range(0, 133)) + list(range(135, 247, 3))
_MOGREPS_G_PRESSURE_STEPS = frozenset(
    list(range(0, 55)) + list(range(57, 247, 3))
)

# UKV runs every hour in three lengths, all hourly: nowcast (0-12 h), short
# (0-54 h) at 00/06/09/12/18/21Z, medium (0-120 h) at 03/15Z; every other hour
# is a nowcast.
_UKV_NOWCAST_STEPS = list(range(0, 13))
_UKV_SHORT_STEPS = list(range(0, 55))
_UKV_MEDIUM_STEPS = list(range(0, 121))
_UKV_SHORT_HOURS = {0, 6, 9, 12, 18, 21}
_UKV_MEDIUM_HOURS = {3, 15}
_UKV_STEPS = {
    h: _UKV_MEDIUM_STEPS if h in _UKV_MEDIUM_HOURS
    else _UKV_SHORT_STEPS if h in _UKV_SHORT_HOURS
    else _UKV_NOWCAST_STEPS
    for h in range(24)
}

# MOGREPS-UK: every cycle hourly to 126 h.
_MOGREPS_UK_STEPS = list(range(0, 127))

# MOGREPS-UK cycles carrying a control member (realization 0 → cf), per the Met
# Office user guide: 1 control + 2 perturbed at 05/11/17/23z, 3 perturbed
# elsewhere. On the other 20 cycles cf is never published.
_MOGREPS_UK_CONTROL_HOURS = frozenset({5, 11, 17, 23})


UM_GLOBAL_DET = ProductConfig(
    name="ukmo-um-global-det",
    model="ukmo-global",
    steps={0: _UM_DET_STEPS_LONG, 6: _UM_DET_STEPS_SHORT,
           12: _UM_DET_STEPS_LONG, 18: _UM_DET_STEPS_SHORT},
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=330,        # first file rock-steady at +331m (2026 era)
    initial_detect_interval_seconds=60,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=1020,     # 17 min: clears the ~15 min t=0->t1 stall
    source=MetOfficeSource(
        office=MetOfficeOffice, bucket=_DET_BUCKET, run_prefix=_det_prefix,
        member_type="fc", params=_UM_DET_PARAMS,
    ),
    analysis=True,
)

MOGREPS_G = ProductConfig(
    name="mogreps-g",
    model="ukmo-global",
    steps=_MOGREPS_G_STEPS,
    run_hours=[0, 6, 12, 18],
    earliest_release_minutes=390,        # first file rock-steady at +391m (2026 era)
    initial_detect_interval_seconds=60,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=1020,     # 17 min: clears the ~16 min roving inter-step stall
    source=MetOfficeSource(
        office=MetOfficeOffice, bucket=_ENS_BUCKET, run_prefix=_ens_prefix,
        member_type="ef", params=_MOGREPS_G_PARAMS,
        param_steps={param: _MOGREPS_G_PRESSURE_STEPS for param in _METOFFICE_PRESSURE_PARAMS},
    ),
)

UKV = ProductConfig(
    name="ukv",
    model="ukmo-uk",
    steps=_UKV_STEPS,
    run_hours=list(range(24)),
    earliest_release_minutes=196,        # measured first-file floor; a long tail lands later
    initial_detect_interval_seconds=60,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=1020,
    source=MetOfficeSource(
        office=MetOfficeOffice, bucket=_DET_BUCKET, run_prefix=_uk_det_prefix,
        member_type="fc", params=_UKV_PARAMS,
    ),
    analysis=True,
)

MOGREPS_UK = ProductConfig(
    name="mogreps-uk",
    model="ukmo-uk",
    steps=_MOGREPS_UK_STEPS,
    run_hours=list(range(24)),
    # First file lands ~226m in, but the 126h run keeps publishing for ~60m
    # (last step ~287m). The deadline is init+60+release, so 230 puts it at
    # init+290 -- ~3m past the last step, enough for the 30s chase retry to
    # catch it. Below this the run is cut off before its final steps. ~91% of
    # runs finish; the rest publish their tail out to ~316m and lose it.
    earliest_release_minutes=230,
    initial_detect_interval_seconds=60,
    detect_interval_seconds=300,
    chase_file_timeout_seconds=1020,
    source=MetOfficeSource(
        office=MetOfficeOffice, bucket=_UK_ENS_BUCKET, run_prefix=_uk_ens_prefix,
        member_type="ef", params=_MOGREPS_UK_PARAMS,
        no_step0_params=frozenset(_METOFFICE_RADIATION),
        control_hours=_MOGREPS_UK_CONTROL_HOURS,
    ),
)

MetOfficeOffice.products = [UM_GLOBAL_DET, MOGREPS_G, UKV, MOGREPS_UK]
