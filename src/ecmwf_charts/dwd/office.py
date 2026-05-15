"""DWD office runtime and ProductConfig instances.

Today this inherits everything from the default detect-poll Office; an
upcoming change replaces ``run()`` with an alda.log-driven event loop
that dispatches downloads as DWD publishes them, instead of HEAD-polling
each expected file.
"""

from ecmwf_charts.products import Office, ProductConfig

from ecmwf_charts.dwd.sources import DwdSource, DwdV1Source


class _DwdOffice(Office):
    """DWD runtime entrypoint — inherits all Office defaults.

    DWD opendata is permissive on concurrent connections so the default
    4-conn pool + 5s scheduler keepalive applies as-is.
    """

    name = "dwd"


DWDOffice = _DwdOffice()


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
        office=DWDOffice,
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
        office=DWDOffice,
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
        office=DWDOffice,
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
        office=DWDOffice,
        endpoint="icon-d2-ruc-eps", member_type="pf", params=_ICON_D2_PARAMS,
        n_members=20,
    ),
)

DWDOffice.products = [ICON_D2_SINGLE, ICON_D2_ENS, ICON_D2_RUC, ICON_D2_RUC_EPS]
