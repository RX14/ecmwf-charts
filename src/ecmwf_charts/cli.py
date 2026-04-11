"""Operational commands — rebuild and validate the GRIB store."""

import logging
import re
from datetime import datetime
from pathlib import Path

import eccodes

from ecmwf_charts.store import GribFile, MemberType, Run, Store

log = logging.getLogger(__name__)


def rebuild(store: Store):
    """Rebuild the DB index by scanning the grib directory.

    Path convention: {grib_dir}/{model}/{yyyy-mm-dd-hhz}/{mt}_{step:03d}.grib2
    Params are read from each GRIB file via eccodes.
    """
    file_pattern = re.compile(r"^(?P<mt>cf|pf|ef|fc)_(?P<step>\d{3})\.grib2$")
    date_pattern = re.compile(r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})-(?P<h>\d{2})z$")

    count = 0
    for model_dir in sorted(store.grib_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        model = model_dir.name

        for run_dir in sorted(model_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            dm = date_pattern.match(run_dir.name)
            if not dm:
                log.warning("Skipping unrecognised run dir: %s", run_dir)
                continue

            init_time = datetime(
                int(dm["y"]), int(dm["m"]), int(dm["d"]), int(dm["h"]),
            )
            run = Run(model=model, init_time=init_time)
            store.create_run(run)

            for grib_path in sorted(run_dir.iterdir()):
                fm = file_pattern.match(grib_path.name)
                if not fm:
                    continue

                member_type = MemberType(fm["mt"])
                step = int(fm["step"])
                params = _read_params(grib_path)

                store.register_grib(run, step, member_type, grib_path, params)
                count += 1

    log.info("Rebuilt index: %d grib files registered", count)


def validate(store: Store) -> list[str]:
    """Check that all steps in each run have the same message count as step 0.

    Returns a list of error descriptions for bad files.
    """
    errors = []
    for run in store.list_runs():
        files = store.get_grib_files(run)

        by_type: dict[str, dict[int, GribFile]] = {}
        for f in files:
            by_type.setdefault(f.member_type.value, {})[f.step] = f

        for mt, step_files in by_type.items():
            if 0 not in step_files:
                continue

            expected = _count_messages(step_files[0].file_path)
            for step, gf in sorted(step_files.items()):
                if step == 0:
                    continue
                actual = _count_messages(gf.file_path)
                if actual != expected:
                    msg = (f"{run.model} {run.init_time:%Y-%m-%d %Hz} "
                           f"{mt} step {step}: {actual} messages, expected {expected}")
                    log.warning(msg)
                    errors.append(msg)

    if not errors:
        log.info("All files valid")
    else:
        log.warning("%d bad files found", len(errors))
    return errors


def _count_messages(grib_path: Path) -> int:
    with open(grib_path, "rb") as f:
        return eccodes.codes_count_in_file(f)


def _read_params(grib_path: Path) -> list[str]:
    params = []
    with open(grib_path, "rb") as f:
        while True:
            msgid = eccodes.codes_grib_new_from_file(f)
            if msgid is None:
                break
            try:
                name = eccodes.codes_get(msgid, "shortName")
                if name not in params:
                    params.append(name)
            finally:
                eccodes.codes_release(msgid)
    return params
