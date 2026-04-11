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

            run_count = 0
            for grib_path in sorted(run_dir.iterdir()):
                fm = file_pattern.match(grib_path.name)
                if not fm:
                    continue

                member_type = MemberType(fm["mt"])
                step = int(fm["step"])
                params = _read_params(grib_path)
                log.info("[rebuild] %s %s %s step %d: %s",
                         model, run_dir.name, fm["mt"], step, params)

                store.register_grib(run, step, member_type, grib_path, params)
                run_count += 1

            log.info("[rebuild] %s %s: %d files", model, run_dir.name, run_count)
            count += run_count

    log.info("[rebuild] Done: %d files registered", count)


def validate(store: Store) -> list[str]:
    """Check GRIB files and indexes.

    - Verifies each step has the same message count as step 0.
    - Deletes stale .gidx indexes that eccodes can't read.

    Returns a list of error descriptions.
    """
    errors = []
    bad_indexes = 0
    for run in store.list_runs():
        files = store.get_grib_files(run)
        run_label = f"{run.model} {run.init_time:%Y-%m-%d %Hz}"

        by_type: dict[str, dict[int, GribFile]] = {}
        for f in files:
            by_type.setdefault(f.member_type.value, {})[f.step] = f

            # Check .gidx
            index_path = f.file_path.with_suffix(".gidx")
            if index_path.exists():
                try:
                    idx = eccodes.codes_index_read(str(index_path))
                    eccodes.codes_index_release(idx)
                except eccodes.GribInternalError:
                    log.warning("[validate] Deleting stale index: %s", index_path)
                    index_path.unlink()
                    bad_indexes += 1

        for mt, step_files in by_type.items():
            if 0 not in step_files:
                log.warning("[validate] %s %s: no step 0, skipping", run_label, mt)
                continue

            expected = _count_messages(step_files[0].file_path)
            bad = 0
            for step, gf in sorted(step_files.items()):
                if step == 0:
                    continue
                actual = _count_messages(gf.file_path)
                if actual != expected:
                    msg = f"{run_label} {mt} step {step}: {actual} messages, expected {expected}"
                    log.warning("[validate] %s", msg)
                    errors.append(msg)
                    bad += 1

            if bad == 0:
                log.info("[validate] %s %s: %d steps OK (%d messages each)",
                         run_label, mt, len(step_files), expected)
            else:
                log.warning("[validate] %s %s: %d/%d steps bad",
                            run_label, mt, bad, len(step_files))

    if bad_indexes:
        log.info("[validate] Deleted %d stale indexes", bad_indexes)
    if not errors:
        log.info("[validate] All files valid")
    else:
        log.warning("[validate] %d bad files found", len(errors))
    return errors


def reindex(store: Store):
    """Build .gidx indexes for any GRIB files missing one."""
    created = 0
    for run in store.list_runs():
        run_label = f"{run.model} {run.init_time:%Y-%m-%d %Hz}"
        run_created = 0
        for gf in store.get_grib_files(run):
            index_path = gf.file_path.with_suffix(".gidx")
            if index_path.exists():
                continue
            if not gf.file_path.exists():
                log.warning("[reindex] Missing: %s", gf.file_path)
                continue
            idx = eccodes.codes_index_new_from_file(str(gf.file_path), ["shortName"])
            eccodes.codes_index_write(idx, str(index_path))
            eccodes.codes_index_release(idx)
            run_created += 1
        if run_created:
            log.info("[reindex] %s: %d indexes created", run_label, run_created)
        created += run_created

    log.info("[reindex] Created %d indexes", created)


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
