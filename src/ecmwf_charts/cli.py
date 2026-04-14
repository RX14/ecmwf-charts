"""Operational commands — rebuild and validate the GRIB store."""

import logging
import re
from datetime import datetime
from pathlib import Path

import eccodes

from ecmwf_charts.ingester import _scan_messages
from ecmwf_charts.store import GribFile, MemberType, Run, Store

log = logging.getLogger(__name__)


def rebuild(store: Store):
    """Rebuild the DB index by scanning the grib directory.

    Path convention:
        {grib_dir}/{model}/{yyyy-mm-dd-hhz}/{mt}[_{param}]_{step:03d}.grib2

    ECMWF bundles all params for a (step, mt) into one file
    (e.g. ``cf_000.grib2``). DWD publishes per-param files with the param
    name in the middle (e.g. ``fc_2t_000.grib2``). The regex accepts both.
    Messages are scanned from each GRIB file to populate byte offsets.
    """
    file_pattern = re.compile(
        r"^(?P<mt>cf|pf|ef|fc)(?:_[\w\-]+)?_(?P<step>\d{3})\.grib2$"
    )
    date_pattern = re.compile(r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})-(?P<h>\d{2})z$")

    # Collect all (model, run_dir, init_time) tuples, then sort newest-first
    # across all models so each model's latest run gets indexed early.
    all_runs = []
    for model_dir in sorted(store.grib_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        model = model_dir.name
        for run_dir in model_dir.iterdir():
            if not run_dir.is_dir():
                continue
            dm = date_pattern.match(run_dir.name)
            if not dm:
                log.warning("Skipping unrecognised run dir: %s", run_dir)
                continue
            init_time = datetime(
                int(dm["y"]), int(dm["m"]), int(dm["d"]), int(dm["h"]),
            )
            all_runs.append((model, run_dir, init_time))

    all_runs.sort(key=lambda x: x[2], reverse=True)

    count = 0
    for model, run_dir, init_time in all_runs:
        run = Run(model=model, init_time=init_time)
        store.create_run(run)

        run_count = 0
        for grib_path in sorted(run_dir.iterdir()):
            fm = file_pattern.match(grib_path.name)
            if not fm:
                continue

            member_type = MemberType(fm["mt"])
            step = int(fm["step"])
            messages = _scan_messages(grib_path)
            params = sorted(set(m.param for m in messages))
            log.info("[rebuild] %s %s %s step %d: %s (%d messages)",
                     model, run_dir.name, fm["mt"], step, params, len(messages))

            store.register_grib(run, step, member_type, grib_path, messages)
            run_count += 1

        log.info("[rebuild] %s %s: %d files", model, run_dir.name, run_count)
        count += run_count

    log.info("[rebuild] Done: %d files registered", count)


_SHAPE_PATTERN = re.compile(r"^(?P<shape>.+)_(\d{3})\.grib2$")


def validate(store: Store) -> list[str]:
    """Check GRIB files.

    Verifies files sharing a filename "shape" (everything before the
    ``_NNN.grib2`` step suffix) have the same message count across all
    steps. For ECMWF that means ``cf`` files are compared among
    themselves; for DWD per-param files, ``fc_2t`` files are compared
    among themselves (separately from ``fc_2d``), since each param has a
    fixed number of messages per file independent of step.
    Returns a list of error descriptions.
    """
    errors = []
    for run in store.list_runs():
        files = store.get_grib_files(run)
        run_label = f"{run.model} {run.init_time:%Y-%m-%d %Hz}"

        by_shape: dict[str, dict[int, GribFile]] = {}
        for f in files:
            m = _SHAPE_PATTERN.match(f.file_path.name)
            if not m:
                log.warning("[validate] %s: unrecognised filename %s",
                            run_label, f.file_path.name)
                continue
            by_shape.setdefault(m["shape"], {})[f.step] = f

        for shape, step_files in by_shape.items():
            if 0 not in step_files:
                log.warning("[validate] %s %s: no step 0, skipping",
                            run_label, shape)
                continue

            expected = _count_messages(step_files[0].file_path)
            bad = 0
            for step, gf in sorted(step_files.items()):
                if step == 0:
                    continue
                actual = _count_messages(gf.file_path)
                if actual != expected:
                    msg = (
                        f"{run_label} {shape} step {step}: "
                        f"{actual} messages, expected {expected}"
                    )
                    log.warning("[validate] %s", msg)
                    errors.append(msg)
                    bad += 1

            if bad == 0:
                log.info("[validate] %s %s: %d steps OK (%d messages each)",
                         run_label, shape, len(step_files), expected)
            else:
                log.warning("[validate] %s %s: %d/%d steps bad",
                            run_label, shape, bad, len(step_files))

    if not errors:
        log.info("[validate] All files valid")
    else:
        log.warning("[validate] %d bad files found", len(errors))
    return errors


def _count_messages(grib_path: Path) -> int:
    with open(grib_path, "rb") as f:
        return eccodes.codes_count_in_file(f)
