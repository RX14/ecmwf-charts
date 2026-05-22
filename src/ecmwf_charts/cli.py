"""Operational commands — rebuild, validate, and migrate the forecast store."""

import logging
import re
from datetime import datetime, timedelta
from pathlib import Path

from omfiles import OmFileReader

from ecmwf_charts.offices import OFFICES
from ecmwf_charts.store import MemberType, Store

log = logging.getLogger(__name__)


# -- Shared helpers --

_DATE_PATTERN = re.compile(
    r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})-(?P<h>\d{2})z$"
)
_OM_PATTERN = re.compile(
    r"^(?P<param>[\w]+)_(?P<step>\d{3})_(?P<mt>cf|pf|ef|fc)\.om$"
)


def _source_for_model(model: str):
    """Look up the Source for a model by asking each office in turn."""
    for office in OFFICES:
        source = office.source_for_model(model)
        if source is not None:
            return source
    return None


def _scan_runs(data_dir: Path) -> list[tuple[str, Path, datetime]]:
    """Discover (model, run_dir, init_time) tuples, newest first."""
    runs = []
    for model_dir in sorted(data_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for run_dir in model_dir.iterdir():
            if not run_dir.is_dir():
                continue
            dm = _DATE_PATTERN.match(run_dir.name)
            if not dm:
                log.warning("Skipping unrecognised run dir: %s", run_dir)
                continue
            init_time = datetime(
                int(dm["y"]), int(dm["m"]), int(dm["d"]), int(dm["h"]),
            )
            runs.append((model_dir.name, run_dir, init_time))
    runs.sort(key=lambda x: x[2], reverse=True)
    return runs


def _dedup_lookup(model: str, init_time: datetime, steps: list[int]) -> dict[str, str]:
    """Build relative_path → dedup_key mapping from the Source's
    files_for_run. The store's source_url column is the dedup_key, not
    the raw download URL, so the rebuild matches what the ingester
    would have written on first ingest."""
    source = _source_for_model(model)
    if source is None:
        return {}
    files = source.files_for_run(init_time, steps)
    return {f.relative_path: f.dedup_key for f in files}


# -- rebuild --

def rebuild(store: Store):
    """Rebuild the DB index by scanning .om files on disk.

    Path convention:
        {data_dir}/{model}/{yyyy-mm-dd-hhz}/{param}_{step:03d}_{mt}.om
    """
    count = 0
    for model, run_dir, init_time in _scan_runs(store.data_dir):
        run = store.create_run(model, init_time)

        # Collect steps for URL reconstruction
        om_files = []
        for path in sorted(run_dir.iterdir()):
            fm = _OM_PATTERN.match(path.name)
            if not fm:
                continue
            om_files.append((fm["param"], int(fm["step"]), MemberType(fm["mt"]), path))

        if not om_files:
            continue

        steps = sorted(set(step for _, step, _, _ in om_files))
        dedup_keys = _dedup_lookup(model, init_time, steps)

        # Group by (valid_time, member_type, dedup_key) for atomic registration
        from collections import defaultdict
        groups: dict[tuple[str, MemberType, str], list[tuple[str, Path]]] = defaultdict(list)
        for param, step, mt, path in om_files:
            valid_time = (init_time + timedelta(hours=step)).isoformat()
            dedup_key = ""
            for rel_path, k in dedup_keys.items():
                if f"_{step:03d}." in rel_path and rel_path.startswith(mt.value):
                    dedup_key = k
                    break
                if f"_{step:03d}." in rel_path and f"_{param}_" in rel_path:
                    dedup_key = k
                    break
            groups[(valid_time, mt, dedup_key)].append((param, path))

        for (valid_time, mt, url), param_files in groups.items():
            store.register_forecasts(run, valid_time, mt, url, param_files)

        run_count = len(om_files)
        log.info("[rebuild] %s %s: %d om files", model, run_dir.name, run_count)
        count += run_count

    log.info("[rebuild] Done: %d files registered", count)


# -- validate --

def validate(store: Store, fix: bool = False) -> list[str]:
    """Check OM files for shape consistency across steps.

    For each run, groups files by (param, member_type) and verifies
    all steps share the same array shape. If fix=True, deletes stale
    forecasts rows whose files are missing on disk.
    """
    errors = []
    stale_paths = []
    for run in store.list_runs():
        run_label = run.id

        # Collect shapes by (param, member_type)
        by_group: dict[tuple[str, str], dict[str, tuple]] = {}
        for param in ["2t", "2d", "10u", "10v", "tp", "tcc"]:
            for fc in store.get_forecasts(run, param):
                key = (fc.param, fc.member_type.value)
                if not fc.file_path.exists():
                    msg = f"{run_label} {fc.param} {fc.member_type.value} {fc.valid_time}: file missing"
                    log.warning("[validate] %s", msg)
                    errors.append(msg)
                    stale_paths.append(str(fc.file_path))
                    continue
                reader = OmFileReader(str(fc.file_path))
                by_group.setdefault(key, {})[fc.valid_time] = reader.shape
                reader.close()

        for (param, mt), time_shapes in by_group.items():
            shapes = set(time_shapes.values())
            if len(shapes) == 1:
                log.info("[validate] %s %s_%s: %d times OK (shape %s)",
                         run_label, param, mt, len(time_shapes), shapes.pop())
            else:
                for vt, shape in sorted(time_shapes.items()):
                    msg = f"{run_label} {param}_{mt} {vt}: shape {shape}"
                    log.warning("[validate] %s", msg)
                    errors.append(msg)

    if fix and stale_paths:
        for path in stale_paths:
            store._conn.execute("DELETE FROM forecasts WHERE file_path = ?", (path,))
        store._conn.commit()
        log.info("[validate] Deleted %d stale forecast rows", len(stale_paths))

    if not errors:
        log.info("[validate] All files valid")
    else:
        log.warning("[validate] %d issues found", len(errors))
    return errors
