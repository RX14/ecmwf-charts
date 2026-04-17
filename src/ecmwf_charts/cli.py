"""Operational commands — rebuild, validate, and migrate the forecast store."""

import logging
import re
from datetime import datetime
from pathlib import Path

from omfiles import OmFileReader

from ecmwf_charts.ingester import _convert_to_om
from ecmwf_charts.scheduler import ALL_CONFIGS
from ecmwf_charts.store import MemberType, Run, Store

log = logging.getLogger(__name__)


# -- Shared helpers --

_DATE_PATTERN = re.compile(
    r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})-(?P<h>\d{2})z$"
)
_OM_PATTERN = re.compile(
    r"^(?P<param>[\w]+)_(?P<step>\d{3})_(?P<mt>cf|pf|ef|fc)\.om$"
)


def _source_for_model(model: str):
    """Look up the Source for a model from ALL_CONFIGS."""
    for config in ALL_CONFIGS:
        if config.model == model:
            return config
    return None


def _scan_runs(grib_dir: Path) -> list[tuple[str, Path, datetime]]:
    """Discover (model, run_dir, init_time) tuples, newest first."""
    runs = []
    for model_dir in sorted(grib_dir.iterdir()):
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


def _url_lookup(model: str, init_time: datetime, steps: list[int]) -> dict[str, str]:
    """Build relative_path → URL mapping from the Source's files_for_run."""
    config = _source_for_model(model)
    if config is None:
        return {}
    files = config.source.files_for_run(init_time, steps)
    return {f.relative_path: f.url for f in files}


# -- rebuild --

def rebuild(store: Store):
    """Rebuild the DB index by scanning .om files on disk.

    Path convention:
        {grib_dir}/{model}/{yyyy-mm-dd-hhz}/{param}_{step:03d}_{mt}.om
    """
    count = 0
    for model, run_dir, init_time in _scan_runs(store.grib_dir):
        run = Run(model=model, init_time=init_time)
        store.create_run(run)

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
        urls = _url_lookup(model, init_time, steps)

        # Group by (step, member_type, source_url) for atomic registration
        from collections import defaultdict
        groups: dict[tuple[int, MemberType, str], list[tuple[str, Path]]] = defaultdict(list)
        for param, step, mt, path in om_files:
            # Find the URL that matches this (step, mt) — the relative_path
            # from the Source encodes these, so scan for a match.
            url = ""
            for rel_path, u in urls.items():
                if f"_{step:03d}." in rel_path and rel_path.startswith(mt.value):
                    url = u
                    break
                if f"_{step:03d}." in rel_path and f"_{param}_" in rel_path:
                    url = u
                    break
            groups[(step, mt, url)].append((param, path))

        for (step, mt, url), param_files in groups.items():
            store.register_forecasts(run, step, mt, url, param_files)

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
        run_label = f"{run.model} {run.init_time:%Y-%m-%d %Hz}"

        # Collect shapes by (param, member_type)
        by_group: dict[tuple[str, str], dict[int, tuple]] = {}
        for param in ["2t", "2d", "10u", "10v", "tp", "tcc"]:
            for fc in store.get_forecasts(run, param):
                key = (fc.param, fc.member_type.value)
                if not fc.file_path.exists():
                    msg = f"{run_label} {fc.param} {fc.member_type.value} step {fc.step}: file missing"
                    log.warning("[validate] %s", msg)
                    errors.append(msg)
                    stale_paths.append(str(fc.file_path))
                    continue
                reader = OmFileReader(str(fc.file_path))
                by_group.setdefault(key, {})[fc.step] = reader.shape
                reader.close()

        for (param, mt), step_shapes in by_group.items():
            shapes = set(step_shapes.values())
            if len(shapes) == 1:
                log.info("[validate] %s %s_%s: %d steps OK (shape %s)",
                         run_label, param, mt, len(step_shapes), shapes.pop())
            else:
                for step, shape in sorted(step_shapes.items()):
                    msg = f"{run_label} {param}_{mt} step {step}: shape {shape}"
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


# -- migrate --

def migrate(store: Store):
    """Convert existing GRIB data to OM format.

    Reads grib_messages, converts each GRIB file to OM via _convert_to_om,
    registers in forecasts with reconstructed source URLs, deletes the
    GRIBs, and drops grib_messages when done.
    """
    rows = store._conn.execute(
        """SELECT DISTINCT model, init_time, step, member_type, file_path
           FROM grib_messages ORDER BY init_time DESC, step""",
    ).fetchall()

    if not rows:
        log.info("[migrate] No GRIB data to migrate")
        return

    log.info("[migrate] Found %d GRIB file groups to convert", len(rows))

    # Build URL lookups per (model, init_time)
    url_caches: dict[tuple[str, str], dict[str, str]] = {}

    converted = 0
    for row in rows:
        model = row["model"]
        init_time = datetime.fromisoformat(row["init_time"])
        step = row["step"]
        mt = row["member_type"]
        grib_path = Path(row["file_path"])

        if not grib_path.exists():
            log.warning("[migrate] GRIB missing, cleaning up: %s", grib_path)
            store._conn.execute(
                "DELETE FROM grib_messages WHERE file_path = ?", (str(grib_path),),
            )
            store._conn.commit()
            continue

        run = Run(model=model, init_time=init_time)
        store.create_run(run)

        # Convert GRIB → OM
        param_files = _convert_to_om(grib_path, grib_path.parent, mt, step)
        if not param_files:
            log.warning("[migrate] No params extracted from %s", grib_path)
            continue

        # Reconstruct source URL
        cache_key = (model, row["init_time"])
        if cache_key not in url_caches:
            config = _source_for_model(model)
            if config:
                all_steps = [r["step"] for r in rows
                             if r["model"] == model and r["init_time"] == row["init_time"]]
                files = config.source.files_for_run(init_time, sorted(set(all_steps)))
                url_caches[cache_key] = {f.relative_path: f.url for f in files}
            else:
                url_caches[cache_key] = {}

        # Match by relative_path (filename portion of grib_path)
        source_url = url_caches[cache_key].get(grib_path.name, str(grib_path))

        store.register_forecasts(run, step, MemberType(mt), source_url, param_files)
        store._conn.execute(
            "DELETE FROM grib_messages WHERE file_path = ?", (str(grib_path),),
        )
        store._conn.commit()
        grib_path.unlink()
        converted += 1
        log.info("[migrate] Converted %s (%d params)", grib_path.name, len(param_files))

    log.info("[migrate] Done: %d files converted", converted)
