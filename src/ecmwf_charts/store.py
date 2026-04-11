"""Core data store — the single point of contact between ingester and renderer.

The store owns two things:
  1. A SQLite database that indexes what GRIB data has been downloaded.
  2. A directory of GRIB files on disk.

The ingester writes: it creates runs, downloads GRIB files, and registers them.
The renderer reads: it queries what's available and opens GRIB files to extract data.
Neither side knows about the other — they only share this module.

Records
-------
Run: A single model forecast run (e.g. AIFS ENS 2026-04-10 12z).
     Identified by (model, init_time). Existence means the scheduler saw it.

GribFile: A single downloaded GRIB file within a run.
     Each file covers one forecast step and one member type (cf or pf),
     but may contain multiple parameters (batched for download efficiency).
     Existence means the file is downloaded, re-encoded, and ready to read.

Design notes
------------
- SQLite with WAL mode — safe for concurrent reads while the ingester writes.
- GRIB files are the source of truth for weather data; the DB is just an index.
  If the DB is lost, it can be rebuilt by scanning the GRIB directory.
- Params are stored as a JSON list. The param filter uses json_each for exact matching.
- Retention is handled by delete_runs_before, which removes both DB rows and files.
"""

import json
import logging
import re
import sqlite3
import enum
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import eccodes

log = logging.getLogger(__name__)


class MemberType(enum.Enum):
    CF = "cf"
    PF = "pf"


@dataclass(frozen=True)
class Run:
    model: str
    init_time: datetime

    @property
    def _key(self):
        return (self.model, self.init_time.isoformat())


@dataclass
class GribFile:
    run: Run
    step: int
    member_type: MemberType
    file_path: Path
    params: list[str]


class Store:
    def __init__(self, db_path: str | Path, grib_dir: str | Path):
        self.db_path = Path(db_path)
        self.grib_dir = Path(grib_dir)
        self.grib_dir.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                model TEXT NOT NULL,
                init_time TEXT NOT NULL,
                PRIMARY KEY (model, init_time)
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS grib_files (
                model TEXT NOT NULL,
                init_time TEXT NOT NULL,
                step INTEGER NOT NULL,
                member_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                params TEXT NOT NULL,
                PRIMARY KEY (model, init_time, step, member_type),
                FOREIGN KEY (model, init_time) REFERENCES runs(model, init_time)
            )
        """)
        self._conn.commit()

    # -- Write side (ingester) --

    def create_run(self, run: Run):
        self._conn.execute(
            "INSERT OR IGNORE INTO runs (model, init_time) VALUES (?, ?)",
            run._key,
        )
        self._conn.commit()

    def register_grib(
        self,
        run: Run,
        step: int,
        member_type: MemberType,
        file_path: Path,
        params: list[str],
    ):
        self._conn.execute(
            """INSERT OR REPLACE INTO grib_files
               (model, init_time, step, member_type, file_path, params)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (*run._key, step, member_type.value, str(file_path),
             json.dumps(params)),
        )
        self._conn.commit()

    def delete_runs_before(self, cutoff: datetime):
        rows = self._conn.execute(
            "SELECT model, init_time FROM runs WHERE init_time < ?",
            (cutoff.isoformat(),),
        ).fetchall()
        for row in rows:
            key = (row["model"], row["init_time"])
            files = self._conn.execute(
                "SELECT file_path FROM grib_files WHERE model = ? AND init_time = ?",
                key,
            ).fetchall()
            for f in files:
                p = Path(f["file_path"])
                if p.exists():
                    p.unlink()
            self._conn.execute(
                "DELETE FROM grib_files WHERE model = ? AND init_time = ?", key,
            )
            self._conn.execute(
                "DELETE FROM runs WHERE model = ? AND init_time = ?", key,
            )
        self._conn.commit()

    # -- Read side (renderer) --

    def list_runs(self, model: str | None = None) -> list[Run]:
        if model:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE model = ? ORDER BY init_time DESC", (model,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY init_time DESC"
            ).fetchall()
        return [
            Run(
                model=r["model"],
                init_time=datetime.fromisoformat(r["init_time"]),
            )
            for r in rows
        ]

    def get_latest_run(self, model: str) -> Run | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE model = ? ORDER BY init_time DESC LIMIT 1",
            (model,),
        ).fetchone()
        if not row:
            return None
        return Run(
            model=row["model"],
            init_time=datetime.fromisoformat(row["init_time"]),
        )

    def get_grib_files(
        self,
        run: Run,
        param: str | None = None,
        steps: list[int] | None = None,
        member_type: MemberType | None = None,
    ) -> list[GribFile]:
        query = "SELECT * FROM grib_files WHERE model = ? AND init_time = ?"
        args: list = [*run._key]

        if param:
            query += " AND EXISTS (SELECT 1 FROM json_each(params) WHERE value = ?)"
            args.append(param)

        if steps:
            placeholders = ",".join("?" * len(steps))
            query += f" AND step IN ({placeholders})"
            args.extend(steps)

        if member_type:
            query += " AND member_type = ?"
            args.append(member_type.value)

        query += " ORDER BY step"
        rows = self._conn.execute(query, args).fetchall()
        return [
            GribFile(
                run=run,
                step=r["step"],
                member_type=MemberType(r["member_type"]),
                file_path=Path(r["file_path"]),
                params=json.loads(r["params"]),
            )
            for r in rows
        ]

    def get_available_steps(self, run: Run) -> list[int]:
        rows = self._conn.execute(
            "SELECT DISTINCT step FROM grib_files WHERE model = ? AND init_time = ? ORDER BY step",
            run._key,
        ).fetchall()
        return [r["step"] for r in rows]

    def rebuild(self):
        """Rebuild the DB index by scanning the grib directory.

        Path convention: {grib_dir}/{model}/{yyyy-mm-dd-hhz}/{mt}_{step:03d}.grib2
        Params are read from the GRIB file via eccodes.
        """
        pattern = re.compile(
            r"^(?P<mt>cf|pf)_(?P<step>\d{3})\.grib2$"
        )
        date_pattern = re.compile(
            r"^(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})-(?P<h>\d{2})z$"
        )

        count = 0
        for model_dir in sorted(self.grib_dir.iterdir()):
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
                self.create_run(run)

                for grib_path in sorted(run_dir.iterdir()):
                    fm = pattern.match(grib_path.name)
                    if not fm:
                        continue

                    member_type = MemberType(fm["mt"])
                    step = int(fm["step"])
                    params = _read_params(grib_path)

                    self.register_grib(run, step, member_type, grib_path, params)
                    count += 1

        log.info("Rebuilt index: %d grib files registered", count)

    def close(self):
        self._conn.close()


def _read_params(grib_path: Path) -> list[str]:
    """Read unique shortName values from a GRIB file."""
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
