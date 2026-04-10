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
     Tracks model name, init time, and overall status.

GribFile: A single downloaded GRIB file within a run.
     Each file covers one forecast step and one member type (cf or pf),
     but may contain multiple parameters (batched for download efficiency).
     The renderer uses cfgrib to filter by param/member within the file.

Design notes
------------
- SQLite with WAL mode — safe for concurrent reads while the ingester writes.
- GRIB files are the source of truth for weather data; the DB is just an index.
  If the DB is lost, it can be rebuilt by scanning the GRIB directory.
- Params are stored as a JSON list. The param filter uses json_each for exact matching.
- Retention is handled by delete_runs_before, which removes both DB rows and files.
"""

import json
import sqlite3
import enum
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


class Status(enum.Enum):
    PENDING = "pending"
    DOWNLOADING = "downloading"
    READY = "ready"
    FAILED = "failed"


class MemberType(enum.Enum):
    CF = "cf"
    PF = "pf"


@dataclass(frozen=True)
class Run:
    model: str
    init_time: datetime
    status: Status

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
    status: Status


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
                status TEXT NOT NULL DEFAULT 'pending',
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
                status TEXT NOT NULL DEFAULT 'pending',
                PRIMARY KEY (model, init_time, step, member_type),
                FOREIGN KEY (model, init_time) REFERENCES runs(model, init_time)
            )
        """)
        self._conn.commit()

    # -- Write side (ingester) --

    def create_run(self, run: Run):
        self._conn.execute(
            "INSERT OR IGNORE INTO runs (model, init_time, status) VALUES (?, ?, ?)",
            (*run._key, run.status.value),
        )
        self._conn.commit()

    def register_grib(
        self,
        run: Run,
        step: int,
        member_type: MemberType,
        file_path: Path,
        params: list[str],
        status: Status = Status.READY,
    ):
        self._conn.execute(
            """INSERT OR REPLACE INTO grib_files
               (model, init_time, step, member_type, file_path, params, status)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (*run._key, step, member_type.value, str(file_path),
             json.dumps(params), status.value),
        )
        self._conn.commit()

    def update_run_status(self, run: Run, status: Status):
        self._conn.execute(
            "UPDATE runs SET status = ? WHERE model = ? AND init_time = ?",
            (status.value, *run._key),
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
                status=Status(r["status"]),
            )
            for r in rows
        ]

    def get_latest_run(self, model: str) -> Run | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE model = ? AND status = ? ORDER BY init_time DESC LIMIT 1",
            (model, Status.READY.value),
        ).fetchone()
        if not row:
            return None
        return Run(
            model=row["model"],
            init_time=datetime.fromisoformat(row["init_time"]),
            status=Status(row["status"]),
        )

    def get_grib_files(
        self,
        run: Run,
        param: str | None = None,
        steps: list[int] | None = None,
        member_type: MemberType | None = None,
    ) -> list[GribFile]:
        query = "SELECT * FROM grib_files WHERE model = ? AND init_time = ? AND status = ?"
        args: list = [*run._key, Status.READY.value]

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
                status=Status(r["status"]),
            )
            for r in rows
        ]

    def get_available_steps(self, run: Run) -> list[int]:
        rows = self._conn.execute(
            "SELECT DISTINCT step FROM grib_files WHERE model = ? AND init_time = ? AND status = ? ORDER BY step",
            (*run._key, Status.READY.value),
        ).fetchall()
        return [r["step"] for r in rows]

    def close(self):
        self._conn.close()
