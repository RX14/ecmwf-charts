"""Core data store — the single point of contact between ingester and renderer.

The store owns two things:
  1. A SQLite database that indexes what forecast data has been downloaded.
  2. A directory of OM data files on disk.

The ingester writes: it creates runs, converts GRIB→OM, and registers them.
The renderer reads: it queries what's available and opens OM files.
Neither side knows about the other — they only share this module.

Design notes
------------
- SQLite with WAL mode — safe for concurrent reads while the ingester writes.
- OM files are the source of truth; the DB is just an index.
  If the DB is lost, it can be rebuilt by scanning the data directory.
- Retention is handled by delete_runs_before, which removes both DB rows and files.
"""

import logging
import sqlite3
import enum
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class MemberType(enum.Enum):
    CF = "cf"
    PF = "pf"
    EF = "ef"
    FC = "fc"


@dataclass(frozen=True)
class Run:
    model: str
    init_time: datetime

    @property
    def _key(self):
        return (self.model, self.init_time.isoformat())


@dataclass
class ForecastFile:
    run: Run
    step: int
    member_type: MemberType
    param: str
    file_path: Path


class Store:
    def __init__(self, db_path: str | Path, grib_dir: str | Path):
        self.db_path = Path(db_path)
        self.grib_dir = Path(grib_dir)
        self.grib_dir.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        conn = self._conn
        conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _make_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    @property
    def _conn(self) -> sqlite3.Connection:
        """Per-thread connection. Each thread gets its own."""
        conn: Any = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._make_conn()
            self._local.conn = conn
        return conn

    def _create_tables(self):
        # Drop legacy tables from pre-OM schema
        for table in ("grib_messages", "grib_files"):
            self._conn.execute(f"DROP TABLE IF EXISTS {table}")

        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                model TEXT NOT NULL,
                init_time TEXT NOT NULL,
                PRIMARY KEY (model, init_time)
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS forecasts (
                model       TEXT NOT NULL,
                init_time   TEXT NOT NULL,
                step        INTEGER NOT NULL,
                member_type TEXT NOT NULL,
                param       TEXT NOT NULL,
                file_path   TEXT NOT NULL,
                source_url  TEXT NOT NULL,
                created_at  TEXT NOT NULL,
                PRIMARY KEY (model, init_time, step, member_type, param)
            )
        """)

        # Migrate old aifs-ens / aifs-single model names → unified "aifs"
        self._conn.execute(
            "UPDATE forecasts SET model = 'aifs' WHERE model IN ('aifs-ens', 'aifs-single')"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO runs (model, init_time) "
            "SELECT 'aifs', init_time FROM runs WHERE model IN ('aifs-ens', 'aifs-single')"
        )
        self._conn.execute(
            "DELETE FROM runs WHERE model IN ('aifs-ens', 'aifs-single')"
        )

        self._conn.commit()

    # -- Write side (ingester) --

    def create_run(self, run: Run):
        self._conn.execute(
            "INSERT OR IGNORE INTO runs (model, init_time) VALUES (?, ?)",
            run._key,
        )
        self._conn.commit()

    def register_forecasts(
        self,
        run: Run,
        step: int,
        member_type: MemberType,
        source_url: str,
        param_files: list[tuple[str, Path]],
    ):
        """Register OM files from a single download. Atomic — all or nothing."""
        now = datetime.now(tz=timezone.utc).isoformat()
        key = (*run._key, step, member_type.value)
        self._conn.executemany(
            """INSERT OR REPLACE INTO forecasts
               (model, init_time, step, member_type, param, file_path, source_url, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [(*key, param, str(path), source_url, now) for param, path in param_files],
        )
        self._conn.commit()

    def delete_runs_before(self, cutoff: datetime):
        rows = self._conn.execute(
            "SELECT model, init_time FROM runs WHERE init_time < ?",
            (cutoff.isoformat(),),
        ).fetchall()
        for row in rows:
            key = (row["model"], row["init_time"])
            init_time = datetime.fromisoformat(row["init_time"])
            files = self._conn.execute(
                "SELECT DISTINCT file_path FROM forecasts WHERE model = ? AND init_time = ?",
                key,
            ).fetchall()
            run_dirs: set[Path] = set()
            for f in files:
                p = Path(f["file_path"])
                if p.exists():
                    run_dirs.add(p.parent)
                    p.unlink()
            self._conn.execute(
                "DELETE FROM forecasts WHERE model = ? AND init_time = ?", key,
            )
            self._conn.execute(
                "DELETE FROM runs WHERE model = ? AND init_time = ?", key,
            )
            # Clean up empty run directories
            for run_dir in run_dirs:
                if run_dir.is_dir() and not any(run_dir.iterdir()):
                    run_dir.rmdir()
            log.info("[retention] Deleted %s %s (%d files)",
                     row["model"], row["init_time"], len(files))
        self._conn.commit()

    # -- Read side (renderer) --

    def list_runs(self, model: str | None = None, has_data: bool = False) -> list[Run]:
        sql = "SELECT * FROM runs r"
        params: list[str] = []
        clauses: list[str] = []
        if has_data:
            clauses.append(
                "EXISTS (SELECT 1 FROM forecasts f"
                " WHERE f.model = r.model AND f.init_time = r.init_time)"
            )
        if model:
            clauses.append("r.model = ?")
            params.append(model)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY r.init_time DESC"
        rows = self._conn.execute(sql, params).fetchall()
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

    def get_available_steps(self, run: Run) -> list[int]:
        rows = self._conn.execute(
            "SELECT DISTINCT step FROM forecasts WHERE model = ? AND init_time = ? ORDER BY step",
            run._key,
        ).fetchall()
        return [r["step"] for r in rows]

    def get_forecasts(self, run: Run, param: str) -> list[ForecastFile]:
        """Get all OM forecast files for a run+param, ordered by step."""
        rows = self._conn.execute(
            """SELECT step, member_type, param, file_path FROM forecasts
               WHERE model = ? AND init_time = ? AND param = ?
               ORDER BY step, member_type""",
            (*run._key, param),
        ).fetchall()
        return [
            ForecastFile(
                run=run,
                step=r["step"],
                member_type=MemberType(r["member_type"]),
                param=r["param"],
                file_path=Path(r["file_path"]),
            )
            for r in rows
        ]

    def is_source_registered(self, source_url: str) -> bool:
        """Return True if a forecast was already registered from this URL."""
        row = self._conn.execute(
            "SELECT 1 FROM forecasts WHERE source_url = ? LIMIT 1",
            (source_url,),
        ).fetchone()
        return row is not None

    def close(self):
        conn: Any = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None
