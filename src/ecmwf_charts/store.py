"""Core data store — the single point of contact between ingester and renderer.

The store owns two things:
  1. A SQLite database that indexes what forecast data has been downloaded.
  2. A directory of data files on disk (GRIB and/or OM format).

The ingester writes: it creates runs, downloads files, and registers them.
The renderer reads: it queries what's available and opens files to extract data.
Neither side knows about the other — they only share this module.

Two parallel table/dataclass families coexist during the GRIB→OM migration:

  grib_messages / GribFile / FileMessages — legacy GRIB path
  forecasts / ForecastFile               — OM path (one row per file)

Shared methods (list_runs, get_available_steps, delete_runs_before) query
both tables. Once migration is complete the GRIB family can be removed.

Design notes
------------
- SQLite with WAL mode — safe for concurrent reads while the ingester writes.
- Data files are the source of truth; the DB is just an index.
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
class GribFile:
    run: Run
    step: int
    member_type: MemberType
    file_path: Path


@dataclass
class GribMessage:
    param: str
    member: int
    offset: int


@dataclass
class FileMessages:
    file_path: Path
    step: int
    member_type: MemberType
    messages: list[GribMessage]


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
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                model TEXT NOT NULL,
                init_time TEXT NOT NULL,
                PRIMARY KEY (model, init_time)
            )
        """)

        if self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='grib_files'"
        ).fetchone():
            self._migrate_drop_grib_files()

        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS grib_messages (
                model TEXT NOT NULL,
                init_time TEXT NOT NULL,
                step INTEGER NOT NULL,
                member_type TEXT NOT NULL,
                param TEXT NOT NULL,
                member INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                offset INTEGER NOT NULL,
                PRIMARY KEY (model, init_time, step, member_type, param, member)
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_grib_messages_lookup
            ON grib_messages (model, init_time, step, member_type, param)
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
        self._conn.commit()

    def _migrate_drop_grib_files(self):
        """Migrate from two-table schema (grib_files + grib_messages) to single table."""
        log.info("Migrating schema: merging grib_files into grib_messages")
        self._conn.execute("""
            CREATE TABLE grib_messages_new (
                model TEXT NOT NULL,
                init_time TEXT NOT NULL,
                step INTEGER NOT NULL,
                member_type TEXT NOT NULL,
                param TEXT NOT NULL,
                member INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                offset INTEGER NOT NULL,
                PRIMARY KEY (model, init_time, step, member_type, param, member)
            )
        """)
        self._conn.execute("""
            INSERT INTO grib_messages_new
                (model, init_time, step, member_type, param, member, file_path, offset)
            SELECT m.model, m.init_time, m.step, m.member_type,
                   m.param, m.member, f.file_path, m.offset
            FROM grib_messages m
            JOIN grib_files f ON f.model = m.model AND f.init_time = m.init_time
                AND f.step = m.step AND f.member_type = m.member_type
        """)
        self._conn.execute("DROP TABLE grib_messages")
        self._conn.execute("DROP TABLE grib_files")
        self._conn.execute("ALTER TABLE grib_messages_new RENAME TO grib_messages")
        self._conn.commit()
        log.info("Migration complete")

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
        messages: list[GribMessage],
    ):
        key = (*run._key, step, member_type.value)
        self._conn.executemany(
            """INSERT OR REPLACE INTO grib_messages
               (model, init_time, step, member_type, param, member, file_path, offset)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [(*key, m.param, m.member, str(file_path), m.offset) for m in messages],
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
            # Collect file paths from both tables
            for table in ("grib_messages", "forecasts"):
                files = self._conn.execute(
                    f"SELECT DISTINCT file_path FROM {table} WHERE model = ? AND init_time = ?",
                    key,
                ).fetchall()
                for f in files:
                    p = Path(f["file_path"])
                    if p.exists():
                        p.unlink()
                self._conn.execute(
                    f"DELETE FROM {table} WHERE model = ? AND init_time = ?", key,
                )
            self._conn.execute(
                "DELETE FROM runs WHERE model = ? AND init_time = ?", key,
            )
        self._conn.commit()

    # -- Read side (renderer) --

    def list_runs(self, model: str | None = None, has_data: bool = False) -> list[Run]:
        sql = "SELECT * FROM runs r"
        params: list[str] = []
        clauses: list[str] = []
        if has_data:
            clauses.append(
                "(EXISTS (SELECT 1 FROM grib_messages g"
                " WHERE g.model = r.model AND g.init_time = r.init_time)"
                " OR EXISTS (SELECT 1 FROM forecasts f"
                " WHERE f.model = r.model AND f.init_time = r.init_time))"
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

    def get_grib_files(
        self,
        run: Run,
        param: str | None = None,
        steps: list[int] | None = None,
        member_type: MemberType | None = None,
    ) -> list[GribFile]:
        query = """SELECT DISTINCT step, member_type, file_path
                   FROM grib_messages WHERE model = ? AND init_time = ?"""
        args: list = [*run._key]

        if param:
            query += " AND param = ?"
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
            )
            for r in rows
        ]

    def get_message_offsets(
        self,
        run: Run,
        step: int,
        member_type: MemberType,
        param: str,
    ) -> list[GribMessage]:
        rows = self._conn.execute(
            """SELECT param, member, offset FROM grib_messages
               WHERE model = ? AND init_time = ? AND step = ? AND member_type = ? AND param = ?""",
            (*run._key, step, member_type.value, param),
        ).fetchall()
        return [GribMessage(param=r["param"], member=r["member"], offset=r["offset"]) for r in rows]

    def get_files_with_messages(self, run: Run, param: str) -> list[FileMessages]:
        """Get all GRIB files for a run+param with their message offsets.

        Returns one FileMessages per file, ordered by step then member_type.
        """
        rows = self._conn.execute(
            """SELECT file_path, step, member_type, member, offset
               FROM grib_messages
               WHERE model = ? AND init_time = ? AND param = ?
               ORDER BY step, member_type, member""",
            (*run._key, param),
        ).fetchall()

        result: list[FileMessages] = []
        current_key = None
        for r in rows:
            key = (r["file_path"], r["step"], r["member_type"])
            if key != current_key:
                result.append(FileMessages(
                    file_path=Path(r["file_path"]),
                    step=r["step"],
                    member_type=MemberType(r["member_type"]),
                    messages=[],
                ))
                current_key = key
            result[-1].messages.append(GribMessage(
                param=param, member=r["member"], offset=r["offset"],
            ))
        return result

    def get_available_steps(self, run: Run) -> list[int]:
        rows = self._conn.execute(
            """SELECT DISTINCT step FROM (
                SELECT step FROM grib_messages WHERE model = ? AND init_time = ?
                UNION
                SELECT step FROM forecasts WHERE model = ? AND init_time = ?
            ) ORDER BY step""",
            (*run._key, *run._key),
        ).fetchall()
        return [r["step"] for r in rows]

    def is_registered(self, file_path: str | Path) -> bool:
        """Return True if at least one message references this file_path."""
        row = self._conn.execute(
            "SELECT 1 FROM grib_messages WHERE file_path = ? LIMIT 1",
            (str(file_path),),
        ).fetchone()
        return row is not None

    # -- OM read side --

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
