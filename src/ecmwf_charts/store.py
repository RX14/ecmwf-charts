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
    AN = "an"


@dataclass(frozen=True)
class Run:
    model: str
    init_time: datetime | None  # None = analysis

    @property
    def id(self) -> str:
        if self.init_time is None:
            return f"{self.model}_analysis"
        return f"{self.model}_{self.init_time:%Y-%m-%d-%Hz}"

    @property
    def _key(self):
        if self.init_time is None:
            return (self.model, "analysis")
        return (self.model, self.init_time.isoformat())


@dataclass
class ForecastFile:
    run: Run
    valid_time: str
    member_type: MemberType
    param: str
    file_path: Path


class Store:
    def __init__(self, db_path: str | Path, data_dir: str | Path):
        self.db_path = Path(db_path)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        conn = self._conn
        conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _make_conn(self) -> sqlite3.Connection:
        # 600s busy-timeout: wait through pathologically-long iowait or
        # cross-process lock contention before raising. Worth it because
        # the writers are all our own threads — there's no third-party
        # holding the lock indefinitely, just transient backpressure
        # during heavy ingest bursts.
        conn = sqlite3.connect(self.db_path, timeout=600)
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
                valid_time  TEXT NOT NULL,
                member_type TEXT NOT NULL,
                param       TEXT NOT NULL,
                file_path   TEXT NOT NULL,
                source_url  TEXT NOT NULL,
                created_at  TEXT NOT NULL,
                PRIMARY KEY (model, init_time, valid_time, member_type, param)
            )
        """)

        # Migrate step → valid_time (can't ALTER a PK column, rebuild the table)
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(forecasts)").fetchall()}
        if "step" in cols:
            self._conn.execute("""
                CREATE TABLE forecasts_new (
                    model       TEXT NOT NULL,
                    init_time   TEXT NOT NULL,
                    valid_time  TEXT NOT NULL,
                    member_type TEXT NOT NULL,
                    param       TEXT NOT NULL,
                    file_path   TEXT NOT NULL,
                    source_url  TEXT NOT NULL,
                    created_at  TEXT NOT NULL,
                    PRIMARY KEY (model, init_time, valid_time, member_type, param)
                )
            """)
            self._conn.execute("""
                INSERT INTO forecasts_new
                SELECT model, init_time,
                       replace(datetime(init_time, '+' || (step * 3600) || ' seconds'), ' ', 'T'),
                       member_type, param, file_path, source_url, created_at
                FROM forecasts
            """)
            self._conn.execute("DROP TABLE forecasts")
            self._conn.execute("ALTER TABLE forecasts_new RENAME TO forecasts")
            log.info("[migration] Migrated forecasts step → valid_time")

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

        # Migrate analysis rows from fc → an member_type
        self._conn.execute(
            "UPDATE forecasts SET member_type = 'an' WHERE init_time = 'analysis'"
        )

        # Normalize ef → pf (IFS ensemble control already excluded at ingest)
        self._conn.execute(
            "UPDATE forecasts SET member_type = 'pf' WHERE member_type = 'ef'"
        )

        # Dedup hot path is ``is_source_registered(url)``, called per
        # event during the DWD alda.log reactive runtime's cold-start
        # backfill. Without this index it does a full-table scan per
        # call; on a populated forecasts table that turns ~25k cold-start
        # dedup checks into ~15 minutes of SQLite I/O. Indexed lookup
        # drops it to sub-millisecond.
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS forecasts_source_url_idx "
            "ON forecasts(source_url)"
        )

        # Reader hot path is ``get_forecasts(run, param)``, which filters
        # by (model, init_time, param) and orders by (valid_time,
        # member_type). The PK has param as its 5th column so the
        # autoindex only seeks (model, init_time); the param filter
        # falls back to a per-row scan, which on a populated gem run
        # turns each call into hundreds of milliseconds. Indexing the
        # exact filter+sort tuple drops it to a single seek + linear
        # walk in index order.
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS forecasts_get_idx "
            "ON forecasts(model, init_time, param, valid_time, member_type)"
        )

        self._conn.commit()

    # -- Write side (ingester) --

    def create_run(self, model: str, init_time: datetime) -> Run:
        run = Run(model=model, init_time=init_time)
        self._conn.execute(
            "INSERT OR IGNORE INTO runs (model, init_time) VALUES (?, ?)",
            run._key,
        )
        self._conn.commit()
        return run

    def analysis_run(self, model: str) -> Run:
        """Get or create the analysis run for a model."""
        run = Run(model=model, init_time=None)
        self._conn.execute(
            "INSERT OR IGNORE INTO runs (model, init_time) VALUES (?, ?)",
            run._key,
        )
        self._conn.commit()
        return run

    def register_forecasts(
        self,
        run: Run,
        valid_time: str,
        member_type: MemberType,
        source_url: str,
        param_files: list[tuple[str, Path]],
    ):
        """Register OM files from a single download. Atomic — all or nothing."""
        now = datetime.now(tz=timezone.utc).isoformat()
        key = (*run._key, valid_time, member_type.value)
        self._conn.executemany(
            """INSERT OR REPLACE INTO forecasts
               (model, init_time, valid_time, member_type, param, file_path, source_url, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [(*key, param, str(path), source_url, now) for param, path in param_files],
        )
        self._conn.commit()

    def delete_runs_before(self, cutoff: datetime):
        rows = self._conn.execute(
            "SELECT model, init_time FROM runs WHERE init_time != 'analysis' AND init_time < ?",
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

    def list_runs(
        self, model: str | None = None, init_time: datetime | None = None, has_data: bool = False,
    ) -> list[Run]:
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
        if init_time is not None:
            clauses.append("r.init_time = ?")
            params.append(init_time.isoformat())
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY r.init_time DESC"
        rows = self._conn.execute(sql, params).fetchall()
        return [
            Run(
                model=r["model"],
                init_time=None if r["init_time"] == "analysis" else datetime.fromisoformat(r["init_time"]),
            )
            for r in rows
        ]

    def get_runs_by_id(self, run_ids: list[str]) -> list[Run]:
        """Look up runs by their run_id. Unknown ids are silently skipped."""
        all_runs = {r.id: r for r in self.list_runs()}
        return [all_runs[rid] for rid in run_ids if rid in all_runs]

    def get_latest_run(self, model: str) -> Run | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE model = ? AND init_time != 'analysis' ORDER BY init_time DESC LIMIT 1",
            (model,),
        ).fetchone()
        if not row:
            return None
        return Run(
            model=row["model"],
            init_time=None if row["init_time"] == "analysis" else datetime.fromisoformat(row["init_time"]),
        )

    def get_forecasts(
        self,
        runs: "Run | list[Run]",
        params: "str | list[str]",
    ) -> list[ForecastFile]:
        """Get all OM forecast files across one-or-more runs filtered to
        one-or-more params. Returns rows ordered by run key, then
        valid_time, member_type, param.

        Single-run / single-param callers stay unchanged: pass a Run
        and a string. The reader's hot path passes the full lists so
        the whole stream's SQL collapses to a single query."""
        runs_list = [runs] if isinstance(runs, Run) else list(runs)
        params_list = [params] if isinstance(params, str) else list(params)
        if not runs_list or not params_list:
            return []
        run_by_key = {run._key: run for run in runs_list}
        run_keys = list(run_by_key)
        run_ph = ",".join("(?,?)" for _ in run_keys)
        param_ph = ",".join("?" * len(params_list))
        rows = self._conn.execute(
            f"""SELECT model, init_time, valid_time, member_type, param, file_path
                FROM forecasts
                WHERE (model, init_time) IN ({run_ph})
                  AND param IN ({param_ph})
                ORDER BY model, init_time, valid_time, member_type, param""",
            (*[v for k in run_keys for v in k], *params_list),
        ).fetchall()
        return [
            ForecastFile(
                run=run_by_key[(r["model"], r["init_time"])],
                valid_time=r["valid_time"],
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
