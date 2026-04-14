"""Main application entrypoint.

Starts the HTTP API, one scheduler per model, and a shared ingester.
The store is the shared state between them.
"""

import asyncio
import logging
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import uvicorn

from ecmwf_charts.api import make_app
from ecmwf_charts.ingester import Ingester
from ecmwf_charts.scheduler import (
    AIFS_ENS,
    AIFS_SINGLE,
    ICON_D2_ENS,
    ICON_D2_SINGLE,
    IFS_ENS,
    IFS_SINGLE,
    Scheduler,
)
from ecmwf_charts.store import Store

log = logging.getLogger(__name__)

CONFIGS = [AIFS_ENS, AIFS_SINGLE, IFS_ENS, IFS_SINGLE, ICON_D2_SINGLE, ICON_D2_ENS]
API_PORT = 8000


async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    data_dir = _data_dir()
    store = Store(data_dir / "index.db", data_dir / "grib")
    scheduler_http = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=1),
        timeout=10,
    )
    ingester = Ingester(
        store,
        max_workers=int(os.environ.get("ECMWF_WORKERS", "4")),
        max_connections=int(os.environ.get("ECMWF_CONNECTIONS", "2")),
    )
    ingester.start()

    _build_frontend()
    app = make_app(store)
    server = uvicorn.Server(uvicorn.Config(
        app, host="0.0.0.0", port=API_PORT, log_level="info",
    ))

    log.info("Starting ecmwf-charts (API on :%d)", API_PORT)

    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(server.serve())
            tg.create_task(_retention_loop(store))
            for config in CONFIGS:
                scheduler = Scheduler(store, ingester, config, http=scheduler_http)
                tg.create_task(scheduler.run())
    finally:
        log.info("Shutting down...")
        ingester.stop()
        await scheduler_http.aclose()
        store.close()


RETENTION_HOURS = 48
RETENTION_CHECK_SECONDS = 1800  # 30 min


async def _retention_loop(store: Store):
    """Periodically delete forecast runs older than RETENTION_HOURS.

    Runs alongside the schedulers. Deletes both DB rows and GRIB files
    on disk via Store.delete_runs_before.
    """
    while True:
        await asyncio.sleep(RETENTION_CHECK_SECONDS)
        cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=RETENTION_HOURS)
        try:
            store.delete_runs_before(cutoff)
        except Exception:
            log.exception("Retention cleanup failed")


def _build_frontend():
    web_dir = Path(__file__).resolve().parent.parent.parent / "web"
    if not (web_dir / "package.json").exists():
        return
    log.info("Building frontend...")
    subprocess.run(["npm", "install"], cwd=web_dir, check=True)
    subprocess.run(["npx", "tsc"], cwd=web_dir, check=True)
    log.info("Frontend built")


def _data_dir() -> Path:
    return Path(os.environ.get("ECMWF_DATA_DIR", "data"))


def _run_cli(fn):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    data_dir = _data_dir()
    store = Store(data_dir / "index.db", data_dir / "grib")
    try:
        fn(store)
    finally:
        store.close()


if __name__ == "__main__":
    asyncio.run(main())
