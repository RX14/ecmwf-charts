"""Main application entrypoint.

Starts the HTTP API, one scheduler per model, and a shared ingester.
The store is the shared state between them.
"""

import asyncio
import logging
import os
from pathlib import Path

import httpx
import uvicorn

from ecmwf_charts.api import make_app
from ecmwf_charts.ingester import Ingester
from ecmwf_charts.scheduler import AIFS_ENS, AIFS_SINGLE, IFS_ENS, IFS_SINGLE, Scheduler
from ecmwf_charts.store import Store

log = logging.getLogger(__name__)

CONFIGS = [AIFS_ENS, AIFS_SINGLE, IFS_ENS, IFS_SINGLE]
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
    ingester = Ingester(store)
    ingester.start()

    app = make_app(store)
    server = uvicorn.Server(uvicorn.Config(
        app, host="0.0.0.0", port=API_PORT, log_level="info",
    ))

    log.info("Starting ecmwf-charts (API on :%d)", API_PORT)

    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(server.serve())
            for config in CONFIGS:
                scheduler = Scheduler(store, ingester, config, http=scheduler_http)
                tg.create_task(scheduler.run())
    finally:
        log.info("Shutting down...")
        ingester.stop()
        await scheduler_http.aclose()
        store.close()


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
