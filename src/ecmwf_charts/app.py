"""Main application entrypoint.

Starts the HTTP API, the retention loop, and each office's runtime via
``Office.run(store)``. Each office owns its own HTTP pools, ingester,
and scheduler topology — app.py just hands them the store and lets
them orchestrate.
"""

import asyncio
import logging
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import uvicorn

from ecmwf_charts.api import make_app
from ecmwf_charts.offices import OFFICES
from ecmwf_charts.store import Store

log = logging.getLogger(__name__)
API_PORT = 8000


async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(name)s %(levelname)s %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    data_dir = _data_dir()
    store = Store(data_dir / "index.db", data_dir)

    _build_frontend()
    app = make_app(store)
    server = uvicorn.Server(uvicorn.Config(
        app, host="0.0.0.0", port=API_PORT, log_level="info", access_log=False,
    ))

    log.info("Starting ecmwf-charts (API on :%d)", API_PORT)

    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(server.serve())
            tg.create_task(_retention_loop(store))
            tg.create_task(_eclipse_loop(store, data_dir))
            for office in OFFICES:
                tg.create_task(office.run(store))
    finally:
        log.info("Shutting down...")
        store.close()


async def _eclipse_loop(store, data_dir):
    from ecmwf_charts.eclipse_map import generate_eclipse_products

    while True:
        try:
            generated = await asyncio.to_thread(
                generate_eclipse_products, store, data_dir,
            )
            if generated:
                log.info("Generated eclipse products: %s", generated)
        except Exception:
            log.exception("Eclipse product generation failed")
        await asyncio.sleep(300)


RETENTION_HOURS = 24 * 4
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
    subprocess.run(["npm", "run", "build"], cwd=web_dir, check=True)
    log.info("Frontend built")


def _data_dir() -> Path:
    return Path(os.environ.get("ECMWF_DATA_DIR", "data"))


def _run_cli(fn):
    logging.basicConfig(
        level=logging.INFO,
        format="%(name)s %(levelname)s %(message)s",
    )
    data_dir = _data_dir()
    store = Store(data_dir / "index.db", data_dir)
    try:
        fn(store)
    finally:
        store.close()


if __name__ == "__main__":
    asyncio.run(main())
