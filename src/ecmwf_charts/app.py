"""Main application entrypoint.

Starts the HTTP API, the per-office download stacks (one sync HTTP client
+ Ingester for downloads, one async HTTP client for HEAD polling), and
one Scheduler per ProductConfig wired to its office's clients. The store
is the shared state across all offices.
"""

import asyncio
import logging
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from httpx_retries import RetryTransport
import uvicorn

from ecmwf_charts.api import make_app
from ecmwf_charts.ingester import Ingester
from ecmwf_charts.offices import OFFICES
from ecmwf_charts.products import Office
from ecmwf_charts.scheduler import Scheduler
from ecmwf_charts.store import Store

log = logging.getLogger(__name__)
API_PORT = 8000


def _build_sync_http(office: Office) -> httpx.Client:
    """Sync client used by the office's Ingester for downloads."""
    return httpx.Client(
        transport=RetryTransport(
            transport=httpx.HTTPTransport(limits=office.downloader_limits),
            retry=office.downloader_retry,
        ),
        timeout=office.downloader_timeout,
    )


def _build_async_http(office: Office) -> httpx.AsyncClient:
    """Async client used by the office's schedulers for HEAD polling."""
    return httpx.AsyncClient(
        limits=office.scheduler_limits,
        timeout=office.scheduler_timeout,
    )


async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(name)s %(levelname)s %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    data_dir = _data_dir()
    store = Store(data_dir / "index.db", data_dir)

    # Per-office runtime: each office gets its own sync HTTP pool for downloads,
    # async HTTP pool for HEAD polling, and Ingester worker queue. Isolation
    # means a slow host (e.g. ECMWF) can't starve another office's traffic.
    office_runtimes: list[tuple[httpx.Client, httpx.AsyncClient, Ingester]] = []
    for office in OFFICES:
        sync_http = _build_sync_http(office)
        async_http = _build_async_http(office)
        ingester = Ingester(
            store,
            http=sync_http,
            max_workers=int(os.environ.get("ECMWF_WORKERS", "4")),
        )
        ingester.start()
        office_runtimes.append((sync_http, async_http, ingester))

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
            for office, (_, async_http, ingester) in zip(OFFICES, office_runtimes):
                for product in office.products:
                    scheduler = Scheduler(store, ingester, product, http=async_http)
                    tg.create_task(scheduler.run())
    finally:
        log.info("Shutting down...")
        for sync_http, async_http, ingester in office_runtimes:
            ingester.stop()
            sync_http.close()
            await async_http.aclose()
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
