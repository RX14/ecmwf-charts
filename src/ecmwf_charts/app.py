"""Main application entrypoint.

Starts one scheduler per model and a shared ingester.
The store is the shared state between them.
"""

import asyncio
import logging
import signal
from pathlib import Path

from ecmwf_charts.ingester import Ingester
from ecmwf_charts.scheduler import AIFS_ENS, Scheduler
from ecmwf_charts.store import Store

log = logging.getLogger(__name__)

DATA_DIR = Path("data")
CONFIGS = [AIFS_ENS]


async def main():
    import tqdm
    from multiurl.base import NoBar
    tqdm.tqdm = NoBar
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    store = Store(DATA_DIR / "index.db", DATA_DIR / "grib")
    ingester = Ingester(store)
    await ingester.start()

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    log.info("Starting ecmwf-charts")

    tasks = []
    for config in CONFIGS:
        scheduler = Scheduler(store, ingester, config)
        tasks.append(asyncio.create_task(scheduler.run(stop)))

    await stop.wait()
    log.info("Shutting down...")

    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await ingester.stop()
    store.close()


if __name__ == "__main__":
    asyncio.run(main())
