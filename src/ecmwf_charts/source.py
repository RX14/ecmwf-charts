"""Source protocol — RemoteFile dataclass + shared streaming-GET helper.

A Source knows how to generate a list of remote files for a forecast run
and how to download each file. The scheduler and ingester are
source-agnostic: they iterate files without knowing the data provider's
URL scheme or download mechanics.

Source protocol (duck-typed):
    files_for_run(init_time, steps) → list[RemoteFile]
    download(http, file, target)    → None
    params: list[str]               # shortNames the source produces

Per-office implementations live in ``ecmwf.py``, ``dwd.py``, and
``meteofrance.py``. This module only carries the bits genuinely shared
across them.
"""

from dataclasses import dataclass
from pathlib import Path

import httpx


# -- RemoteFile --

@dataclass(frozen=True)
class RemoteFile:
    """One file to download from a forecast run."""
    url: str
    relative_path: str   # under {model}/{init_time:%Y-%m-%d-%Hz}/
    step: int
    member_type: str
    member: int | None = None   # ensemble member number (1-based), None for det
    n_members: int | None = None  # expected total members, None for det
    analysis: bool = False        # copy to analysis dir on ingest


def _fetch_plain(http: httpx.Client, url: str, target: Path) -> None:
    """Stream-download a URL to disk, write atomically."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        with http.stream("GET", url) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1024 * 1024):
                    f.write(chunk)
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
