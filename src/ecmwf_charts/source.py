"""Source protocol — RemoteFile dataclass, the Source typing.Protocol, and
the shared streaming-GET helper.

A Source knows how to generate a list of remote files for a forecast run
and how to download each file. The scheduler and ingester are
source-agnostic: they iterate files without knowing the data provider's
URL scheme or download mechanics.

Per-office implementations live in ``ecmwf.py``, ``dwd.py``, and
``meteofrance.py``. This module only carries the bits genuinely shared
across them.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import httpx

log = logging.getLogger(__name__)


# -- RemoteFile --

@dataclass(frozen=True)
class RemoteFile:
    """One file to download from a forecast run.

    No ``step`` field: a file can carry one step (most sources) or many
    (Météo-France's multi-step deterministic packages), and the ingester
    reads step from each GRIB message at conversion time. Analysis-dir
    routing is decided per-message-step against ``DownloadJob.analysis_steps``
    rather than via a per-file flag, for the same reason.
    """
    url: str
    relative_path: str   # under {model}/{init_time:%Y-%m-%d-%Hz}/
    member_type: str
    member: int | None = None   # ensemble member number (1-based), None for det
    n_members: int | None = None  # expected total members, None for det
    # The params this specific file is expected to contain — bulk grib files
    # (ECMWF, MF) declare the source's full set; per-param sources (DWD)
    # declare just {their one param}. Drives the ingester's mismatch warning
    # so it doesn't fire spuriously when a per-param file legitimately has
    # only one of the source's declared params.
    expected_params: frozenset[str] = frozenset()


class Source(Protocol):
    """The contract every per-office Source class satisfies.

    ``http`` is set by ``Office.run`` before any download is dispatched —
    callers must not depend on it being non-None at construction time.
    Sources construct ``self.http = None`` in __init__ and assert it's
    set when ``download`` is invoked.
    """

    member_types: list[str]
    params: list[str]
    http: httpx.Client | None

    @property
    def stored_member_types(self) -> list[str]: ...

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]: ...

    def download(self, file: RemoteFile, target: Path) -> None: ...

    def dedup_url(self, url: str) -> str:
        """Normalise a download URL to its dedup-bucket identity. The
        store's ``source_url`` column is used only as a dedup key —
        not for re-fetch or display — so per-member URLs that all land
        in the same bucket (DWDV1 ensembles, where each member is its
        own URL but the bucket converts as one) collapse to a shared
        identity. Default: identity. Sources whose URL shape needs
        collapsing override."""
        ...


def _fetch_plain(
    http: httpx.Client, url: str, target: Path,
    log_label: str | None = None,
) -> None:
    """Stream-download a URL to disk, write atomically. If log_label is
    set, log "<label> (X.X MiB)" once the response headers are in (no
    extra HEAD round-trip — size comes from the GET's Content-Length)."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        with http.stream("GET", url, follow_redirects=True) as r:
            r.raise_for_status()
            if log_label is not None:
                size_mib = int(r.headers.get("content-length", "0")) / (1 << 20)
                log.info("%s (%.1f MiB)", log_label, size_mib)
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1024 * 1024):
                    f.write(chunk)
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
