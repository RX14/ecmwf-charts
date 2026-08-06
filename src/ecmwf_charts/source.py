"""Source protocol — RemoteFile dataclass, the Source typing.Protocol, and
the shared streaming-GET helper.

A Source knows how to generate a list of remote files for a forecast run
and how to download each file. The scheduler and ingester are
source-agnostic: they iterate files without knowing the data provider's
URL scheme or download mechanics.

Per-office implementations live in ``ecmwf.py``, ``dwd/``, ``cmc/``, and
``metoffice.py``. This module only carries the bits genuinely shared
across them.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import httpx
from botocore.exceptions import ClientError

log = logging.getLogger(__name__)


# -- RemoteFile --

@dataclass(frozen=True)
class RemoteFile:
    """One file to download from a forecast run.

    No ``step`` field: a file can carry one step (most sources) or many
    (Météo-France's multi-step deterministic packages), and the ingester
    reads step from each GRIB message at conversion time. Analysis-dir
    routing is decided per (param, step) against the ``"an"`` slots in
    ``expected_outputs`` rather than via a per-file flag, for the same
    reason.
    """
    url: str
    relative_path: str   # under {model}/{init_time:%Y-%m-%d-%Hz}/
    member_type: str
    # Normalised dedup identity for the store's ``source_url`` column --
    # equal to ``url`` for most sources; DWD ensembles collapse the
    # ``/e/NN/`` member segment so all N member URLs of one ensemble
    # bucket share the same key. Set by the source when constructing
    # the RemoteFile, so the ingester can dedup without consulting the
    # source afterwards. No default: silent identity-dedup is a footgun.
    dedup_key: str
    member: int | None = None   # ensemble member number (1-based), None for det
    n_members: int | None = None  # expected total members, None for det
    # The params this specific file is expected to contain — bulk grib files
    # (ECMWF, MF) declare the source's full set; per-param sources (DWD)
    # declare just {their one param}. Drives the ingester's mismatch warning
    # so it doesn't fire spuriously when a per-param file legitimately has
    # only one of the source's declared params.
    expected_params: frozenset[str] = frozenset()
    # The set of (target_mt, param, step) OM files the ingester should produce
    # from this download. Populated by the source when building the file; the
    # ingester uses it to preallocate TargetFiles, route Fields into them, and
    # warn precisely when a slot arrives empty. Forecast slots come from the
    # source (stored_member_types × expected_params × steps_in_file);
    # ProductConfig.files_for_run adds ("an", param, 0) entries when the
    # product stores its step-0 field as analysis.
    expected_outputs: frozenset[tuple[str, str, int]] = frozenset()


def forecast_outputs(
    stored_member_types: list[str],
    expected_params: frozenset[str],
    step: int,
) -> frozenset[tuple[str, str, int]]:
    """Compute the forecast slots for one file: the set of
    (target_mt, param, step) OM files the ingester will produce.
    Used by Source.files_for_run and path_to_remote_file so both
    agree on expected_outputs and the round-trip equality holds."""
    return frozenset(
        (mt, param, step)
        for mt in stored_member_types
        for param in expected_params
    )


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

    def published_slots(
        self, init_time: datetime, steps: list[int],
    ) -> frozenset[tuple[str, str, int]]: ...

    def files_for_run(
        self, init_time: datetime, steps: list[int],
    ) -> list[RemoteFile]: ...

    def download(self, file: RemoteFile, target: Path) -> None: ...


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


def _s3_get(client, bucket: str, log_label: str | None = None, **get_object_kwargs):
    """Wrap ``client.get_object`` and return None on any ClientError so the
    caller can decide to fall back to an HTTP origin or raise. Logging is
    opt-in via ``log_label`` (like ``_fetch_plain``): with a label, non-
    NoSuchKey errors warn (NoSuchKey stays quiet -- it's the publication
    race); without one, the helper is silent and the caller owns error
    reporting."""
    try:
        return client.get_object(Bucket=bucket, **get_object_kwargs)
    except ClientError as e:
        if log_label and e.response["Error"]["Code"] != "NoSuchKey":
            log.warning("%s S3 %s", log_label, e.response["Error"]["Code"])
        return None


def _s3_full_file(
    client, bucket: str, key: str, target: Path, log_label: str | None = None,
) -> bool:
    """Stream a whole S3 object to ``target`` (atomic via .tmp + rename).
    Returns False on any S3 ClientError so the caller can fall back to an
    HTTP origin (ECMWF) or raise (Met Office, which has no origin). Logging
    is opt-in via ``log_label``: ECMWF passes one to log per-file size; Met
    Office leaves it None (the ingester already logs each ingest, and a
    thousand files a run would otherwise flood the journal)."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        resp = _s3_get(client, bucket, log_label, Key=key)
        if resp is None:
            return False
        if log_label:
            log.info("%s (%.1f MiB)", log_label, resp["ContentLength"] / (1 << 20))
        with open(tmp, "wb") as f:
            for chunk in resp["Body"].iter_chunks(chunk_size=1024 * 1024):
                f.write(chunk)
        tmp.replace(target)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
