"""Auto-generate synthetic GRIB and OM fixtures on first test run, and
ensure no boto3 call ever escapes to real AWS — every test runs inside
moto's in-memory S3 mock with the ecmwf-forecasts bucket pre-created
(empty, public-read, matching the real bucket's anonymous access)."""

import json
from pathlib import Path
from types import SimpleNamespace

import boto3
import httpx
import pytest
from moto import mock_aws

FIXTURE_DIR = Path(__file__).parent / "fixtures"
S3_BUCKET = "ecmwf-forecasts"
S3_REGION = "eu-central-1"

# Match the real bucket's anonymous-read policy so the production UNSIGNED
# client works against moto without changing src/ for tests.
_PUBLIC_READ_POLICY = json.dumps({
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Principal": "*",
        "Action": "s3:GetObject",
        "Resource": f"arn:aws:s3:::{S3_BUCKET}/*",
    }],
})


def pytest_configure(config):
    # Regenerate synthetic fixtures whenever make_fixtures.py has been
    # touched since cf_000.grib2 was last written. Catches both the
    # first-run case (no fixtures exist) and the "new fixture was added
    # to make_fixtures.py but old generated set is on disk" case.
    import subprocess, sys
    script = FIXTURE_DIR.parent / "make_fixtures.py"
    canary = FIXTURE_DIR / "cf_000.grib2"
    if not canary.exists() or canary.stat().st_mtime < script.stat().st_mtime:
        subprocess.check_call([sys.executable, str(script)])


@pytest.fixture
def mock_office():
    """Factory yielding fake Office stand-ins for Source ctor injection.

    Each call returns a SimpleNamespace with ``.http`` (an httpx.Client,
    optionally configured with a MockTransport) plus the small subset of
    Office attributes Source code reads. Sources accept any object with
    a ``.http`` attribute — no Protocol conformance required.

    Usage:
        office = mock_office(handler=my_handler)
        source = DWDSource(office=office, endpoint="icon-d2", ...)
        source.download(file, target)
    """
    clients: list[httpx.Client] = []

    def make(handler=None, client=None):
        if client is None:
            transport = httpx.MockTransport(handler) if handler else None
            client = httpx.Client(transport=transport) if transport else httpx.Client()
        clients.append(client)
        return SimpleNamespace(http=client, products=[], name="mock")

    yield make
    for c in clients:
        c.close()


@pytest.fixture
def s3():
    """Per-test moto mock_aws + an empty ecmwf-forecasts bucket with the
    public-read policy. Tests that exercise any code path going through
    boto3 (ECMWFSource.download, _s3_* helpers) must request this fixture
    — otherwise the call would hit real S3."""
    with mock_aws():
        client = boto3.client("s3", region_name=S3_REGION)
        client.create_bucket(
            Bucket=S3_BUCKET,
            CreateBucketConfiguration={"LocationConstraint": S3_REGION},
        )
        client.put_bucket_policy(Bucket=S3_BUCKET, Policy=_PUBLIC_READ_POLICY)
        yield client
