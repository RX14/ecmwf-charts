"""Auto-generate synthetic GRIB and OM fixtures on first test run, and
ensure no boto3 call ever escapes to real AWS — every test runs inside
moto's in-memory S3 mock with the ecmwf-forecasts bucket pre-created
(empty, public-read, matching the real bucket's anonymous access)."""

import json
from pathlib import Path

import boto3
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
    if not (FIXTURE_DIR / "cf_000.grib2").exists():
        import subprocess, sys
        subprocess.check_call([sys.executable, str(FIXTURE_DIR.parent / "make_fixtures.py")])


@pytest.fixture
def s3():
    """Per-test moto mock_aws + an empty ecmwf-forecasts bucket with the
    public-read policy. Tests that exercise any code path going through
    boto3 (EcmwfSource.download, _s3_* helpers) must request this fixture
    — otherwise the call would hit real S3."""
    with mock_aws():
        client = boto3.client("s3", region_name=S3_REGION)
        client.create_bucket(
            Bucket=S3_BUCKET,
            CreateBucketConfiguration={"LocationConstraint": S3_REGION},
        )
        client.put_bucket_policy(Bucket=S3_BUCKET, Policy=_PUBLIC_READ_POLICY)
        yield client
