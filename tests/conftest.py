"""Auto-generate synthetic GRIB and OM fixtures on first test run."""

from pathlib import Path

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def pytest_configure(config):
    if not (FIXTURE_DIR / "cf_000.grib2").exists():
        import subprocess, sys
        subprocess.check_call([sys.executable, str(FIXTURE_DIR.parent / "make_fixtures.py")])
