from datetime import datetime
from pathlib import Path

import numpy as np

from ecmwf_charts.eclipse_map import generate_eclipse_products, _CALCULATION_PARAMS
from ecmwf_charts.store import Run


class FakeStore:
    def __init__(self, run):
        self.run = run

    def list_runs(self, model=None, has_data=False):
        return [self.run]


def test_generate_eclipse_products_renders_complete_target_once(tmp_path, monkeypatch):
    run = Run("ukmo-global", datetime(2026, 8, 10, 18))
    store = FakeStore(run)
    (tmp_path / "ukmo-global" / "2026-08-10-18z").mkdir(parents=True)
    dem_dir = tmp_path / "copernicus_dem90"
    dem_dir.mkdir()
    for latitude in range(35, 46):
        (dem_dir / f"lat_{latitude}.om").touch()
    fake_forecasts = {param: object() for param in _CALCULATION_PARAMS}
    monkeypatch.setattr(
        "ecmwf_charts.eclipse_map.resolve_ensemble_forecasts",
        lambda *args, **kwargs: {"pf": fake_forecasts},
    )
    # expected_for_run returns (mt, param, valid_time) slots.
    fake_expected = {
        ("pf", param, f"2026-08-12T{step:02d}:00:00")
        for param in _CALCULATION_PARAMS
        for step in (18, 19)
    }
    monkeypatch.setattr(
        "ecmwf_charts.eclipse_map.expected_for_run",
        lambda *args, **kwargs: fake_expected,
    )
    calls = []

    monkeypatch.setattr(
        "ecmwf_charts.eclipse_map.ensemble_risk_map",
        lambda *args, **kwargs: (
            np.ones((2, 2), dtype=np.float32),
            np.full((2, 2), 0.9, dtype=np.float32),
        ),
    )
    monkeypatch.setattr(
        "ecmwf_charts.eclipse_map.render_risk_map",
        lambda risk, path, output_path, **kwargs: (
            calls.append((risk, output_path)), output_path.touch()
        ),
    )

    generated = generate_eclipse_products(store, tmp_path)

    run_dir = tmp_path / "ukmo-global" / "2026-08-10-18z"
    assert generated == [
        run_dir / "eclipse-risk-2026-08-12-18z-mean.png",
        run_dir / "eclipse-risk-2026-08-12-18z-p90.png",
        run_dir / "eclipse-risk-2026-08-12-19z-mean.png",
        run_dir / "eclipse-risk-2026-08-12-19z-p90.png",
    ]
    assert [path.name for _, path in calls] == [
        "eclipse-risk-2026-08-12-18z-mean.tmp.png",
        "eclipse-risk-2026-08-12-18z-p90.tmp.png",
        "eclipse-risk-2026-08-12-19z-mean.tmp.png",
        "eclipse-risk-2026-08-12-19z-p90.tmp.png",
    ]
    assert all(path.exists() for path in generated)


def test_generate_eclipse_products_skips_incomplete_target(tmp_path, monkeypatch):
    store = FakeStore(Run("ukmo-global", datetime(2026, 8, 10, 18)))
    monkeypatch.setattr(
        "ecmwf_charts.eclipse_map.ensemble_risk_map",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("not ready")),
    )

    assert generate_eclipse_products(store, tmp_path) == []


def test_generate_eclipse_products_skips_existing_pair(tmp_path, monkeypatch):
    output_dir = tmp_path / "eclipse"
    output_dir.mkdir()
    for aggregation in ("mean", "p90"):
        (output_dir / f"eclipse-risk-2026-08-12-18z-{aggregation}.png").touch()

    store = FakeStore(Run("ukmo-global", datetime(2026, 8, 10, 18)))
    monkeypatch.setattr(
        "ecmwf_charts.eclipse_map.ensemble_risk_map",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("recalculated")),
    )

    assert generate_eclipse_products(store, tmp_path) == []
