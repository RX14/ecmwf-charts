"""Tests for the HTTP API.

Uses OM fixtures through the full stack: API → Reader → OmFileReader.
"""

from datetime import datetime
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from ecmwf_charts.api import make_app
from ecmwf_charts.store import MemberType, Run, Store

FIXTURE_DIR = Path(__file__).parent / "fixtures"
OM_FIXTURE_DIR = FIXTURE_DIR / "om"
RUN = Run(model="aifs-ens", init_time=datetime(2026, 4, 10, 12))
STEPS = [0, 6, 12]


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    s.create_run(RUN)
    for step in STEPS:
        for mt in [MemberType.CF, MemberType.PF]:
            for param in ["2d", "2t"]:
                om_path = OM_FIXTURE_DIR / f"{mt.value}_{param}_{step:03d}.om"
                s.register_forecasts(
                    RUN, step, mt, f"https://test/{mt.value}_{step:03d}",
                    [(param, om_path)],
                )
    yield s
    s.close()


@pytest.fixture
def client(store):
    return TestClient(make_app(store))


class TestListRuns:
    def test_returns_all_runs(self, client):
        resp = client.get("/api/runs")
        assert resp.status_code == 200
        runs = resp.json()
        assert len(runs) == 1
        assert runs[0]["model"] == "aifs-ens"
        assert runs[0]["init_time"] == "2026-04-10T12:00:00"

    def test_filters_by_model(self, client):
        resp = client.get("/api/runs", params={"model": "nonexistent"})
        assert resp.status_code == 200
        assert resp.json() == []


class TestGetTraces:
    def test_returns_traces(self, client):
        resp = client.get("/api/traces", params={
            "model": "aifs-ens",
            "init_time": "2026-04-10T12:00:00",
            "param": "2d",
            "lat": "52.5",
            "lon": "13.5",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["param"] == "2d"
        assert data["unit"] == "°C"
        # cf has 1 member (member 0), pf has 3 members (1, 2, 3)
        assert len(data["traces"]) == 4
        # Each trace should have 3 steps
        for trace in data["traces"]:
            assert trace["steps"] == [0, 6, 12]
            assert len(trace["values"]) == 3

    def test_missing_required_param_returns_400(self, client):
        resp = client.get("/api/traces", params={"model": "aifs-ens"})
        assert resp.status_code == 400

    def test_nonexistent_run_returns_empty(self, client):
        resp = client.get("/api/traces", params={
            "model": "aifs-ens",
            "init_time": "2099-01-01T00:00:00",
            "param": "2d",
            "lat": "52.5",
            "lon": "13.5",
        })
        assert resp.status_code == 200
        assert resp.json()["traces"] == []

    def test_comma_separated_models(self, client):
        resp = client.get("/api/traces", params={
            "model": "aifs-ens,nonexistent",
            "init_time": "2026-04-10T12:00:00",
            "param": "2d",
            "lat": "52.5",
            "lon": "13.5",
        })
        assert resp.status_code == 200
        data = resp.json()
        # Should still return aifs-ens traces, ignore nonexistent
        assert len(data["traces"]) == 4
        assert all(t["model"] == "aifs-ens" for t in data["traces"])

    def test_bad_lat_returns_400(self, client):
        resp = client.get("/api/traces", params={
            "model": "aifs-ens",
            "init_time": "2026-04-10T12:00:00",
            "param": "2d",
            "lat": "notanumber",
            "lon": "13.5",
        })
        assert resp.status_code == 400
