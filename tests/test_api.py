"""Tests for the HTTP API.

Uses OM fixtures through the full stack: API → Reader → OmFileReader.
"""

from datetime import datetime, timedelta
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from ecmwf_charts.api import make_app
from ecmwf_charts.store import MemberType, Run, Store

FIXTURE_DIR = Path(__file__).parent / "fixtures"
OM_FIXTURE_DIR = FIXTURE_DIR / "om"
INIT_TIME = datetime(2026, 4, 10, 12)
RUN = Run(model="aifs", init_time=INIT_TIME)
STEPS = [0, 6, 12]
VALID_TIMES = [(INIT_TIME + timedelta(hours=s)).isoformat() for s in STEPS]


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    s.create_run(RUN)
    for step, vt in zip(STEPS, VALID_TIMES):
        for mt in [MemberType.CF, MemberType.PF, MemberType.FC]:
            for param in ["2d", "2t"]:
                fixture_mt = "cf" if mt == MemberType.FC else mt.value
                om_path = OM_FIXTURE_DIR / f"{fixture_mt}_{param}_{step:03d}.om"
                s.register_forecasts(
                    RUN, vt, mt, f"https://test/{mt.value}_{step:03d}",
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
        assert runs[0]["model"] == "aifs"
        assert runs[0]["init_time"] == "2026-04-10T12:00:00"

    def test_filters_by_model(self, client):
        resp = client.get("/api/runs", params={"model": "nonexistent"})
        assert resp.status_code == 200
        assert resp.json() == []


class TestGetTraces:
    def test_returns_traces(self, client):
        resp = client.get("/api/traces", params={
            "model": "aifs",
            "init_time": "2026-04-10T12:00:00",
            "param": "2d",
            "lat": "52.5",
            "lon": "13.5",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["param"] == "2d"
        assert data["unit"] == "°C"
        # cf has 1 member, pf has 3 members, fc has 1 member
        assert len(data["traces"]) == 5
        # Each trace should have 3 steps
        for trace in data["traces"]:
            assert trace["valid_times"] == VALID_TIMES
            assert len(trace["values"]) == 3

    def test_missing_required_param_returns_400(self, client):
        resp = client.get("/api/traces", params={"model": "aifs"})
        assert resp.status_code == 400

    def test_nonexistent_run_returns_empty(self, client):
        resp = client.get("/api/traces", params={
            "model": "aifs",
            "init_time": "2099-01-01T00:00:00",
            "param": "2d",
            "lat": "52.5",
            "lon": "13.5",
        })
        assert resp.status_code == 200
        assert resp.json()["traces"] == []

    def test_comma_separated_models(self, client):
        resp = client.get("/api/traces", params={
            "model": "aifs,nonexistent",
            "init_time": "2026-04-10T12:00:00",
            "param": "2d",
            "lat": "52.5",
            "lon": "13.5",
        })
        assert resp.status_code == 200
        data = resp.json()
        # Should still return aifs traces, ignore nonexistent
        assert len(data["traces"]) == 5
        assert all(t["model"] == "aifs" for t in data["traces"])

    def test_bad_lat_returns_400(self, client):
        resp = client.get("/api/traces", params={
            "model": "aifs",
            "init_time": "2026-04-10T12:00:00",
            "param": "2d",
            "lat": "notanumber",
            "lon": "13.5",
        })
        assert resp.status_code == 400


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    """Parse SSE text into [(event_name, data_dict), ...]."""
    import json
    events = []
    event_name = ""
    for line in text.splitlines():
        if line.startswith("event: "):
            event_name = line[7:]
        elif line.startswith("data: "):
            events.append((event_name, json.loads(line[6:])))
    return events


class TestStream:
    """SSE stream endpoint — uses until= to match fixture data so it completes."""

    def test_stream_completes_with_until(self, client):
        """until narrows expected set to fixture steps [0, 6],
        so the stream fires done without mocking."""
        with client.stream("GET", "/api/stream", params={
            "model": "aifs",
            "init_time": "2026-04-10T12:00:00",
            "param": "2t",
            "lat": "52.5",
            "lon": "13.5",
            "until": "2026-04-10T21:00:00",  # step 12 (valid 00:00) excluded
        }) as resp:
            assert resp.status_code == 200
            body = resp.read().decode()

        events = _parse_sse(body)
        names = [e[0] for e in events]
        assert names[0] == "init"
        assert names[-1] == "done"
        step_events = [e[1] for e in events if e[0] == "step"]
        assert len(step_events) == 6  # 2 valid_times × 3 member_types (cf, fc, pf)
        assert all(e["valid_time"] in VALID_TIMES[:2] for e in step_events)

    def test_stream_init_event_has_filtered_valid_times(self, client):
        """The init event reflects the filtered valid_time list."""
        with client.stream("GET", "/api/stream", params={
            "model": "aifs",
            "init_time": "2026-04-10T12:00:00",
            "param": "2t",
            "lat": "52.5",
            "lon": "13.5",
            "since": "2026-04-10T18:00:00",  # step 6 onward
            "until": "2026-04-11T00:00:00",  # through step 12
        }) as resp:
            body = resp.read().decode()

        events = _parse_sse(body)
        init = events[0][1]
        assert init["models"]["aifs"]["valid_times"] == VALID_TIMES[1:]
