"""Tests for the HTTP API.

Uses OM fixtures through the full stack: API → Reader → OmFileReader.
"""

from datetime import datetime, timedelta
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from ecmwf_charts.api import make_app
from ecmwf_charts.store import MemberType, Store

FIXTURE_DIR = Path(__file__).parent / "fixtures"
OM_FIXTURE_DIR = FIXTURE_DIR / "om"
INIT_TIME = datetime(2026, 4, 10, 12)
STEPS = [0, 6, 12]
VALID_TIMES = [(INIT_TIME + timedelta(hours=s)).isoformat() for s in STEPS]


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db", tmp_path / "gribs")
    run = s.create_run("aifs", INIT_TIME)
    for step, vt in zip(STEPS, VALID_TIMES):
        for mt in [MemberType.CF, MemberType.PF, MemberType.FC]:
            for param in ["2d", "2t"]:
                fixture_mt = "cf" if mt == MemberType.FC else mt.value
                om_path = OM_FIXTURE_DIR / f"{fixture_mt}_{param}_{step:03d}.om"
                s.register_forecasts(
                    run, vt, mt, f"https://test/{mt.value}_{step:03d}",
                    [(param, om_path)],
                )
    yield s
    s.close()


@pytest.fixture
def client(store):
    return TestClient(make_app(store))


RUN_ID = "aifs_2026-04-10-12z"


class TestCloudProducts:
    def test_serves_run_png(self, client, store):
        run_dir = store.data_dir / "aifs" / "2026-04-10-12z"
        run_dir.mkdir(parents=True)
        product = run_dir / "risk.png"
        product.write_bytes(b"PNG DATA")

        response = client.get("/cloud/aifs/2026-04-10-12z/risk.png")

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content == b"PNG DATA"

    def test_missing_run_png_returns_404(self, client):
        response = client.get("/cloud/aifs/2026-04-10-12z/missing.png")
        assert response.status_code == 404

    def test_rejects_path_traversal(self, client, store):
        outside = store.data_dir.parent / "secret.png"
        outside.write_bytes(b"secret")

        response = client.get("/cloud/aifs/2026-04-10-12z/../../secret.png")

        assert response.status_code in (400, 404)
        assert response.content != b"secret"


class TestListRuns:
    def test_returns_all_runs(self, client):
        resp = client.get("/api/runs")
        assert resp.status_code == 200
        runs = resp.json()
        assert len(runs) == 1
        assert runs[0]["model"] == "aifs"
        assert runs[0]["run_id"] == RUN_ID

    def test_filters_by_model(self, client):
        resp = client.get("/api/runs", params={"model": "nonexistent"})
        assert resp.status_code == 200
        assert resp.json() == []


class TestGetTraces:
    def test_returns_traces(self, client):
        resp = client.get("/api/traces", params={
            "run": RUN_ID,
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
        resp = client.get("/api/traces", params={"run": RUN_ID})
        assert resp.status_code == 400

    def test_nonexistent_run_returns_empty(self, client):
        resp = client.get("/api/traces", params={
            "run": "aifs_2099-01-01-00z",
            "param": "2d",
            "lat": "52.5",
            "lon": "13.5",
        })
        assert resp.status_code == 200
        assert resp.json()["traces"] == []

    def test_multiple_runs(self, client):
        resp = client.get("/api/traces", params=[
            ("run", RUN_ID),
            ("run", "nonexistent_2026-01-01-00z"),
            ("param", "2d"),
            ("lat", "52.5"),
            ("lon", "13.5"),
        ])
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
        """until narrows expected set to fixture valid_times [0, 6h],
        so the stream fires done without mocking."""
        with client.stream("GET", "/api/stream", params=[
            ("run", RUN_ID),
            ("param", "2t"),
            ("lat", "52.5"),
            ("lon", "13.5"),
            ("until", "2026-04-10T21:00:00"),  # step 12 (valid 00:00) excluded
        ]) as resp:
            assert resp.status_code == 200
            body = resp.read().decode()

        events = _parse_sse(body)
        names = [e[0] for e in events]
        assert names[0] == "init"
        assert names[-1] == "done"
        step_events = [e[1] for e in events if e[0] == "step"]
        assert len(step_events) == 6  # 2 valid_times × 3 member_types (cf, fc, pf)
        assert all(e["run_id"] == RUN_ID for e in step_events)
        assert all(e["valid_time"] in VALID_TIMES[:2] for e in step_events)

    def test_stream_init_event_has_filtered_valid_times(self, client):
        """The init event reflects the filtered valid_time list."""
        with client.stream("GET", "/api/stream", params=[
            ("run", RUN_ID),
            ("param", "2t"),
            ("lat", "52.5"),
            ("lon", "13.5"),
            ("since", "2026-04-10T18:00:00"),
            ("until", "2026-04-11T00:00:00"),
        ]) as resp:
            body = resp.read().decode()

        events = _parse_sse(body)
        init = events[0][1]
        assert init["runs"][RUN_ID]["valid_times"] == VALID_TIMES[1:]

    def test_init_payload_separates_global_units_from_per_run_params(self):
        """The SSE init payload has two param surfaces with distinct roles:
        - Top-level ``params`` maps every requested param to its display
          unit. Used by the chart for axis labels regardless of which
          run contributes the data.
        - Per-run ``params`` lists which of the requested params that run
          will actually yield. Used by the chart to decide which traces
          to draw for which run.

        Tested against the pure init-payload builder rather than over a
        stream — TestClient and ASGITransport both buffer SSE responses to
        completion, so partial-read mid-stream isn't possible. The builder
        is the only logic specific to the init event; the SSE wrapping is
        a one-line concern."""
        from ecmwf_charts.api import _build_init_payload
        from ecmwf_charts.param import Param
        from ecmwf_charts.reader import RunExpected, StreamResult
        result = StreamResult(
            lat=48.86, lon=2.35,
            params=[Param.from_code("2t"), Param.from_code("2d")],
            expected={
                "aifs_run": RunExpected(
                    model="aifs", init_time="2026-04-10T12:00:00",
                    valid_times=[], member_types=["fc"],
                    params=["2t", "2d"],
                ),
                "icond2_run": RunExpected(
                    model="icon-d2", init_time="2026-05-01T06:00:00",
                    valid_times=[], member_types=["fc"],
                    params=["2t"],
                ),
            },
            points=None, _stop_event=None,
        )
        payload = _build_init_payload(result)
        assert set(payload["params"].keys()) == {"2t", "2d"}
        assert payload["params"]["2t"]["unit"] == "°C"
        assert payload["params"]["2d"]["unit"] == "°C"
        assert set(payload["runs"]["aifs_run"]["params"]) == {"2t", "2d"}
        assert payload["runs"]["icond2_run"]["params"] == ["2t"]

    def test_init_payload_params_carry_structured_metadata(self):
        """Each requested param in the init payload carries its structured
        metadata (wmo_short, level, leveltype) alongside the display unit
        so the FE can render labels for pressure-level codes like
        ``t@850hPa`` without re-parsing them client-side."""
        from ecmwf_charts.api import _build_init_payload
        from ecmwf_charts.param import Param
        from ecmwf_charts.reader import RunExpected, StreamResult
        result = StreamResult(
            lat=0.0, lon=0.0,
            params=[Param.from_code(c) for c in ("2t", "t@850hPa", "tcc")],
            expected={
                "r": RunExpected(
                    model="m", init_time="2026-04-10T12:00:00",
                    valid_times=[], member_types=["fc"],
                    params=["2t", "t@850hPa", "tcc"],
                ),
            },
            points=None, _stop_event=None,
        )
        payload = _build_init_payload(result)
        assert payload["params"]["2t"] == {
            "unit": "°C", "wmo_short": "2t",
            "leveltype": "heightAboveGround", "level": 2,
        }
        assert payload["params"]["t@850hPa"] == {
            "unit": "°C", "wmo_short": "t",
            "leveltype": "isobaricInhPa", "level": 850,
        }
        assert payload["params"]["tcc"] == {
            "unit": "%", "wmo_short": "tcc",
            "leveltype": "entireAtmosphere", "level": 0,
        }
