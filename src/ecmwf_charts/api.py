"""HTTP API — serves forecast trace data to the web UI.

Endpoints:
  GET /runs                — list available (model, init_time) pairs
  GET /traces?model=...    — (legacy) complete trace data as JSON
  GET /stream?model=...    — SSE stream of incremental step data
"""

import json
import logging
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from ecmwf_charts.reader import Reader
from ecmwf_charts.store import Run, Store

_log = logging.getLogger(__name__)


class _AccessLogMiddleware:
    """Log requests with method, path (no query string), status, and duration."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        t0 = time.perf_counter()
        status = 0

        async def send_wrapper(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        await self.app(scope, receive, send_wrapper)
        elapsed = time.perf_counter() - t0
        method = scope["method"]
        path = scope["path"]
        qs = scope.get("query_string", b"").decode()
        if qs:
            from urllib.parse import parse_qs, urlencode
            params = parse_qs(qs, keep_blank_values=True)
            for key in ("lat", "lon"):
                params.pop(key, None)
            qs = urlencode(params, doseq=True)
        url = f"{path}?{qs}" if qs else path
        _log.info("%s %s %d %.3fs", method, url, status, elapsed)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def make_app(store: Store) -> Starlette:
    reader = Reader(store)

    def list_runs(request: Request) -> JSONResponse:
        model = request.query_params.get("model")
        runs = store.list_runs(model=model, has_data=True)
        return JSONResponse([
            {"model": r.model, "init_time": r.init_time.isoformat()}
            for r in runs
        ])

    async def get_traces(request: Request) -> JSONResponse:
        try:
            model = request.query_params["model"]
            init_time = datetime.fromisoformat(request.query_params["init_time"])
            param = request.query_params["param"]
            lat = float(request.query_params["lat"])
            lon = float(request.query_params["lon"])
        except (KeyError, ValueError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        runs = [Run(model=m.strip(), init_time=init_time) for m in model.split(",")]
        data = await reader.read(param, lat, lon, runs=runs)
        return JSONResponse(asdict(data))

    async def stream(request: Request) -> StreamingResponse:
        try:
            models = request.query_params.getlist("model")
            params = request.query_params.getlist("param")
            init_time = datetime.fromisoformat(request.query_params["init_time"])
            lat = float(request.query_params["lat"])
            lon = float(request.query_params["lon"])
            since_raw = request.query_params.get("since")
            until_raw = request.query_params.get("until")
            since = datetime.fromisoformat(since_raw) if since_raw else None
            until = datetime.fromisoformat(until_raw) if until_raw else None
        except (KeyError, ValueError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        runs = [Run(model=m, init_time=init_time) for m in models]
        result = await reader.stream(params, lat, lon, runs, since=since, until=until)

        async def generate():
            try:
                yield _sse("init", {
                    "lat": result.lat,
                    "lon": result.lon,
                    "params": {p: {"unit": u} for p, u in result.units.items()},
                    "models": {
                        model: {
                            "init_time": init_time.isoformat(),
                            "valid_times": me.valid_times,
                            "member_types": me.member_types,
                        }
                        for model, me in result.expected.items()
                    },
                })
                async for step in result.points:
                    yield _sse("step", asdict(step))
                yield _sse("done", {})
            finally:
                result.stop()

        return StreamingResponse(generate(), media_type="text/event-stream")

    web_dir = Path(__file__).resolve().parent.parent.parent / "web"

    return Starlette(
        routes=[
            Route("/api/runs", list_runs),
            Route("/api/traces", get_traces),
            Route("/api/stream", stream),
            Mount("/", StaticFiles(directory=web_dir, html=True)),
        ],
        middleware=[
            Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"]),
            Middleware(_AccessLogMiddleware),
        ],
    )
