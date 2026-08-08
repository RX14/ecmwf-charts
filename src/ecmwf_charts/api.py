"""HTTP API — serves forecast trace data to the web UI.

Endpoints:
  GET /runs                — list available (model, init_time) pairs
  GET /traces?model=...    — (legacy) complete trace data as JSON
  GET /stream?model=...    — SSE stream of incremental step data
  GET /api/eclipse/places  — populated places within eclipse map bounds
"""

import json
import logging
import re
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from ecmwf_charts.reader import Reader
from ecmwf_charts.store import Run, Store

_log = logging.getLogger(__name__)


_HASHED_ASSET = re.compile(r"-[A-Z0-9]{8}\.")
"""esbuild content-hashed filenames like material-symbols-outlined-BJ4VKRK3.woff2."""


class _CacheMiddleware:
    """Set Cache-Control based on whether the asset has a content hash."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        path = scope["path"]

        async def send_with_cache(message):
            if message["type"] == "http.response.start":
                headers = dict(message.get("headers", []))
                if _HASHED_ASSET.search(path):
                    cc = b"public, max-age=31536000, immutable"
                elif path.startswith("/dist/"):
                    cc = b"no-cache"
                elif path == "/" or path.endswith(".html"):
                    cc = b"no-cache"
                else:
                    cc = None
                if cc:
                    raw_headers = list(message.get("headers", []))
                    raw_headers = [(k, v) for k, v in raw_headers if k != b"cache-control"]
                    raw_headers.append((b"cache-control", cc))
                    message = {**message, "headers": raw_headers}
            await send(message)

        await self.app(scope, receive, send_with_cache)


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


def _json_default(obj):
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=_json_default)}\n\n"


def _build_init_payload(result) -> dict:
    """Construct the SSE init event payload from a StreamResult.

    Two param surfaces, each with a distinct role for the chart:
    - top-level `params`: requested → structured metadata (display unit,
      WMO short name, level, leveltype). The unit is used for axis
      labels; the other fields let the FE render labels for codes like
      ``t@850hPa`` without re-parsing them client-side.
    - per-run `params`: requested → only those this run yields (trace
      filtering — e.g. don't draw an ICON-D2 line on a chart for a param
      ICON-D2 doesn't natively produce).
    """
    return {
        "lat": result.lat,
        "lon": result.lon,
        "params": {
            p.code: {
                "unit": p.display_unit,
                "wmo_short": p.wmo_short,
                "leveltype": p.leveltype,
                "level": p.level,
            }
            for p in result.params
        },
        "runs": {
            run_id: {
                "model": re.model,
                "init_time": re.init_time,
                "valid_times": re.valid_times,
                "member_types": re.member_types,
                "params": re.params,
            }
            for run_id, re in result.expected.items()
        },
    }


def make_app(store: Store) -> Starlette:
    reader = Reader(store)

    def list_runs(request: Request) -> JSONResponse:
        model = request.query_params.get("model")
        runs = store.list_runs(model=model, has_data=True)
        return JSONResponse([
            {"run_id": r.id, "model": r.model,
             "init_time": r.init_time.isoformat() if r.init_time else None}
            for r in runs
        ])

    async def get_traces(request: Request) -> JSONResponse:
        try:
            run_ids = request.query_params.getlist("run")
            param = request.query_params["param"]
            lat = float(request.query_params["lat"])
            lon = float(request.query_params["lon"])
        except (KeyError, ValueError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        runs = store.get_runs_by_id(run_ids)
        data = await reader.read(param, lat, lon, runs=runs)
        return Response(
            json.dumps(asdict(data), default=_json_default),
            media_type="application/json",
        )

    async def cloud_product(request: Request) -> Response:
        model = request.path_params["model"]
        run_id = request.path_params["run"]
        filename = request.path_params["filename"]
        if Path(filename).name != filename or not filename.endswith(".png"):
            return Response(status_code=404)
        root = store.data_dir.resolve()
        path = (root / model / run_id / filename).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            return Response(status_code=404)
        if not path.is_file():
            return Response(status_code=404)
        return Response(path.read_bytes(), media_type="image/png")

    async def stream(request: Request) -> StreamingResponse:
        try:
            run_ids = request.query_params.getlist("run")
            params = request.query_params.getlist("param")
            lat = float(request.query_params["lat"])
            lon = float(request.query_params["lon"])
            since_raw = request.query_params.get("since")
            until_raw = request.query_params.get("until")
            since = datetime.fromisoformat(since_raw) if since_raw else None
            until = datetime.fromisoformat(until_raw) if until_raw else None
        except (KeyError, ValueError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        runs = store.get_runs_by_id(run_ids)
        result = await reader.stream(params, lat, lon, runs, since=since, until=until)

        async def generate():
            try:
                yield _sse("init", _build_init_payload(result))
                async for step in result.points:
                    yield _sse("step", asdict(step))
                yield _sse("done", {})
            finally:
                result.stop()

        return StreamingResponse(generate(), media_type="text/event-stream")

    web_dir = Path(__file__).resolve().parent.parent.parent / "web"

    def eclipse_places(request: Request) -> JSONResponse:
        bounds_raw = request.query_params.get("bounds")
        if not bounds_raw:
            return JSONResponse({"error": "bounds parameter required"}, status_code=400)
        try:
            min_lat, min_lon, max_lat, max_lon = (float(x) for x in bounds_raw.split(","))
        except ValueError:
            return JSONResponse({"error": "invalid bounds"}, status_code=400)
        places_path = (
            Path(__file__).resolve().parent / "assets" / "natural_earth" / "populated_places_10m.geojson"
        )
        with places_path.open() as f:
            data = json.load(f)
        result = []
        for feature in data["features"]:
            props = feature["properties"]
            lat = props["LATITUDE"]
            lon = props["LONGITUDE"]
            if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
                result.append({"name": props["NAME"], "lat": lat, "lon": lon})
        return JSONResponse(result)

    return Starlette(
        routes=[
            Route("/cloud/{model}/{run}/{filename}", cloud_product),
            Route("/api/runs", list_runs),
            Route("/api/traces", get_traces),
            Route("/api/stream", stream),
            Route("/api/eclipse/places", eclipse_places),
            Mount("/", StaticFiles(directory=web_dir, html=True)),
        ],
        middleware=[
            Middleware(GZipMiddleware, minimum_size=500),
            Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"]),
            Middleware(_AccessLogMiddleware),
            Middleware(_CacheMiddleware),
        ],
    )
