"""HTTP API — serves forecast trace data to the web UI.

Two endpoints:
  GET /runs                — list available (model, init_time) pairs
  GET /traces?model=...    — trace data for one run, one param, one point
      &init_time=...
      &param=...
      &lat=...&lon=...
"""

from dataclasses import asdict
from datetime import datetime

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ecmwf_charts.reader import Reader
from ecmwf_charts.store import Run, Store


def make_app(store: Store) -> Starlette:
    reader = Reader(store)

    def list_runs(request: Request) -> JSONResponse:
        model = request.query_params.get("model")
        runs = store.list_runs(model=model)
        return JSONResponse([
            {"model": r.model, "init_time": r.init_time.isoformat()}
            for r in runs
        ])

    def get_traces(request: Request) -> JSONResponse:
        try:
            model = request.query_params["model"]
            init_time = datetime.fromisoformat(request.query_params["init_time"])
            param = request.query_params["param"]
            lat = float(request.query_params["lat"])
            lon = float(request.query_params["lon"])
        except (KeyError, ValueError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        run = Run(model=model, init_time=init_time)
        data = reader.read(param, lat, lon, runs=[run])
        return JSONResponse(asdict(data))

    return Starlette(
        routes=[
            Route("/runs", list_runs),
            Route("/traces", get_traces),
        ],
        middleware=[
            Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"]),
        ],
    )
