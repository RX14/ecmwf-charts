# ecmwf-charts design notes

Personal weather dashboard using ECMWF open data. Single user, ensemble-focused,
point-based graphs with optional European spatial charts.

## Data source

ECMWF publishes free forecast data at 0.25° resolution (~28km at equator, ~16km
E-W at UK/Berlin latitudes) via `data.ecmwf.int`. No API key needed. CC-BY-4.0.

### Models

- **AIFS ENS** (primary): AI ensemble, 51 members (1 cf + 50 pf), 6-hourly steps
  to 360h (15 days). All 4 daily runs go to 360h.
- **IFS ENS** (comparison): Physics-based ensemble, 51 members, 3-hourly to 144h
  then 6-hourly to 360h. Only 00z/12z runs go to 360h; 06z/18z stop at 144h.
- **IFS HRES** / **AIFS single**: Deterministic runs. Useful as additional traces.

### AIFS ENS cf is not a true control

The AIFS cf member has unperturbed initial conditions but the model itself is
stochastic — random noise is injected into the transformer at every step, for all
members including cf. Re-running it with a different seed gives different output.
ECMWF explicitly says it is "not a true control member."

### Publication timing (AIFS ENS, measured April 2026)

Steps trickle out ~1/minute starting at init+6h40m. IFS ENS drops as a batch
at init+7h40m.

| Time (00z run) | What's available |
|---|---|
| 06:40 UTC | Step 0 |
| 06:48 | Steps 0–48 (short range) |
| 07:00 | Steps 0–120 (5 days) |
| 07:40 | All steps to 360h |

IFS ENS: everything appears at 07:40 in one batch.

## Parameters

### Always (every check)

| Param | Description |
|---|---|
| `2t` | 2m temperature |
| `2d` | 2m dewpoint |
| `10u`/`10v` | 10m wind components |
| `tp` | Total precipitation |
| `tcc` | Total cloud cover |

### Usually

`lcc`/`mcc`/`hcc` (cloud layers, AIFS only), `ssrd` (solar radiation), `sf` (snowfall)

### Occasionally

`100u`/`100v`, `strd`, `sp`, `skt`, `gh` at 500hPa, `t` at 850hPa

### Notes

- AIFS reports cloud cover as 0–100%, IFS as 0–1 fraction.
- Radiation fields (`ssrd`, `strd`) are accumulated from forecast start (J/m²).
  Differencing consecutive steps gives energy per period; divide by seconds for W/m².
- `lcc`/`mcc`/`hcc` are only in AIFS, not IFS open data.
- No visibility or cloud base height in any open data stream.

## Architecture

```
Store       — SQLite index + GRIB files on disk
Ingester    — downloads from ECMWF, re-encodes to grid_simple, writes to store
Reader      — extracts point data from GRIBs using eccodes
API         — HTTP layer, calls reader, serves JSON to web UI
Web UI      — browser charts
```

The store is the only shared state. The ingester writes to it, the reader reads
from it. They don't know about each other.

### Data model

A query returns flat **traces**. Each trace is a time series from one ensemble
member of one run. The web UI decides how to style them.

```
{
  "param": "2d",
  "unit": "°C",
  "traces": [
    {"model": "aifs-ens", "init_time": "...", "member_type": "cf",
     "member": 0, "steps": [0, 6, 12, ...], "values": [...]},
    {"model": "aifs-ens", "init_time": "...", "member_type": "pf",
     "member": 1, "steps": [0, 6, 12, ...], "values": [...]},
    ...
  ]
}
```

Steps are per-trace because different models have different temporal resolution.

## GRIB packing and extraction performance

ECMWF publishes with CCSDS (AEC) compression. Extracting a single grid point
requires decompressing the entire 1M-point field — there is no partial decode.

We re-encode to `grid_simple` at ingest. Simple packing stores values as
N-bit scaled integers with no block compression, so eccodes can seek directly
to any grid point by index.

### Benchmarks (M4 Mac, 1 param, 51 members, 61 steps = 3,111 GRIB messages)

| Packing | Per message | Full meteogram | Size vs CCSDS |
|---|---|---|---|
| CCSDS (as published) | 5.7ms | 16.8s | 1.0x |
| `grid_second_order` | 4.5ms | 13.8s | 1.09x |
| `grid_simple` | 0.23ms | 970ms | 2.34x |

Second order barely helps — the decompression overhead is similar to CCSDS.
Simple packing is 17x faster end-to-end at 2.3x the storage cost. At 12 bits
per value (matching ECMWF's published precision), the values are identical.

### Storage budget

| | Per run (6 params) | Steady state (latest run) |
|---|---|---|
| CCSDS | 16 GB | 16 GB |
| Simple | 38 GB | 38 GB |

We keep only the latest run per model. No archival.

## Open-Meteo comparison

Open-Meteo solves the same problem at scale with a custom format (OM) that
transposes the data layout from `[time, lat, lon]` to `[lat, lon, time]`, so
a location's time series is contiguous. They achieve sub-millisecond point queries
and 5x smaller files than GRIB via lossy FastPFOR compression.

Their pipeline: cron → fetch ECMWF index → HTTP range download → GRIB decode →
unit conversion → write OM format. No polling; hardcoded cron times matching
ECMWF's known publication schedule. Single Swift binary serves API and runs
downloads.

We don't need that complexity for one user. Re-encoding to `grid_simple` gets
us sub-second queries with standard tooling.
