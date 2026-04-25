# API changes: run_id refactor

All endpoints now identify runs by `run_id` instead of `model` + `init_time`. A `run_id` is a human-readable string like `ifs_2026-04-21-06z` or `aifs_analysis` (for future analysis data).

## GET /api/runs

Response now includes `run_id`:

```json
[
  {"run_id": "aifs_2026-04-21-12z", "model": "aifs", "init_time": "2026-04-21T12:00:00"},
  {"run_id": "ifs_2026-04-21-06z", "model": "ifs", "init_time": "2026-04-21T06:00:00"}
]
```

## GET /api/traces

**Before:** `?model=aifs&init_time=2026-04-21T12:00:00&param=2t&lat=52.5&lon=13.5`
**After:** `?run=aifs_2026-04-21-12z&param=2t&lat=52.5&lon=13.5`

Multiple runs: `?run=aifs_2026-04-21-12z&run=ifs_2026-04-21-12z&param=2t&...`

Response traces now include `run_id` and `init_time` is `datetime | null`:

```json
{
  "param": "2t", "unit": "°C", "lat": 52.5, "lon": 13.5,
  "traces": [
    {
      "run_id": "aifs_2026-04-21-12z",
      "model": "aifs",
      "init_time": "2026-04-21T12:00:00",
      "member_type": "cf",
      "member": 0,
      "valid_times": ["2026-04-21T12:00:00", "2026-04-21T18:00:00"],
      "values": [12.3, 11.8]
    }
  ]
}
```

## GET /api/stream (SSE)

**Before:** `?model=aifs&model=ifs&init_time=2026-04-21T12:00:00&param=2t&...`
**After:** `?run=aifs_2026-04-21-12z&run=ifs_2026-04-21-12z&param=2t&...`

Optional: `&since=...&until=...` (unchanged)

### event: init

**Before:**
```json
{
  "lat": 52.5, "lon": 13.5,
  "params": {"2t": {"unit": "°C"}},
  "models": {
    "aifs": {
      "init_time": "2026-04-21T12:00:00",
      "valid_times": ["2026-04-21T12:00:00", ...],
      "member_types": ["cf", "fc", "pf"]
    }
  }
}
```

**After:**
```json
{
  "lat": 52.5, "lon": 13.5,
  "params": {"2t": {"unit": "°C"}},
  "runs": {
    "aifs_2026-04-21-12z": {
      "model": "aifs",
      "init_time": "2026-04-21T12:00:00",
      "valid_times": ["2026-04-21T12:00:00", ...],
      "member_types": ["cf", "fc", "pf"]
    }
  }
}
```

### event: step

**Before:**
```json
{"model": "aifs", "valid_time": "2026-04-21T18:00:00", "member_type": "pf", "param": "2t", "values": [12.3, 11.8]}
```

**After:**
```json
{"run_id": "aifs_2026-04-21-12z", "model": "aifs", "valid_time": "2026-04-21T18:00:00", "member_type": "pf", "param": "2t", "values": [12.3, 11.8]}
```

### event: done (unchanged)

## Frontend migration guide

1. **RunInfo type**: add `run_id: string` field
2. **State**: replace `initTime` with `runIds: string[]` or similar. The run_id is the primary selector, not model+init_time.
3. **URL construction**: stream URL uses `run=<run_id>` params instead of `model=` + `init_time=`
4. **SSE init handler**: read `payload.runs` (keyed by run_id) instead of `payload.models` (keyed by model). Store `model` and `init_time` as metadata per run.
5. **SSE step handler**: read `run_id` from event. Key traces as `${run_id}:${member_type}:${member}` instead of `${model}:${member_type}:${member}`.
6. **Trace type**: add `run_id: string`, `init_time` becomes `string | null`
7. **Anchor traces**: one per run_id, using that run's valid_times from the init event.
8. **Cache key**: should include the run_ids being streamed, not model+init_time.
9. **chart.tsx**: no changes needed — it groups by member_type and renders by time. The run_id distinction is handled in app.tsx's accumulator.
