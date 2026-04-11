import { useReducer, useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { Chart } from './chart.js'
import { PARAMS } from './types.js'
import type { RunInfo, ParamData } from './types.js'

const API = location.hostname === 'localhost' ? 'http://lancis.iscute.moe:8000/api' : '/api'
const LAT = 52.5257
const LON = 13.5697

interface Prev { model: string; initTime: string; data: ParamData | null }

interface State {
  runs: RunInfo[]
  model: string
  initTime: string
  param: string
  data: ParamData | null
  prev: Prev | null
  loading: boolean
  error: string | null
}

type Action =
  | { type: 'RUNS_LOADED'; runs: RunInfo[] }
  | { type: 'SELECT_MODEL'; model: string }
  | { type: 'SELECT_INIT_TIME'; initTime: string }
  | { type: 'SELECT_PARAM'; param: string }
  | { type: 'TOGGLE_PREV' }
  | { type: 'FETCH_START' }
  | { type: 'DATA_LOADED'; data: ParamData }
  | { type: 'ERROR'; error: string }

function latestForModel(runs: RunInfo[], model: string): string {
  const r = runs.find(r => r.model === model)
  return r ? r.init_time : ''
}

function reducer(state: State, action: Action): State {
  switch (action.type) {
    case 'RUNS_LOADED': {
      const models = [...new Set(action.runs.map(r => r.model))]
      const model = models.includes('aifs-ens') ? 'aifs-ens' : (models[0] ?? '')
      return {
        ...state,
        runs: action.runs,
        model,
        initTime: latestForModel(action.runs, model),
      }
    }
    case 'SELECT_MODEL':
      return {
        ...state,
        prev: { model: state.model, initTime: state.initTime, data: state.data },
        model: action.model,
        initTime: latestForModel(state.runs, action.model),
        data: null,
      }
    case 'SELECT_INIT_TIME':
      return {
        ...state,
        prev: { model: state.model, initTime: state.initTime, data: state.data },
        initTime: action.initTime,
        data: null,
      }
    case 'SELECT_PARAM':
      return { ...state, param: action.param, data: null, prev: null }
    case 'TOGGLE_PREV': {
      if (!state.prev) return state
      return {
        ...state,
        model: state.prev.model,
        initTime: state.prev.initTime,
        data: state.prev.data,
        prev: { model: state.model, initTime: state.initTime, data: state.data },
      }
    }
    case 'FETCH_START':
      return { ...state, loading: true, error: null }
    case 'DATA_LOADED':
      return { ...state, data: action.data, loading: false }
    case 'ERROR':
      return { ...state, loading: false, error: action.error }
  }
}

function formatTime(iso: string): string {
  return `${iso.slice(0, 10)} ${iso.slice(11, 13)}z`
}

function App() {
  const [state, dispatch] = useReducer(reducer, {
    runs: [], model: '', initTime: '', param: '2d',
    data: null, prev: null, loading: true, error: null,
  })

  useEffect(() => {
    fetch(`${API}/runs`)
      .then(r => r.json())
      .then((runs: RunInfo[]) => dispatch({ type: 'RUNS_LOADED', runs }))
      .catch(e => dispatch({ type: 'ERROR', error: String(e) }))
  }, [])

  useEffect(() => {
    if (!state.model || !state.initTime || !state.param) return
    if (state.data) return // already loaded (e.g. from toggle)
    dispatch({ type: 'FETCH_START' })

    const controller = new AbortController()
    const q = new URLSearchParams({
      model: state.model, init_time: state.initTime,
      param: state.param, lat: String(LAT), lon: String(LON),
    })
    fetch(`${API}/traces?${q}`, { signal: controller.signal })
      .then(r => r.json())
      .then((data: ParamData) => dispatch({ type: 'DATA_LOADED', data }))
      .catch(e => {
        if ((e as Error).name !== 'AbortError') dispatch({ type: 'ERROR', error: String(e) })
      })

    return () => controller.abort()
  }, [state.model, state.initTime, state.param])

  const models = [...new Set(state.runs.map(r => r.model))]
  const initTimes = state.runs.filter(r => r.model === state.model).map(r => r.init_time)
  const paramConfig = PARAMS.find(p => p.key === state.param)!
  const showToggle = state.prev &&
    (state.prev.model !== state.model || state.prev.initTime !== state.initTime)

  if (!state.runs.length && state.loading) {
    return <div className="loading">Loading...</div>
  }

  return (
    <div className="page">
      {state.error && <div className="error">{state.error}</div>}

      <main className="chart-area">
        {state.data ? (
          <Chart data={state.data} config={paramConfig} compareData={state.prev?.data ?? null} />
        ) : state.loading ? (
          <div className="loading">Loading {paramConfig.label}...</div>
        ) : null}
      </main>

      <footer className="controls">
        <select
          value={state.param}
          onChange={e => dispatch({ type: 'SELECT_PARAM', param: e.target.value })}
        >
          {PARAMS.map(p => <option key={p.key} value={p.key}>{p.label}</option>)}
        </select>
        <select
          value={state.model}
          onChange={e => dispatch({ type: 'SELECT_MODEL', model: e.target.value })}
        >
          {models.map(m => <option key={m} value={m}>{m}</option>)}
        </select>
        <select
          value={state.initTime}
          onChange={e => dispatch({ type: 'SELECT_INIT_TIME', initTime: e.target.value })}
        >
          {initTimes.map(t => <option key={t} value={t}>{formatTime(t)}</option>)}
        </select>
        {showToggle && (
          <button className="toggle-btn" onClick={() => dispatch({ type: 'TOGGLE_PREV' })}>
            {state.prev!.model} {formatTime(state.prev!.initTime)}
          </button>
        )}
      </footer>
    </div>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
