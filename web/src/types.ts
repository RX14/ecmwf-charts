export interface RunInfo {
  run_id: string
  model: string
  init_time: string | null
}

export interface Trace {
  run_id: string
  model: string
  init_time: string | null
  member_type: string
  member: number
  times: number[]   // epoch ms, parsed from valid_time ISO strings
  values: number[]
}

export interface ParamData {
  param: string
  unit: string
  lat: number
  lon: number
  traces: Trace[]
}

// Chart composition: each tab is a centerpiece + an ordered list of
// strips rendered below. The chart code dispatches on these tagged
// unions rather than on a chartType enum, so new tabs are config-only.

export type Centerpiece =
  | { kind: 'filled-plume'; top: string; bot: string }   // t/Td meteogram-style
  | { kind: 'plume'; param: string }                      // single-param ensemble plume
  | { kind: 'precip'; param: string }                     // accumulated/rate variants

export type ScalarRamp = 'temp' | 'precip' | 'cloud' | 'wind' | 'wind-pl' | 'moisture'

export type Strip =
  | { kind: 'scalar'; param: string; ramp: ScalarRamp }
  | { kind: 'wind-rose'; u: string; v: string }

export interface ParamConfig {
  key: string
  label: string
  centerpiece: Centerpiece
  strips: Strip[]
}

export interface ModelGroup {
  label: string
  apiModels: string[]
}

export const MODELS: ModelGroup[] = [
  { label: 'AIFS', apiModels: ['aifs'] },
  { label: 'IFS', apiModels: ['ifs'] },
  { label: 'ICON', apiModels: ['icon'] },
  { label: 'ICON-EU', apiModels: ['icon-eu'] },
  { label: 'ICON-D2', apiModels: ['icon-d2'] },
  { label: 'ICON-D2-RUC', apiModels: ['icon-d2-ruc'] },
  { label: 'ARPEGE-EU', apiModels: ['arpege-eurat01'] },
  { label: 'AROME', apiModels: ['arome-france'] },
  { label: 'GEM', apiModels: ['gem'] },
  { label: 'UKMO', apiModels: ['ukmo-global'] },
]

export type PrecipMode = 'rate' | 'accumulated'
export type WindUnit = 'm/s' | 'km/h' | 'kt' | 'mph'
export const WIND_UNITS: { key: WindUnit; label: string; factor: number }[] = [
  { key: 'm/s',  label: 'm/s',  factor: 1 },
  { key: 'km/h', label: 'km/h', factor: 3.6 },
  { key: 'kt',   label: 'kt',   factor: 1.94384 },
  { key: 'mph',  label: 'mph',  factor: 2.23694 },
]

export const MODEL_COLORS: Record<string, string> = {
  AIFS: '#2563eb',
  IFS: '#d97706',
  ICON: '#0891b2',          // cyan
  'ICON-EU': '#65a30d',     // lime/olive — green family with ICON-D2 but distinct
  'ICON-D2': '#059669',
  'ICON-D2-RUC': '#7c3aed',
  'ARPEGE-EU': '#a14d65',   // dusty rose — same family as AROME but muted
  AROME: '#e11d48',
  GEM: '#b91c1c',           // deep red — maple-leaf nod, distinct from the AROME/ARPEGE rose family
  UKMO: '#c026d3',          // fuchsia — the open gap between RUC violet and the rose-reds
}

export const PARAMS: ParamConfig[] = [
  {
    key: 'meteogram', label: 'Meteogram',
    centerpiece: { kind: 'filled-plume', top: '2t', bot: '2d' },
    strips: [
      { kind: 'scalar', param: '10si', ramp: 'wind' },
      { kind: 'scalar', param: 'tp',   ramp: 'precip' },
      { kind: 'scalar', param: 'tcc',  ramp: 'cloud' },
    ],
  },
  { key: '2t',  label: '2m Temperature', centerpiece: { kind: 'plume', param: '2t' },  strips: [] },
  { key: '2d',  label: '2m Dewpoint',    centerpiece: { kind: 'plume', param: '2d' },  strips: [] },
  {
    key: 'wind', label: '10m Wind',
    centerpiece: { kind: 'plume', param: '10si' },
    strips: [{ kind: 'wind-rose', u: '10u', v: '10v' }],
  },
  { key: 'tp',  label: 'Total Precipitation', centerpiece: { kind: 'precip', param: 'tp' }, strips: [] },
  { key: 'tcc', label: 'Total Cloud Cover',   centerpiece: { kind: 'plume', param: 'tcc' }, strips: [] },
  {
    key: 'synoptic', label: '850 hPa',
    centerpiece: { kind: 'filled-plume', top: 't@850hPa', bot: 'dpt@850hPa' },
    strips: [
      { kind: 'scalar', param: 'ws@850hPa', ramp: 'wind-pl' },
      { kind: 'wind-rose', u: 'u@850hPa', v: 'v@850hPa' },
      // Column moisture: tcwv is IFS-only; AIFS publishes tcw (vapour
      // + condensate, ~percent looser). Strip alternatives across the
      // two land in a follow-up; for now this shows for IFS only.
      { kind: 'scalar', param: 'tcwv', ramp: 'moisture' },
    ],
  },
]

export function hasWindData(config: ParamConfig): boolean {
  // The wind unit selector only changes the centerpiece's display
  // unit. Strips have their own internal km/h scale and don't react
  // to the selector — so a chart that only has wind in a strip
  // shouldn't surface the selector at all.
  return config.centerpiece.kind === 'plume' && isWindSpeedParam(config.centerpiece.param)
}

function isWindSpeedParam(p: string): boolean {
  // Surface ``10si`` and pressure-level ``ws@<L>hPa`` are the canonical
  // wind-speed codes; both display in m/s and want the unit selector.
  return p === '10si' || /^ws@\d+hPa$/.test(p)
}

export function paramsToFetch(config: ParamConfig): string[] {
  const params = new Set<string>()
  switch (config.centerpiece.kind) {
    case 'filled-plume':
      params.add(config.centerpiece.top)
      params.add(config.centerpiece.bot)
      break
    case 'plume':
    case 'precip':
      params.add(config.centerpiece.param)
      break
  }
  for (const strip of config.strips) {
    if (strip.kind === 'scalar') {
      params.add(strip.param)
    } else if (strip.kind === 'wind-rose') {
      params.add(strip.u)
      params.add(strip.v)
    }
  }
  return [...params]
}
