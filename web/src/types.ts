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

export interface ParamConfig {
  key: string
  label: string
  chartType: 'plume' | 'meteogram' | 'wind' | 'precip'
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
}

export const PARAMS: ParamConfig[] = [
  { key: 'meteogram', label: 'Meteogram', chartType: 'meteogram' },
  { key: '2t', label: '2m Temperature', chartType: 'plume' },
  { key: '2d', label: '2m Dewpoint', chartType: 'plume' },
  { key: 'wind', label: '10m Wind', chartType: 'wind' },
  { key: 'tp', label: 'Total Precipitation', chartType: 'precip' },
  { key: 'tcc', label: 'Total Cloud Cover', chartType: 'plume' },
]
