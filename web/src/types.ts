export interface RunInfo {
  model: string
  init_time: string
}

export interface Trace {
  model: string
  init_time: string
  member_type: string
  member: number
  steps: number[]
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
  chartType: 'line' | 'bar' | 'plume' | 'meteogram'
}

export interface ModelGroup {
  label: string
  apiModels: string[]
}

export const MODELS: ModelGroup[] = [
  { label: 'AIFS', apiModels: ['aifs-ens', 'aifs-single'] },
  { label: 'IFS', apiModels: ['ifs'] },
  { label: 'ICON-D2', apiModels: ['icon-d2'] },
]

export const MODEL_COLORS: Record<string, string> = {
  AIFS: '#2563eb',
  IFS: '#d97706',
  'ICON-D2': '#059669',
}

export const PARAMS: ParamConfig[] = [
  { key: 'meteogram', label: 'Meteogram', chartType: 'meteogram' },
  { key: '2t', label: '2m Temperature', chartType: 'plume' },
  { key: '2d', label: '2m Dewpoint', chartType: 'plume' },
  { key: '10u', label: '10m U-Wind', chartType: 'line' },
  { key: '10v', label: '10m V-Wind', chartType: 'line' },
  { key: 'tp', label: 'Total Precipitation', chartType: 'bar' },
  { key: 'tcc', label: 'Total Cloud Cover', chartType: 'line' },
]
