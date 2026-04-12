import { useRef, useEffect } from 'react'
import * as echarts from 'echarts'
import SunCalc from 'suncalc3'
import type { ParamData, ParamConfig } from './types.js'

const MODEL_STYLE: Record<string, { label: string; color: string }> = {
  'aifs-ens':    { label: 'AIFS', color: '#2563eb' },
  'aifs-single': { label: 'AIFS', color: '#2563eb' },
  'ifs':         { label: 'IFS',  color: '#d97706' },
}

const LAT = 52.5257
const LON = 13.5697

function deaccumulate(values: number[]): number[] {
  return values.map((v, i) => i === 0 ? v : Math.max(0, v - values[i - 1]))
}

function computeRanges(datasets: ParamData[], isBar: boolean) {
  let yMin = Infinity, yMax = -Infinity, xMin = Infinity, xMax = -Infinity
  for (const d of datasets) {
    if (!d.traces.length) continue
    const init = new Date(d.traces[0].init_time + 'Z').getTime()
    for (const t of d.traces) {
      const vals = isBar ? deaccumulate(t.values) : t.values
      for (let i = 0; i < t.steps.length; i++) {
        const x = init + t.steps[i] * 3600_000
        if (x < xMin) xMin = x
        if (x > xMax) xMax = x
        if (vals[i] < yMin) yMin = vals[i]
        if (vals[i] > yMax) yMax = vals[i]
      }
    }
  }
  // Round to nice intervals
  const yRange = yMax - yMin || 1
  const step = Math.pow(10, Math.floor(Math.log10(yRange))) / 2
  return {
    xMin, xMax,
    yMin: Math.floor(yMin / step) * step,
    yMax: Math.ceil(yMax / step) * step,
  }
}

function nightBands(xMin: number, xMax: number): [number, number][] {
  const bands: [number, number][] = []
  const d = new Date(xMin)
  d.setUTCHours(12, 0, 0, 0)
  d.setUTCDate(d.getUTCDate() - 1) // start day before to catch initial night

  while (d.getTime() < xMax) {
    const times = SunCalc.getSunTimes(d, LAT, LON)
    const sunset = times.sunsetEnd.value.getTime()
    // Next day's sunrise
    const next = new Date(d)
    next.setUTCDate(next.getUTCDate() + 1)
    const nextTimes = SunCalc.getSunTimes(next, LAT, LON)
    const sunrise = nextTimes.sunriseStart.value.getTime()

    if (sunrise > xMin && sunset < xMax) {
      bands.push([Math.max(sunset, xMin), Math.min(sunrise, xMax)])
    }
    d.setUTCDate(d.getUTCDate() + 1)
  }
  return bands
}

function percentiles(values: number[], ps: number[]): number[] {
  const sorted = [...values].sort((a, b) => a - b)
  return ps.map(p => {
    const i = (p / 100) * (sorted.length - 1)
    const lo = Math.floor(i), hi = Math.ceil(i)
    return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo)
  })
}

function buildPlumeSeries(data: ParamData): echarts.SeriesOption[] {
  const series: echarts.SeriesOption[] = []

  // Group PF/EF traces by step → collect values for percentile computation
  // Bold traces (CF, FC) rendered as lines on top
  const pfTraces = data.traces.filter(t => t.member_type === 'pf' || t.member_type === 'ef')
  const boldTraces = data.traces.filter(t => t.member_type === 'cf' || t.member_type === 'fc')

  if (pfTraces.length > 1) {
    const initTime = new Date(pfTraces[0].init_time + 'Z').getTime()

    // Group values by step across all traces
    const byStep = new Map<number, number[]>()
    for (const t of pfTraces) {
      for (let i = 0; i < t.steps.length; i++) {
        const s = t.steps[i]
        if (!byStep.has(s)) byStep.set(s, [])
        byStep.get(s)!.push(t.values[i])
      }
    }
    const steps = [...byStep.keys()].sort((a, b) => a - b)
    const times = steps.map(s => initTime + s * 3600_000)

    // Compute percentiles at each step
    const p10: number[] = [], p25: number[] = [], p50: number[] = []
    const p75: number[] = [], p90: number[] = []
    for (const s of steps) {
      const vals = byStep.get(s)!
      const [a, b, c, d, e] = percentiles(vals, [10, 25, 50, 75, 90])
      p10.push(a); p25.push(b); p50.push(c); p75.push(d); p90.push(e)
    }

    // Band as custom polygon series — avoids ECharts stacking bugs near zero
    function bandSeries(lower: number[], upper: number[], color: string, z: number): echarts.SeriesOption {
      return {
        type: 'custom',
        renderItem: (params: { dataIndex: number }, api: { coord: (v: number[]) => number[] }) => {
          if (params.dataIndex > 0) return
          const points: number[][] = []
          for (let i = 0; i < times.length; i++) points.push(api.coord([times[i], upper[i]]))
          for (let i = times.length - 1; i >= 0; i--) points.push(api.coord([times[i], lower[i]]))
          return { type: 'polygon', shape: { points }, style: { fill: color } }
        },
        data: times.map(t => [t]),
        z, silent: true,
      } as echarts.SeriesOption
    }

    series.push(bandSeries(p10, p90, 'rgba(70, 120, 220, 0.2)', 1))
    series.push(bandSeries(p25, p75, 'rgba(70, 120, 220, 0.3)', 2))

    // Median line
    series.push({
      type: 'line', data: times.map((t, i) => [t, p50[i]]),
      lineStyle: { width: 1.5, color: 'rgba(70, 120, 220, 0.8)' },
      itemStyle: { color: 'rgba(70, 120, 220, 0.8)' },
      showSymbol: false, silent: true, z: 5,
    })

    // Spaghetti on top of plume
    for (const trace of pfTraces) {
      const traceInit = new Date(trace.init_time + 'Z').getTime()
      series.push({
        type: 'line',
        data: trace.steps.map((s, i) => [traceInit + s * 3600_000, trace.values[i]]),
        lineStyle: { width: 0.7, color: 'rgba(70, 120, 220, 0.3)' },
        itemStyle: { color: 'rgba(70, 120, 220, 0.3)' },
        showSymbol: false, silent: true, z: 3,
      })
    }
  }

  // CF / FC lines: CF = dark blue (most probable member), FC = black (deterministic)
  for (const trace of boldTraces) {
    const isCF = trace.member_type === 'cf'
    const color = isCF ? 'rgba(29, 78, 216, 0.5)' : 'rgba(0, 0, 0, 0.35)'
    const width = 1.2
    const traceInit = new Date(trace.init_time + 'Z').getTime()
    series.push({
      type: 'line',
      data: trace.steps.map((s, i) => [traceInit + s * 3600_000, trace.values[i]]),
      lineStyle: { width, color },
      itemStyle: { color },
      showSymbol: false, z: 10,
    })
  }

  return series
}

export function Chart({ data, config, compareData }: {
  data: ParamData; config: ParamConfig; compareData: ParamData | null
}) {
  const containerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<echarts.ECharts | null>(null)

  useEffect(() => {
    if (!containerRef.current) return
    const chart = echarts.init(containerRef.current)
    chart.group = 'ecmwf'
    chartRef.current = chart

    const onResize = () => chart.resize()
    window.addEventListener('resize', onResize)
    return () => {
      window.removeEventListener('resize', onResize)
      chart.dispose()
    }
  }, [])

  useEffect(() => {
    if (!chartRef.current || !data.traces.length) return

    const isBar = config.chartType === 'bar'
    const isPlume = config.chartType === 'plume'
    const lock = compareData?.traces.length

    const range = lock
      ? computeRanges([data, compareData!], isBar)
      : null

    // Compute x extent for night bands
    let xMin = Infinity, xMax = -Infinity
    for (const t of data.traces) {
      const tInit = new Date(t.init_time + 'Z').getTime()
      for (const s of t.steps) {
        const x = tInit + s * 3600_000
        if (x < xMin) xMin = x
        if (x > xMax) xMax = x
      }
    }
    const nights = nightBands(range?.xMin ?? xMin, range?.xMax ?? xMax)

    const series: echarts.SeriesOption[] = isPlume
      ? buildPlumeSeries(data)
      : data.traces.map(trace => {
      const isBold = trace.member_type === 'cf' || trace.member_type === 'fc'
      const isSingle = trace.model === 'aifs-single'
      const vals = isBar ? deaccumulate(trace.values) : trace.values
      const traceInit = new Date(trace.init_time + 'Z').getTime()
      const points = trace.steps.map((s, i) => [traceInit + s * 3600_000, vals[i]])

      // Colors: CF = dark blue, FC = black, PF/EF = light blue
      const isCF = trace.member_type === 'cf'
      const boldColor = isCF ? 'rgba(29, 78, 216, 0.5)' : 'rgba(0, 0, 0, 0.35)'
      const thinColor = 'rgba(70, 120, 220, 0.37)'

      if (isBar && isBold) {
        return {
          type: 'bar' as const,
          data: points,
          itemStyle: { color: isCF ? 'rgba(29, 78, 216, 0.6)' : 'rgba(0, 0, 0, 0.4)' },
          barWidth: '60%',
          z: 5,
        }
      }

      return {
        type: 'line' as const,
        data: points,
        lineStyle: {
          width: isBold ? 2.5 : 0.8,
          color: isBold ? boldColor : thinColor,
        },
        itemStyle: { color: isBold ? boldColor : thinColor },
        showSymbol: false,
        z: isBold ? 10 : 1,
        silent: !isBold,
      }
    })

    // Invisible series for night shading
    if (nights.length) {
      series.push({
        type: 'line',
        data: [],
        markArea: {
          silent: true,
          itemStyle: { color: 'rgba(0, 0, 50, 0.05)' },
          data: nights.map(([a, b]) => [{ xAxis: a }, { xAxis: b }]),
        },
      } as echarts.SeriesOption)
    }

    const models = [...new Set(data.traces.map(t => t.model))]
    const ms = MODEL_STYLE[models[0]] ?? { label: models[0], color: '#888' }

    chartRef.current.setOption({
      animation: false,
      useUTC: false,
      backgroundColor: 'transparent',
      graphic: {
        type: 'text',
        right: 20,
        top: 8,
        style: {
          text: ms.label,
          fontSize: 28,
          fontWeight: 'bold',
          fill: ms.color,
          opacity: 0.8,
        },
      },
      grid: { left: 10, right: 20, top: 10, bottom: 30, containLabel: true },
      xAxis: {
        type: 'time',
        min: range?.xMin,
        max: range?.xMax,
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value',
        name: data.unit,
        nameLocation: 'middle',
        nameGap: 40,
        min: range?.yMin,
        max: range?.yMax,
        splitLine: { lineStyle: { color: '#eee' } },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'line' },
        formatter: (params: unknown) => {
          const ps = params as { value: [number, number] }[]
          if (!ps?.length) return ''
          const t = new Date(ps[0].value[0])
          const time = t.toLocaleDateString('en-GB', {
            weekday: 'short', day: 'numeric', month: 'short',
            hour: '2-digit', minute: '2-digit', hour12: false,
          })
          const vals = ps.map(p => p.value[1]).filter(v => v != null)
          const min = Math.min(...vals)
          const max = Math.max(...vals)
          const unit = data.unit || ''
          if (vals.length === 1) return `${time}<br/><b>${vals[0].toFixed(1)}${unit}</b>`
          return `${time}<br/><b>${min.toFixed(1)} – ${max.toFixed(1)}${unit}</b>`
        },
      },
      series,
    }, true)
  }, [data, config, compareData])

  return <div ref={containerRef} style={{ width: '100%', height: '100%' }} />
}
