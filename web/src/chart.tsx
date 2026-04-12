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
  const pfTraces = data.traces.filter(t => t.member_type === 'pf' || t.member_type === 'ef')
  const boldTraces = data.traces.filter(t => t.member_type === 'cf' || t.member_type === 'fc')

  if (pfTraces.length > 1) {
    const initTime = new Date(pfTraces[0].init_time + 'Z').getTime()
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
    const p50 = steps.map(s => {
      const vals = byStep.get(s)!
      return percentiles(vals, [50])[0]
    })

    // Median line
    series.push({
      type: 'line', data: times.map((t, i) => [t, p50[i]]),
      lineStyle: { width: 1.5, color: 'rgba(70, 120, 220, 0.8)' },
      itemStyle: { color: 'rgba(70, 120, 220, 0.8)' },
      showSymbol: false, silent: true, z: 5,
    })

    // Faint spaghetti
    for (const trace of pfTraces) {
      const traceInit = new Date(trace.init_time + 'Z').getTime()
      series.push({
        type: 'line',
        data: trace.steps.map((s, i) => [traceInit + s * 3600_000, trace.values[i]]),
        lineStyle: { width: 0.5, color: 'rgba(70, 120, 220, 0.15)' },
        itemStyle: { color: 'rgba(70, 120, 220, 0)' },
        showSymbol: false, silent: true, z: 3,
      })
    }
  }

  // CF / FC lines
  for (const trace of boldTraces) {
    const isCF = trace.member_type === 'cf'
    const color = isCF ? 'rgba(29, 78, 216, 0.5)' : 'rgba(0, 0, 0, 0.35)'
    const traceInit = new Date(trace.init_time + 'Z').getTime()
    series.push({
      type: 'line',
      data: trace.steps.map((s, i) => [traceInit + s * 3600_000, trace.values[i]]),
      lineStyle: { width: 1.2, color },
      itemStyle: { color },
      showSymbol: false, z: 10,
    })
  }

  return series
}

function renderDensity(canvas: HTMLCanvasElement, chart: echarts.ECharts, data: ParamData) {
  const pfTraces = data.traces.filter(t => t.member_type === 'pf' || t.member_type === 'ef')
  if (pfTraces.length < 2) return

  const initTime = new Date(pfTraces[0].init_time + 'Z').getTime()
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

  // Get grid pixel bounds from ECharts
  const p1 = chart.convertToPixel('grid', [times[0], 0])
  const p2 = chart.convertToPixel('grid', [times[times.length - 1], 1])
  if (!p1 || !p2) return
  const pxPerUnit = Math.abs(p1[1] - p2[1])  // pixels per data unit

  // Get y-axis extent from the chart
  const opt = chart.getOption() as { yAxis: { min?: number; max?: number }[] }
  const yAxisOpt = opt.yAxis[0]
  // Compute data extent for y
  let yMin = Infinity, yMax = -Infinity
  for (const vals of byStep.values()) {
    for (const v of vals) {
      if (v < yMin) yMin = v
      if (v > yMax) yMax = v
    }
  }
  const yPad = (yMax - yMin) * 0.3
  yMin -= yPad; yMax += yPad
  if (yAxisOpt.min != null) yMin = yAxisOpt.min as number
  if (yAxisOpt.max != null) yMax = yAxisOpt.max as number

  const topLeft = chart.convertToPixel('grid', [times[0], yMax])
  const bottomRight = chart.convertToPixel('grid', [times[times.length - 1], yMin])
  if (!topLeft || !bottomRight) return

  const gridX = Math.round(topLeft[0])
  const gridY = Math.round(topLeft[1])
  const gridW = Math.round(bottomRight[0] - topLeft[0])
  const gridH = Math.round(bottomRight[1] - topLeft[1])
  if (gridW <= 0 || gridH <= 0) return

  // Set canvas size
  canvas.width = canvas.offsetWidth
  canvas.height = canvas.offsetHeight
  const ctx = canvas.getContext('2d')!
  ctx.clearRect(0, 0, canvas.width, canvas.height)

  // Build per-member step→value maps for interpolation
  const memberTraces: { steps: number[]; values: number[] }[] = []
  for (const t of pfTraces) {
    memberTraces.push({ steps: t.steps, values: t.values })
  }
  const n = memberTraces.length

  // Compute KDE at each pixel column by interpolating member values
  const nYBins = gridH
  const nXSamples = Math.min(gridW, 400)  // subsample x for performance
  const columns: Float32Array[] = []
  let maxDensity = 0

  for (let xi = 0; xi < nXSamples; xi++) {
    const dataTime = times[0] + (xi / (nXSamples - 1)) * (times[times.length - 1] - times[0])
    const stepHours = (dataTime - initTime) / 3600_000

    // Interpolate each member's value at this time
    const vals: number[] = []
    for (const mt of memberTraces) {
      let si = 0
      while (si < mt.steps.length - 1 && mt.steps[si + 1] < stepHours) si++
      if (si >= mt.steps.length - 1) {
        vals.push(mt.values[mt.values.length - 1])
      } else if (mt.steps[si] >= stepHours) {
        vals.push(mt.values[si])
      } else {
        const f = (stepHours - mt.steps[si]) / (mt.steps[si + 1] - mt.steps[si])
        vals.push(mt.values[si] * (1 - f) + mt.values[si + 1] * f)
      }
    }

    // Silverman bandwidth from interpolated values
    const sorted = [...vals].sort((a, b) => a - b)
    const mean = vals.reduce((a, b) => a + b, 0) / n
    const sigma = Math.sqrt(vals.reduce((a, v) => a + (v - mean) ** 2, 0) / n)
    const iqr = sorted[Math.floor(0.75 * (n - 1))] - sorted[Math.floor(0.25 * (n - 1))]
    const h = Math.max(0.9 * Math.min(sigma, iqr / 1.34) * Math.pow(n, -0.2), 0.1)

    const col = new Float32Array(nYBins)
    for (let py = 0; py < nYBins; py++) {
      const y = yMax - (py / nYBins) * (yMax - yMin)
      let sum = 0
      for (const v of vals) {
        const z = (y - v) / h
        if (z > -4 && z < 4) sum += Math.exp(-0.5 * z * z)
      }
      col[py] = sum / (n * h * 2.5066)
    }
    const colMax = col.reduce((a, b) => Math.max(a, b), 0)
    if (colMax > maxDensity) maxDensity = colMax
    columns.push(col)
  }

  if (maxDensity === 0) return

  // Render to ImageData, scaling x from subsampled columns
  const imageData = ctx.createImageData(gridW, gridH)
  const buf = imageData.data

  for (let px = 0; px < gridW; px++) {
    const ci = (px / gridW) * (nXSamples - 1)
    const c0 = Math.min(Math.floor(ci), nXSamples - 2)
    const cf = ci - c0

    for (let py = 0; py < gridH; py++) {
      const d = columns[c0][py] * (1 - cf) + columns[c0 + 1][py] * cf
      const alpha = Math.min(Math.pow(d / maxDensity, 0.7) * 240, 255)
      const idx = (py * gridW + px) * 4
      buf[idx] = 70
      buf[idx + 1] = 120
      buf[idx + 2] = 220
      buf[idx + 3] = alpha
    }
  }

  ctx.putImageData(imageData, gridX, gridY)
}

export function Chart({ data, config, compareData }: {
  data: ParamData; config: ParamConfig; compareData: ParamData | null
}) {
  const containerRef = useRef<HTMLDivElement>(null)
  const densityRef = useRef<HTMLCanvasElement>(null)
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

    // Render KDE density on the overlay canvas for plume mode
    if (isPlume && densityRef.current) {
      renderDensity(densityRef.current, chartRef.current, data)
    } else if (densityRef.current) {
      const dCtx = densityRef.current.getContext('2d')
      if (dCtx) { densityRef.current.width = 0; densityRef.current.height = 0 }
    }
  }, [data, config, compareData])

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative' }}>
      <canvas ref={densityRef} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', pointerEvents: 'none' }} />
      <div ref={containerRef} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%' }} />
    </div>
  )
}
