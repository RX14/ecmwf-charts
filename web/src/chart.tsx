import { useRef, useEffect } from 'react'
import * as echarts from 'echarts'
import SunCalc from 'suncalc3'
import type { ParamData, ParamConfig } from './types.js'

const MODEL_STYLE: Record<string, { label: string; color: string }> = {
  'aifs-ens':    { label: 'AIFS', color: '#2563eb' },
  'aifs-single': { label: 'AIFS', color: '#2563eb' },
  'ifs':         { label: 'IFS',  color: '#d97706' },
}

// Precomputed exp(-0.5*z*z) lookup table for z in [0, 4] at 0.01 resolution
const EXP_RES = 100  // entries per unit of z
const EXP_LUT = new Float32Array(401)
for (let i = 0; i <= 400; i++) { const z = i / EXP_RES; EXP_LUT[i] = Math.exp(-0.5 * z * z) }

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
        showSymbol: false, symbol: 'none', silent: true, z: 3,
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
  const t0 = performance.now()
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

  // Get actual grid pixel bounds and data range from ECharts
  const coordSys = (chart as unknown as { getModel(): { getComponent(t: string, i: number): { coordinateSystem: { getRect(): { x: number; y: number; width: number; height: number } } } } }).getModel().getComponent('grid', 0)?.coordinateSystem
  if (!coordSys) return
  const rect = coordSys.getRect()
  const gridX = Math.round(rect.x)
  const gridY = Math.round(rect.y)
  const gridW = Math.round(rect.width)
  const gridH = Math.round(rect.height)
  if (gridW <= 0 || gridH <= 0) return

  const [, yMax] = chart.convertFromPixel('grid', [gridX, gridY])
  const [, yMin] = chart.convertFromPixel('grid', [gridX + gridW, gridY + gridH])

  // Clip density to actual data time range
  const xMinData = times[0]
  const xMaxData = times[times.length - 1]
  const dataLeft = Math.round(chart.convertToPixel('grid', [xMinData, 0])[0])
  const dataRight = Math.round(chart.convertToPixel('grid', [xMaxData, 0])[0])
  const dataW = dataRight - dataLeft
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
  const nYBins = 300
  const nXSamples = Math.min(gridW, 400)
  const yScale = nYBins / (yMax - yMin)
  const columns: Float32Array[] = []
  let maxDensity = 0

  // Precompute all member values at all x-samples in one pass
  // matrix[xi * n + mi] = interpolated value for member mi at x-sample xi
  const matrix = new Float32Array(nXSamples * n)
  const stepIndices = new Int32Array(n)  // warm-start index per member

  for (let xi = 0; xi < nXSamples; xi++) {
    const dataTime = xMinData + (xi / (nXSamples - 1)) * (xMaxData - xMinData)
    const stepHours = (dataTime - initTime) / 3600_000
    const base = xi * n

    for (let mi = 0; mi < n; mi++) {
      const mt = memberTraces[mi]
      // Continue from previous index (x-samples are monotonic)
      let si = stepIndices[mi]
      while (si < mt.steps.length - 1 && mt.steps[si + 1] < stepHours) si++
      stepIndices[mi] = si

      if (si >= mt.steps.length - 1) {
        matrix[base + mi] = mt.values[mt.values.length - 1]
      } else if (mt.steps[si] >= stepHours) {
        matrix[base + mi] = mt.values[si]
      } else {
        const f = (stepHours - mt.steps[si]) / (mt.steps[si + 1] - mt.steps[si])
        matrix[base + mi] = mt.values[si] * (1 - f) + mt.values[si + 1] * f
      }
    }
  }

  // KDE loop over precomputed matrix
  for (let xi = 0; xi < nXSamples; xi++) {
    const base = xi * n

    // Silverman bandwidth from this column's values
    const sorted = Array.from(matrix.subarray(base, base + n)).sort((a, b) => a - b)
    const mean = sorted.reduce((a, b) => a + b, 0) / n
    const sigma = Math.sqrt(sorted.reduce((a, v) => a + (v - mean) ** 2, 0) / n)
    const iqr = sorted[Math.floor(0.75 * (n - 1))] - sorted[Math.floor(0.25 * (n - 1))]
    const h = Math.max(0.9 * Math.min(sigma, iqr / 1.34) * Math.pow(n, -0.2), 0.1)

    const col = new Float32Array(nYBins)
    const invH = 1 / h
    const reach = 4 * h * yScale
    for (let mi = 0; mi < n; mi++) {
      const v = matrix[base + mi]
      const center = (yMax - v) * yScale
      const lo = Math.max(Math.floor(center - reach), 0)
      const hi = Math.min(Math.ceil(center + reach), nYBins - 1)
      for (let py = lo; py <= hi; py++) {
        const y = yMax - (py / nYBins) * (yMax - yMin)
        const z = (y - v) * invH
        col[py] += EXP_LUT[Math.round(Math.abs(z) * EXP_RES)] ?? 0
      }
    }
    const norm = 1 / (n * h * 2.5066)
    for (let py = 0; py < nYBins; py++) col[py] *= norm
    const colMax = col.reduce((a, b) => Math.max(a, b), 0)
    if (colMax > maxDensity) maxDensity = colMax
    columns.push(col)
  }

  if (maxDensity === 0) return
  const t1 = performance.now()

  // Render to small ImageData, then scale up with drawImage
  const small = ctx.createImageData(nXSamples, nYBins)
  const buf = small.data
  const invMax = 1 / maxDensity

  for (let cx = 0; cx < nXSamples; cx++) {
    const col = columns[cx]
    for (let cy = 0; cy < nYBins; cy++) {
      const alpha = Math.min(Math.pow(col[cy] * invMax, 0.7) * 240, 255)
      const idx = (cy * nXSamples + cx) * 4
      buf[idx] = 70
      buf[idx + 1] = 120
      buf[idx + 2] = 220
      buf[idx + 3] = alpha
    }
  }

  // Write to offscreen canvas, then scale up to grid area
  const offscreen = new OffscreenCanvas(nXSamples, nYBins)
  const offCtx = offscreen.getContext('2d')!
  offCtx.putImageData(small, 0, 0)
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(offscreen, dataLeft, gridY, dataW, gridH)
  const t2 = performance.now()
  console.log(`KDE: compute=${(t1-t0).toFixed(0)}ms render=${(t2-t1).toFixed(0)}ms total=${(t2-t0).toFixed(0)}ms (${nXSamples}x${nYBins} grid, ${gridW}x${gridH} pixels)`)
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

    const setOptStart = performance.now()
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
        splitLine: { lineStyle: { color: isPlume ? 'rgba(0,0,0,0.06)' : '#eee' } },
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

    console.log(`setOption: ${(performance.now() - setOptStart).toFixed(0)}ms (${series.length} series)`)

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
