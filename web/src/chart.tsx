import { useRef, useEffect } from 'react'
import * as echarts from 'echarts'
import SunCalc from 'suncalc3'
import type { ParamData, ParamConfig, Trace } from './types.js'

const MODEL_STYLE: Record<string, { label: string; color: string }> = {
  'aifs-ens':    { label: 'AIFS', color: '#2563eb' },
  'aifs-single': { label: 'AIFS', color: '#2563eb' },
  'ifs':         { label: 'IFS',  color: '#d97706' },
}

// Precomputed exp(-0.5*z*z) lookup table for z in [0, 4] at 0.01 resolution
const EXP_RES = 100  // entries per unit of z
const EXP_LUT = new Float32Array(401)
for (let i = 0; i <= 400; i++) { const z = i / EXP_RES; EXP_LUT[i] = Math.exp(-0.5 * z * z) }

// Plasma colormap — 256-entry RGB lookup, interpolated from 11 matplotlib control points
const PLASMA_CTRL: [number, number, number][] = [
  [13, 8, 135], [62, 4, 156], [99, 0, 167], [137, 3, 165], [170, 31, 156],
  [199, 55, 139], [223, 84, 115], [242, 117, 93], [252, 155, 65], [254, 201, 42], [240, 249, 33],
]
const PLASMA = new Uint8ClampedArray(256 * 3)
for (let i = 0; i < 256; i++) {
  const x = (i / 255) * (PLASMA_CTRL.length - 1)
  const lo = Math.floor(x), hi = Math.min(Math.ceil(x), PLASMA_CTRL.length - 1)
  const f = x - lo
  PLASMA[i * 3]     = PLASMA_CTRL[lo][0] * (1 - f) + PLASMA_CTRL[hi][0] * f
  PLASMA[i * 3 + 1] = PLASMA_CTRL[lo][1] * (1 - f) + PLASMA_CTRL[hi][1] * f
  PLASMA[i * 3 + 2] = PLASMA_CTRL[lo][2] * (1 - f) + PLASMA_CTRL[hi][2] * f
}

// Density → color/alpha: alpha ramps fast (gamma 0.5), hue ramps slow (gamma 1.5)
// so edges are visibly cool, body stays cool-to-mid, peak gets the full warm shift.
const ALPHA_GAMMA = 0.5
const HUE_GAMMA = 1.0

const LAT = 52.5257
const LON = 13.5697

function deaccumulate(values: number[]): number[] {
  return values.map((v, i) => i === 0 ? v : Math.max(0, v - values[i - 1]))
}

function invisibleSeries(data: ParamData, isBar: boolean): echarts.SeriesOption[] {
  return data.traces.map(t => {
    const initMs = new Date(t.init_time + 'Z').getTime()
    const vals = isBar ? deaccumulate(t.values) : t.values
    return {
      type: 'line' as const,
      data: t.steps.map((s, i) => [initMs + s * 3600_000, vals[i]]),
      lineStyle: { width: 0, color: 'transparent' },
      itemStyle: { color: 'transparent' },
      showSymbol: false, silent: true, symbol: 'none',
    }
  })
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

function ensembleStats(traces: Trace[], axisTime: number): { p10: number; p50: number; p90: number } | null {
  const pfTraces = traces.filter(t => t.member_type === 'pf' || t.member_type === 'ef')
  if (pfTraces.length < 2) return null
  const initTime = new Date(pfTraces[0].init_time + 'Z').getTime()
  const stepHours = (axisTime - initTime) / 3600_000
  const values: number[] = []
  for (const t of pfTraces) {
    let best = 0, bestDiff = Math.abs(t.steps[0] - stepHours)
    for (let i = 1; i < t.steps.length; i++) {
      const diff = Math.abs(t.steps[i] - stepHours)
      if (diff < bestDiff) { best = i; bestDiff = diff }
    }
    values.push(t.values[best])
  }
  const [p10, p50, p90] = percentiles(values, [10, 50, 90])
  return { p10, p50, p90 }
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
      const d = col[cy] * invMax
      if (d === 0) continue
      const alpha = Math.min(Math.pow(d, ALPHA_GAMMA) * 255, 255)
      const huePos = Math.min(Math.floor(Math.pow(d, HUE_GAMMA) * 255), 255)
      const cOff = huePos * 3
      const idx = (cy * nXSamples + cx) * 4
      buf[idx]     = PLASMA[cOff]
      buf[idx + 1] = PLASMA[cOff + 1]
      buf[idx + 2] = PLASMA[cOff + 2]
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

function buildMeteogramSeries(
  allData: Record<string, ParamData>,
  compareAllData: Record<string, ParamData> | null,
): echarts.SeriesOption[] {
  const datasets = [...Object.values(allData)]
  if (compareAllData) datasets.push(...Object.values(compareAllData))
  return datasets.flatMap(d => invisibleSeries(d, false))
}

function renderMeteogram(canvas: HTMLCanvasElement, chart: echarts.ECharts, allData: Record<string, ParamData>) {
  const t0 = performance.now()
  const tempData = allData['2t']
  const dewData = allData['2d']
  if (!tempData || !dewData) return

  // Match traces by (model, member_type, member)
  const dewMap = new Map<string, Trace>()
  for (const t of dewData.traces) {
    dewMap.set(`${t.model}:${t.member_type}:${t.member}`, t)
  }

  const pairs: { temp: Trace; dew: Trace; weight: number }[] = []
  for (const t of tempData.traces) {
    const key = `${t.model}:${t.member_type}:${t.member}`
    const d = dewMap.get(key)
    if (!d) continue
    const isCF = t.member_type === 'cf'
    const isFC = t.member_type === 'fc'
    // CF gets 1.5x weight, FC gets 1x, PF gets 1x
    pairs.push({ temp: t, dew: d, weight: isCF ? 1.5 : isFC ? 1.0 : 1.0 })
  }

  const pfCount = pairs.filter(p => p.temp.member_type === 'pf' || p.temp.member_type === 'ef').length
  if (pfCount === 0) return

  // Get grid bounds from ECharts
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

  // Determine x range from data
  const initTime = new Date(pairs[0].temp.init_time + 'Z').getTime()
  const allSteps = pairs[0].temp.steps
  const xMinData = initTime + allSteps[0] * 3600_000
  const xMaxData = initTime + allSteps[allSteps.length - 1] * 3600_000
  const dataLeft = Math.round(chart.convertToPixel('grid', [xMinData, 0])[0])
  const dataRight = Math.round(chart.convertToPixel('grid', [xMaxData, 0])[0])
  const dataW = dataRight - dataLeft

  // Additive accumulation buffer at native canvas resolution
  const nX = dataW
  const nY = gridH
  const buf = new Float32Array(nX * nY)

  for (const { temp, dew, weight } of pairs) {
    const tInit = new Date(temp.init_time + 'Z').getTime()
    const contribution = weight / pfCount

    // Warm-start step indices
    let si = 0

    for (let xi = 0; xi < nX; xi++) {
      const dataTime = xMinData + (xi / (nX - 1)) * (xMaxData - xMinData)
      const stepHours = (dataTime - tInit) / 3600_000

      // Find surrounding step
      while (si < temp.steps.length - 1 && temp.steps[si + 1] < stepHours) si++

      let tempVal: number, dewVal: number
      if (si >= temp.steps.length - 1) {
        tempVal = temp.values[temp.values.length - 1]
        dewVal = dew.values[dew.values.length - 1]
      } else if (temp.steps[si] >= stepHours) {
        tempVal = temp.values[si]
        dewVal = dew.values[si]
      } else {
        const f = (stepHours - temp.steps[si]) / (temp.steps[si + 1] - temp.steps[si])
        tempVal = temp.values[si] * (1 - f) + temp.values[si + 1] * f
        dewVal = dew.values[si] * (1 - f) + dew.values[si + 1] * f
      }

      // Map to y-bins and fill
      const yTop = Math.max(Math.floor((yMax - tempVal) / (yMax - yMin) * nY), 0)
      const yBot = Math.min(Math.ceil((yMax - dewVal) / (yMax - yMin) * nY), nY - 1)
      for (let yi = yTop; yi <= yBot; yi++) {
        buf[yi * nX + xi] += contribution
      }
    }
    // Reset step index for next member
    si = 0
  }

  // Render directly at canvas resolution — no scaling, no smoothing
  canvas.width = canvas.offsetWidth
  canvas.height = canvas.offsetHeight
  const ctx = canvas.getContext('2d')!
  ctx.clearRect(0, 0, canvas.width, canvas.height)

  const img = ctx.createImageData(nX, nY)
  const pixels = img.data

  for (let i = 0; i < nX * nY; i++) {
    const d = buf[i]
    if (d === 0) continue
    const idx = i * 4
    const huePos = Math.min(Math.floor(Math.pow(d, HUE_GAMMA) * 255), 255)
    const cOff = huePos * 3
    pixels[idx]     = PLASMA[cOff]
    pixels[idx + 1] = PLASMA[cOff + 1]
    pixels[idx + 2] = PLASMA[cOff + 2]
    pixels[idx + 3] = Math.min(Math.round(Math.pow(d, ALPHA_GAMMA) * 255), 255)
  }

  ctx.putImageData(img, dataLeft, gridY)

  const t1 = performance.now()
  console.log(`Meteogram: ${(t1 - t0).toFixed(0)}ms (${nX}x${nY} pixels)`)
}

export function Chart({ data, allData, config, compareData, compareAllData }: {
  data: ParamData; allData: Record<string, ParamData>; config: ParamConfig
  compareData: ParamData | null; compareAllData: Record<string, ParamData> | null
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
    const isMeteogram = config.chartType === 'meteogram'

    // Compute x extent for night bands
    let xMin = Infinity, xMax = -Infinity
    const traceSets = [data.traces]
    if (compareData) traceSets.push(compareData.traces)
    for (const traces of traceSets) {
      for (const t of traces) {
        const tInit = new Date(t.init_time + 'Z').getTime()
        for (const s of t.steps) {
          const x = tInit + s * 3600_000
          if (x < xMin) xMin = x
          if (x > xMax) xMax = x
        }
      }
    }
    const nights = nightBands(xMin, xMax)

    const series: echarts.SeriesOption[] = isMeteogram
      ? buildMeteogramSeries(allData, compareAllData)
      : isPlume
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

    // Invisible compare series for axis scaling when toggling
    if (compareData && !isMeteogram) {
      series.push(...invisibleSeries(compareData, isBar))
    }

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
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value',
        name: data.unit,
        nameLocation: 'middle',
        nameGap: 40,
        splitLine: { lineStyle: { color: (isPlume || isMeteogram) ? 'rgba(0,0,0,0.06)' : '#eee' } },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'line' },
        position: () => {
          const cs = (chartRef.current as unknown as { getModel(): { getComponent(t: string, i: number): { coordinateSystem: { getRect(): { x: number; y: number } } } } } | null)?.getModel().getComponent('grid', 0)?.coordinateSystem
          const r = cs?.getRect()
          return r ? [r.x + 8, r.y + 8] : [10, 10]
        },
        backgroundColor: 'rgba(255,255,255,0.95)',
        borderColor: '#ddd',
        textStyle: { fontSize: 12 },
        formatter: (params: unknown) => {
          const ps = params as { axisValue: number; value: [number, number] }[]
          if (!ps?.length) return ''
          const axisTime = ps[0].axisValue
          const time = new Date(axisTime).toLocaleDateString('en-GB', {
            weekday: 'short', day: 'numeric', month: 'short',
            hour: '2-digit', minute: '2-digit', hour12: false,
          })

          const fmt = (s: { p10: number; p50: number; p90: number }, unit: string) =>
            `<b>${s.p50.toFixed(1)}</b> (${s.p10.toFixed(1)} – ${s.p90.toFixed(1)})${unit}`

          if (isMeteogram) {
            const tStats = ensembleStats(allData['2t'].traces, axisTime)
            const dStats = allData['2d'] ? ensembleStats(allData['2d'].traces, axisTime) : null
            const tUnit = allData['2t'].unit || ''
            const dUnit = allData['2d']?.unit || ''
            const lines = [time]
            if (tStats) lines.push(`T&nbsp;&nbsp;${fmt(tStats, tUnit)}`)
            if (dStats) lines.push(`Td&nbsp;${fmt(dStats, dUnit)}`)
            return lines.join('<br/>')
          }

          const stats = ensembleStats(data.traces, axisTime)
          const unit = data.unit || ''
          if (stats) return `${time}<br/>${fmt(stats, unit)}`

          // Fallback: no ensemble — show first value
          const vals = ps.map(p => p.value?.[1]).filter(v => v != null)
          if (!vals.length) return time
          return `${time}<br/><b>${vals[0].toFixed(1)}${unit}</b>`
        },
      },
      series,
    }, true)

    console.log(`setOption: ${(performance.now() - setOptStart).toFixed(0)}ms (${series.length} series)`)

    // Render density overlay
    if (isPlume && densityRef.current) {
      renderDensity(densityRef.current, chartRef.current, data)
    } else if (isMeteogram && densityRef.current) {
      renderMeteogram(densityRef.current, chartRef.current, allData)
    } else if (densityRef.current) {
      const dCtx = densityRef.current.getContext('2d')
      if (dCtx) { densityRef.current.width = 0; densityRef.current.height = 0 }
    }
  }, [data, config, compareData, allData, compareAllData])

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative' }}>
      <canvas ref={densityRef} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', pointerEvents: 'none' }} />
      <div ref={containerRef} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%' }} />
    </div>
  )
}
