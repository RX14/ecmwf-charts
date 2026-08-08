import { useEffect, useRef, useState } from 'react'
import { ORIGIN, API } from './types.js'

// Eclipse map bounds — matches _BOUNDS in eclipse_map.py
const MIN_LAT = 35, MAX_LAT = 45, MIN_LON = -11, MAX_LON = 5

interface Place {
  name: string
  lat: number
  lon: number
}

export function EclipseMapViewer({ model, initTime, validTime, aggregation }: {
  model: string       // apiModel, e.g. 'ukmo-global' or 'icon-art-eu'
  initTime: string    // ISO format, e.g. '2026-08-11T18:00:00'
  validTime: string   // '18z' or '19z'
  aggregation: string // 'mean' or 'p90'
}) {
  const [places, setPlaces] = useState<Place[]>([])
  const [hovered, setHovered] = useState<Place | null>(null)
  const [tooltipPos, setTooltipPos] = useState<{ x: number; y: number } | null>(null)
  const [imageStatus, setImageStatus] = useState<'loading' | 'ready' | 'error'>('loading')
  const containerRef = useRef<HTMLDivElement>(null)

  // Format initTime to directory name: '2026-08-11T18:00:00' → '2026-08-11-18z'
  const runDir = initTime.replace(/T(\d{2}):\d{2}:\d{2}/, '-$1z')

  // Image URL: /cloud/{model}/{run}/eclipse-risk-2026-08-12-{validTime}-{aggregation}.png
  const imageUrl = `${ORIGIN}/cloud/${model}/${runDir}/eclipse-risk-2026-08-12-${validTime}-${aggregation}.png`

  useEffect(() => {
    setImageStatus('loading')
    const img = new Image()
    img.onload = () => setImageStatus('ready')
    img.onerror = () => setImageStatus('error')
    img.src = imageUrl
  }, [imageUrl])

  useEffect(() => {
    const bounds = `${MIN_LAT},${MIN_LON},${MAX_LAT},${MAX_LON}`
    fetch(`${API}/eclipse/places?bounds=${bounds}`)
      .then(r => r.json())
      .then(setPlaces)
      .catch(() => {})
  }, [])

  function handleMouseMove(e: React.MouseEvent) {
    if (!containerRef.current) return
    const rect = containerRef.current.getBoundingClientRect()
    setTooltipPos({ x: e.clientX - rect.left, y: e.clientY - rect.top })
  }

  return (
    <div
      ref={containerRef}
      style={{ position: 'relative', width: '100%', height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}
      onMouseMove={handleMouseMove}
      onMouseLeave={() => { setHovered(null); setTooltipPos(null) }}
    >
      {imageStatus === 'loading' && (
        <div className="loading">Loading eclipse risk map...</div>
      )}
      {imageStatus === 'error' && (
        <div className="loading">Eclipse risk map currently unavailable for this run.</div>
      )}
      {imageStatus === 'ready' && (
        <>
          <img
            src={imageUrl}
            alt={`Eclipse cloud risk ${validTime} ${aggregation}`}
            style={{ maxWidth: '100%', maxHeight: '100%', display: 'block' }}
            draggable={false}
          />
          <svg
            style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%' }}
            viewBox={`${MIN_LON} 0 ${MAX_LON - MIN_LON} ${MAX_LAT - MIN_LAT}`}
            preserveAspectRatio="xMidYMid meet"
          >
            {places.map(p => (
              <circle
                key={`${p.name}-${p.lat}-${p.lon}`}
                cx={p.lon}
                cy={MAX_LAT - p.lat}
                r={0.1}
                fill="transparent"
                stroke="none"
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHovered(p)}
                onMouseLeave={() => setHovered(null)}
              />
            ))}
          </svg>
          {hovered && tooltipPos && (
            <div style={{
              position: 'absolute',
              left: tooltipPos.x + 12,
              top: tooltipPos.y - 28,
              background: 'rgba(0, 0, 0, 0.8)',
              color: '#fff',
              padding: '4px 8px',
              borderRadius: 4,
              fontSize: 12,
              pointerEvents: 'none',
              whiteSpace: 'nowrap',
              zIndex: 20,
            }}>
              {hovered.name}
            </div>
          )}
        </>
      )}
    </div>
  )
}
