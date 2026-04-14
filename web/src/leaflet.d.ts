declare module 'leaflet' {
  interface MapOptions {
    center?: [number, number]
    zoom?: number
  }
  interface TileLayerOptions {
    attribution?: string
  }
  interface LeafletMouseEvent {
    latlng: { lat: number; lng: number }
  }
  interface LatLngExpression {}
  interface Map {
    setView(center: [number, number], zoom: number): Map
    on(type: string, fn: (e: LeafletMouseEvent) => void): Map
    remove(): void
    invalidateSize(): void
  }
  interface Marker {
    addTo(map: Map): Marker
    setLatLng(latlng: [number, number]): Marker
  }
  interface TileLayer {
    addTo(map: Map): TileLayer
  }
  function map(element: HTMLElement, options?: MapOptions): Map
  function marker(latlng: [number, number]): Marker
  function tileLayer(urlTemplate: string, options?: TileLayerOptions): TileLayer
}
