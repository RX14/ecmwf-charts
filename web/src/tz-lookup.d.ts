declare module 'tz-lookup' {
  /** Returns the IANA timezone name (e.g. 'Europe/Berlin') for a coordinate. */
  function tzlookup(lat: number, lon: number): string
  export default tzlookup
}
