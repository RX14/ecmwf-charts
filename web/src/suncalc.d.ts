declare module 'suncalc3' {
  interface SunTimeDef {
    value: Date
    ts: number
    valid: boolean
  }
  interface SunTimes {
    sunrise: SunTimeDef
    sunriseEnd: SunTimeDef
    sunset: SunTimeDef
    sunsetStart: SunTimeDef
    solarNoon: SunTimeDef
    nadir: SunTimeDef
    [key: string]: SunTimeDef
  }
  function getSunTimes(date: Date, lat: number, lon: number): SunTimes
  export default { getSunTimes }
}
