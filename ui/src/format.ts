export const whole = (value: number) => Math.round(value).toLocaleString('en-US')
export const fixed = (value: number, places: number) =>
  value.toLocaleString('en-US', { minimumFractionDigits: places, maximumFractionDigits: places })
// The server sends bytes. As before, a GB here is 1024 MB, as macOS counts memory.
export const inGB = (bytes: number) => bytes / 1_073_741_824
export const inMB = (bytes: number) => bytes / 1_048_576
export const gb = (bytes: number) => `${fixed(inGB(bytes), 2)} GB`
export const mb = (bytes: number) => `${whole(inMB(bytes))} MB`
export const celsius = (degrees: number) => `${Math.round(degrees)} °C`
export const percent = (value: number) => `${fixed(value * 100, 1)}%`
