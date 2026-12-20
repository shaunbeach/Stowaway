export const whole = (value: number) => Math.round(value).toLocaleString('en-US')
export const fixed = (value: number, places: number) =>
  value.toLocaleString('en-US', { minimumFractionDigits: places, maximumFractionDigits: places })
export const gb = (value: number) => `${fixed(value, 2)} GB`
export const mb = (value: number) => `${whole(value)} MB`
export const percent = (value: number) => `${fixed(value * 100, 1)}%`
