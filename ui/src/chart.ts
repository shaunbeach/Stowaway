// What a line chart works out before it draws.

export interface Point {
  at: number
  label: string
  /** For the ends of the axis, where the label says more than the time. */
  short?: string
  values: (number | null)[]
}

/** The stretches of one series without a gap; a lone point is drawn as a dot by `dots`. */
export function runs(points: Point[], series: number): { at: number; value: number }[][] {
  const found: { at: number; value: number }[][] = [[]]
  for (const { at, values } of points) {
    const value = values[series]
    if (value === null || value === undefined) found.push([])
    else found.at(-1)?.push({ at, value })
  }
  return found.filter((run) => run.length > 0)
}

/** Ends of the axis: round ones where they are written out. */
export function scale(low: number, high: number, leastSpan: number, fromZero: boolean, exact: boolean): [number, number] {
  const span = Math.max(high - low, leastSpan)
  let from = fromZero ? 0 : Math.max(Math.min(0, low), (low + high - span) / 2)
  let to = Math.max(from + (fromZero ? leastSpan : span), high)
  if (exact) return [from, to]
  const power = 10 ** Math.floor(Math.log10((to - from) / 2 || 1))
  const step = [1, 2, 2.5, 5, 10].map((n) => n * power).find((n) => Math.floor(from / n) * n + 2 * n >= to) ?? 20 * power
  from = Math.floor(from / step) * step
  to = from + 2 * step
  return [from, to]
}

/** The same heights, moved as little as it takes to be `gap` apart. */
export function spreadOut(heights: number[], gap: number): number[] {
  const order = heights.map((_, i) => i).sort((a, b) => heights[a]! - heights[b]!)
  const moved = [...heights]
  // Neighbours that touch move as one, about the middle of where they belong.
  const groups: { of: number[]; middle: number }[] = []
  for (const i of order) {
    let next = { of: [i], middle: heights[i]! }
    for (let last = groups.at(-1); last && next.middle - last.middle < ((last.of.length + next.of.length) / 2) * gap; last = groups.at(-1)) {
      const of = [...last.of, ...next.of]
      next = { of, middle: of.reduce((sum, one) => sum + heights[one]!, 0) / of.length }
      groups.pop()
    }
    groups.push(next)
  }
  for (const { of, middle } of groups) of.forEach((i, nth) => { moved[i] = middle + (nth - (of.length - 1) / 2) * gap })
  return moved
}
