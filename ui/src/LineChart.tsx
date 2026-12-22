import { useState, type PointerEvent } from 'react'

export interface Point { at: number; label: string; values: (number | null)[] }
export interface Series { name: string; tone: string; format: (value: number) => string }

/**
 * Lines over time, all on one scale. A value that was not measured is a gap,
 * not a zero. Moving over it names the nearest point's values.
 */
export function LineChart({ label, points, series, height, leastSpan = 0, fromZero = false, compact = false, dots = false }: {
  label: string
  points: Point[]
  series: Series[]
  height: number
  /** The scale never spans less, so that rounding does not look like a change. */
  leastSpan?: number
  fromZero?: boolean
  /** Without an axis: the figures are beside it. */
  compact?: boolean
  dots?: boolean
}) {
  const [hover, setHover] = useState<number | null>(null)
  const known = points.flatMap(({ values }) => values).filter((value) => value !== null)
  if (known.length === 0) return <p className="note">Not measured.</p>
  const [low, high] = scale(Math.min(...known), Math.max(...known), leastSpan, fromZero, compact)
  const first = points[0]?.at ?? 0
  const wide = (points.at(-1)?.at ?? 0) - first
  const x = (at: number) => (wide === 0 ? 50 : ((at - first) / wide) * 100)
  const y = (value: number) => 100 - ((value - low) / (high - low || 1)) * 100
  const steps = compact ? [] : [low, (low + high) / 2, high]
  const show = series[0]?.format ?? String

  const track = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    const at = first + ((event.clientX - box.left) / box.width) * wide
    let nearest = 0
    points.forEach((point, i) => {
      if (Math.abs(point.at - at) < Math.abs((points[nearest]?.at ?? 0) - at)) nearest = i
    })
    setHover(nearest)
  }
  const chosen = hover === null ? undefined : points[hover]
  const last = points.at(-1)
  return (
    <div className={compact ? 'chart compact-chart' : 'chart'}>
      <div className="chart-plot" style={{ height }} onPointerMove={track} onPointerLeave={() => setHover(null)} role="img"
        aria-label={`${label}. ${series.map(({ name, format }, i) => `${name}: latest ${valueText(last?.values[i], format)}`).join(', ')}`}>
        {steps.map((step) => (
          <span key={step} className="gridline" style={{ top: `${y(step)}%` }}><em>{show(step)}</em></span>
        ))}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {series.map(({ name, tone }, i) => runs(points, i).map((run) => (
            <polyline key={name + run[0]?.at} className={`line-${tone}`} points={run.map(({ at, value }) => `${x(at)},${y(value)}`).join(' ')} />
          )))}
        </svg>
        {dots && points.map((point) => point.values.map((value, i) => value !== null && (
          <span key={`${point.at}-${i}`} className={`point tone-${series[i]?.tone}`} style={{ left: `${x(point.at)}%`, top: `${y(value)}%` }} />
        )))}
        {chosen && (
          <>
            <span className="crosshair" style={{ left: `${x(chosen.at)}%` }} />
            {chosen.values.map((value, i) => value !== null && (
              <span key={i} className={`point big-point tone-${series[i]?.tone}`} style={{ left: `${x(chosen.at)}%`, top: `${y(value)}%` }} />
            ))}
            <div className={`chart-tip ${x(chosen.at) > 60 ? 'left' : ''}`} style={{ left: `${x(chosen.at)}%` }}>
              <p>{chosen.label}</p>
              {series.map(({ name, tone, format }, i) => (
                <p key={name}><i className={`tone-${tone}`} />{name} <b>{valueText(chosen.values[i], format)}</b></p>
              ))}
            </div>
          </>
        )}
      </div>
      {!compact && <p className="range note"><span>{points[0]?.label}</span><span>{points.length > 1 && last?.label}</span></p>}
    </div>
  )
}

const valueText = (value: number | null | undefined, format: (value: number) => string) =>
  value === null || value === undefined ? 'not measured' : format(value)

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
