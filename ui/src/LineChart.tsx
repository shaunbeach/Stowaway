import { useState, type PointerEvent } from 'react'
import { runs, scale, spreadOut, type Point } from './chart.ts'

export interface Series { name: string; tone: string; format: (value: number) => string }

/**
 * Lines over time, all on one scale. A value that was not measured is a gap,
 * not a zero. Moving over it names the nearest point's values.
 */
export function LineChart({ label, points, series, height, leastSpan = 0, fromZero = false, compact = false, dots = false, named = false, missing = 'not measured', axis }: {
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
  /** Every point's name is under it, and every line's beside its end. */
  named?: boolean
  /** What to say of a point without a value. */
  missing?: string
  /** How the scale is written, where that is shorter than the values. */
  axis?: (value: number) => string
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
  const show = axis ?? series[0]?.format ?? String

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
  const ends = named ? series.flatMap(({ name }, i) => {
    const end = points.findLast(({ values }) => values[i] != null)
    return end ? [{ name, at: x(end.at), top: (y(end.values[i]!) / 100) * height }] : []
  }) : []
  const tops = spreadOut(ends.map(({ top }) => top), 15)
  return (
    <div className={`chart ${compact ? 'compact-chart' : ''} ${named ? 'named' : ''}`}>
      <div className="chart-plot" style={{ height }} onPointerMove={track} onPointerLeave={() => setHover(null)} role="img"
        aria-label={`${label}. ${series.map(({ name, format }, i) => `${name}: latest ${valueText(last?.values[i], format, missing)}`).join(', ')}`}>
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
        {ends.map(({ name, at }, i) => <span key={name} className="end-name" style={{ left: `${at}%`, top: tops[i] }}>{name}</span>)}
        {chosen && (
          <>
            <span className="crosshair" style={{ left: `${x(chosen.at)}%` }} />
            {chosen.values.map((value, i) => value !== null && (
              <span key={i} className={`point big-point tone-${series[i]?.tone}`} style={{ left: `${x(chosen.at)}%`, top: `${y(value)}%` }} />
            ))}
            <div className={`chart-tip ${x(chosen.at) > 60 ? 'left' : ''}`} style={{ left: `${x(chosen.at)}%` }}>
              <p>{chosen.label}</p>
              {series.map(({ name, tone, format }, i) => (
                <p key={name}><i className={`tone-${tone}`} />{name} <b>{valueText(chosen.values[i], format, missing)}</b></p>
              ))}
            </div>
          </>
        )}
      </div>
      {named && <p className="range note">{points.map(({ at, short, label }) => <span key={at}>{short ?? label}</span>)}</p>}
      {!compact && !named && <p className="range note"><span>{points[0]?.short ?? points[0]?.label}</span><span>{points.length > 1 && (last?.short ?? last?.label)}</span></p>}
    </div>
  )
}

const valueText = (value: number | null | undefined, format: (value: number) => string, missing: string) =>
  value === null || value === undefined ? missing : format(value)
