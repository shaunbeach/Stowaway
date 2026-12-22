import { useState, type PointerEvent } from 'react'
import { fixed } from './format.ts'
import { HISTORY_TICKS, type TelemetryTick } from './telemetry.ts'

interface Props {
  title: string
  unit: string
  ticks: TelemetryTick[]
  value: (tick: TelemetryTick) => number
  format: (value: number) => string
  /**
   * Without it the axis starts at 0. With it the axis follows the readings, to
   * show small changes of a large figure, but never spans less than this, so
   * that rounding does not look like a drop.
   */
  leastSpan?: number
  /** Stands for the newest reading where that says less, such as 0 when idle. */
  headline?: { value: number; note: string }
}

/** The last 60 readings, newest at the right edge. */
export function Sparkline({ title, unit, ticks, value, format, leastSpan, headline }: Props) {
  const [hover, setHover] = useState<number | null>(null)
  const values = ticks.map(value)
  const high = Math.max(...values)
  const low = Math.min(...values)
  const fromZero = leastSpan === undefined
  const span = fromZero ? high : Math.max(high - low, leastSpan)
  const start = fromZero ? 0 : (high + low - span) / 2
  const x = (i: number) => ((HISTORY_TICKS - values.length + i) / (HISTORY_TICKS - 1)) * 100
  const y = (v: number) => (span === 0 ? 100 : 100 - ((v - start) / span) * 100)
  const line = values.map((v, i) => `${x(i)},${y(v)}`).join(' ')

  const last = values.length - 1
  const shown = hover === null ? last : Math.min(hover, last)
  const shownValue = values[shown] ?? 0
  const age = ((ticks[last]?.ts_ms ?? 0) - (ticks[shown]?.ts_ms ?? 0)) / 1000

  const track = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    const slot = Math.round(((event.clientX - box.left) / box.width) * (HISTORY_TICKS - 1))
    setHover(Math.max(0, Math.min(last, slot - (HISTORY_TICKS - values.length))))
  }

  return (
    <figure className="card sparkline">
      <figcaption>
        <h2>{title}</h2>
        <span className="note">{age > 0 ? `${fixed(age, 1)} s ago` : headline?.note ?? 'now'}</span>
      </figcaption>
      <p className="figure">{format(age > 0 || !headline ? shownValue : headline.value)} <small>{unit}</small></p>
      <div className="plot" onPointerMove={track} onPointerLeave={() => setHover(null)} role="img"
        aria-label={`${title}, last ${values.length} readings: now ${format(values[last] ?? 0)}, lowest ${format(low)}, highest ${format(high)} ${unit}`}>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {fromZero && <polygon points={`${x(0)},100 ${line} ${x(last)},100`} />}
          <polyline points={line} />
        </svg>
        {hover !== null && <span className="crosshair" style={{ left: `${x(shown)}%` }} />}
        <span className="dot" style={{ left: `${x(shown)}%`, top: `${y(shownValue)}%` }} />
      </div>
      <p className="range note"><span>Low {format(low)}</span><span>High {format(high)}</span></p>
    </figure>
  )
}
