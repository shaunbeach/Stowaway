import { useState } from 'react'
import { duration } from './history.ts'
import { groupLabel, waitScale, type WaitGroup, type WaitsBy } from './explore.ts'

const MARKS = [
  { key: 'p50_ms', tone: 'step-3', label: 'The middle reply' },
  { key: 'p95_ms', tone: 'step-4', label: '1 in 20 waits longer' },
  { key: 'p99_ms', tone: 'step-6', label: '1 in 100 waits longer' },
] as const

const share = (value: number) => (value < 0.1 ? `${(value * 100).toFixed(1)}%` : `${Math.round(value * 100)}%`)

/** How long the first token took, a row for each group of replies: the middle one and the slowest. */
export function Waits({ groups, by }: { groups: WaitGroup[]; by: WaitsBy }) {
  const [over, setOver] = useState<number | null>(null)
  const { at, ticks } = waitScale(groups)
  const most = Math.max(...groups.map(({ of_waiting }) => of_waiting))
  return (
    <div className="waits">
      <ul className="legend">{MARKS.map(({ tone, label }) => <li key={tone}><i className={`tone-${tone} round`} />{label}</li>)}</ul>
      <table>
        <thead><tr><th>{by === 'read' ? 'Tokens to read' : 'Prompt tokens'}</th><th /><th>Replies</th><th>Waiting</th></tr></thead>
        <tbody>
          {groups.map((group) => {
            const marks = MARKS.flatMap((mark) => { const ms = group[mark.key]; return ms === null ? [] : [{ ...mark, ms }] })
            const [first, last] = [marks[0]!, marks.at(-1)!]
            return (
              <tr key={group.from} onPointerEnter={() => setOver(group.from)} onPointerLeave={() => setOver(null)}>
                <th scope="row">{groupLabel(group)}</th>
                <td>
                  <div className="wait-plot" role="img" aria-label={marks.map(({ label, ms }) => `${label}: ${duration(ms)}`).join(', ')}>
                    {ticks.map((tick) => <span key={tick} className="upright" style={{ left: `${at(tick)}%` }} />)}
                    <span className="reach" style={{ left: `${at(first.ms)}%`, width: `${at(last.ms) - at(first.ms)}%` }} />
                    {marks.map(({ key, tone, ms }) => <span key={key} className={`point big-point tone-${tone}`} style={{ left: `${at(ms)}%`, top: '50%' }} />)}
                    {over === group.from && (
                      <div className={`chart-tip ${at(first.ms) > 45 ? 'left' : ''}`} style={{ left: `${at(at(first.ms) > 45 ? first.ms : last.ms)}%` }}>
                        <p>{groupLabel(group)} tokens, {group.replies.toLocaleString('en-US')} replies</p>
                        {marks.map(({ key, tone, label, ms }) => <p key={key}><i className={`tone-${tone}`} /><b>{duration(ms)}</b> {label.toLowerCase()}</p>)}
                      </div>
                    )}
                  </div>
                </td>
                <td>{share(group.of_replies)}</td>
                <td className={group.of_waiting === most ? 'most' : undefined}>{share(group.of_waiting)}</td>
              </tr>
            )
          })}
        </tbody>
        <tfoot><tr><th /><td><div className="wait-ticks">{ticks.map((tick) => <span key={tick} style={{ left: `${at(tick)}%` }}>{tick === 60_000 ? '1 min' : tick >= 3_600_000 ? '1 h' : tick >= 60_000 ? '10 min' : tick >= 1000 ? `${tick / 1000} s` : `${tick} ms`}</span>)}</div></td><td /><td /></tr></tfoot>
      </table>
    </div>
  )
}
