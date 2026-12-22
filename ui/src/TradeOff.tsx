import { useState } from 'react'
import { scale } from './chart.ts'
import { fixed, mb, percent, whole } from './format.ts'
import {
  elsewhere, frontier, labelSides, placeable, settingLabel, tradeHeadline, type HotRodSetting, type SetupPoint,
} from './explore.ts'
import { setupName, type SetupFacts } from './trends.ts'

const HEIGHT = 290
/** About how wide the plot is, to keep the names apart. */
const WIDTH = 480

/** Speed against stand-ins, one mark a setup, with the same setups in a table beside it. */
export function TradeOff({ setups, toneOf, onSetup }: {
  setups: SetupPoint[]; toneOf: (setting: HotRodSetting) => string; onSetup: (setup: SetupFacts) => void
}) {
  const [over, setOver] = useState<string | null>(null)
  const points = placeable(setups)
  const [, right] = scale(0, Math.max(0.02, ...points.map(({ standin_rate }) => standin_rate)), 0, true, false)
  const [, top] = scale(0, Math.max(...setups.map(({ quarters }) => quarters[1])), 0, true, false)
  const x = (share: number) => (share / right) * 100
  const y = (speed: number) => 100 - (speed / top) * 100
  const sides = labelSides(points.map((point) => ({
    x: (x(point.standin_rate) / 100) * WIDTH, y: (y(point.decode_tok_s) / 100) * HEIGHT,
  })))
  const best = frontier(points)
  const chosen = points.find(({ id }) => id === over)
  const headline = tradeHeadline(setups)
  return (
    <section className="card finding">
      <header><h2>What does HotRod buy, and what does it cost?</h2></header>
      {headline && <p className="says">{headline}</p>}
      <div className="trade">
        <div>
          <div className="trade-plot" style={{ height: HEIGHT }}>
            {[0, top / 2, top].map((step) => (
              <span key={step} className="gridline" style={{ top: `${y(step)}%` }}><em>{step.toLocaleString('en-US')}</em></span>
            ))}
            {[0, right / 2, right].map((step) => (
              <span key={step} className="upright" style={{ left: `${x(step)}%` }}><em>{Math.round(step * 1000) / 10}%</em></span>
            ))}
            {best.length > 1 && (
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                <polyline points={best.map((point) => `${x(point.standin_rate)},${y(point.decode_tok_s)}`).join(' ')} />
              </svg>
            )}
            {points.map((point, i) => (
              <button key={point.id} className={`mark-point fill-${toneOf(point)} ${elsewhere(point) ? 'hollow' : ''} ${over === point.id ? 'over' : ''}`}
                style={{ left: `${x(point.standin_rate)}%`, top: `${y(point.decode_tok_s)}%` }}
                onPointerEnter={() => setOver(point.id)} onPointerLeave={() => setOver(null)}
                onFocus={() => setOver(point.id)} onBlur={() => setOver(null)} onClick={() => onSetup(point)}
                aria-label={`${setupName(point)}: ${fixed(point.decode_tok_s, 1)} tok/s, ${percent(point.standin_rate)} stand-ins. See its requests`}>
                <i /><span className={`name-${sides[i]}`}>{settingLabel(point)}</span>
              </button>
            ))}
            {chosen && (
              <>
                <span className="quarters" style={{ left: `${x(chosen.standin_rate)}%`, top: `${y(chosen.quarters[1])}%`, height: `${y(chosen.quarters[0]) - y(chosen.quarters[1])}%` }} />
                <div className={`chart-tip ${x(chosen.standin_rate) > 50 ? 'left' : ''}`} style={{ left: `${x(chosen.standin_rate)}%`, top: `${Math.min(y(chosen.decode_tok_s) + 9, 62)}%` }}>
                  <p>{setupName(chosen)}, {whole(chosen.replies)} replies</p>
                  <p><b>{fixed(chosen.decode_tok_s, 1)} tok/s</b> the middle reply</p>
                  <p><b>{fixed(chosen.quarters[0], 1)} to {fixed(chosen.quarters[1], 1)}</b> the middle half</p>
                  <p><b>{percent(chosen.standin_rate)}</b> stand-ins</p>
                  <p>Click to see its requests</p>
                </div>
              </>
            )}
          </div>
          <p className="note trade-axis">Across: the share of experts answered by a stand-in. Up: writing speed, tok/s.</p>
        </div>
        <table className="setups" onPointerLeave={() => setOver(null)}>
          <thead><tr><th>HotRod</th><th>Slots</th><th>Replies</th><th>tok/s</th><th>Stand-ins</th><th>SSD a token</th></tr></thead>
          <tbody>
            {setups.map((setup) => (
              <tr key={setup.id} className={over === setup.id ? 'over' : undefined} onPointerEnter={() => setOver(setup.id)} onClick={() => onSetup(setup)}
                title="See its requests">
                <td>
                  {/* The row takes the click; this is for the keyboard. */}
                  <button aria-label={`${setupName(setup)}. See its requests`} onFocus={() => setOver(setup.id)} onBlur={() => setOver(null)}>
                    <i className={`fill-${toneOf(setup)} ${elsewhere(setup) ? 'hollow' : ''}`} />{settingLabel(setup)}
                  </button>
                </td>
                <td>{setup.expert_slots ?? '–'}</td>
                <td>{whole(setup.replies)}</td>
                <td><b>{fixed(setup.decode_tok_s, 1)}</b></td>
                <td>{setup.standin_rate === null ? '–' : percent(setup.standin_rate)}</td>
                <td>{setup.read_bytes_per_token === null ? '–' : mb(setup.read_bytes_per_token)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {best.length > 1 && <p className="note">The line joins the setups that no other beats with as few stand-ins.</p>}
      {setups.some(elsewhere) && (
        <p className="note caution">
          <span aria-hidden="true">▲</span> Hollow: ran mostly on other days than HotRod off. Stowaway itself may have changed in
          between, so do not rank these against the filled ones.
        </p>
      )}
    </section>
  )
}
