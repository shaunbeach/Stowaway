import { memo, useEffect, useMemo, useState } from 'react'
import { fixed, gb, inGB, inMB, mb, percent, whole } from './format.ts'
import {
  fileStem, layersCSV, layerTotals, readingsCSV, recordingJSON, seconds, totalsCSV, type Recording,
} from './recording.ts'
import { ssdBytesPerSecond, type TelemetryTick } from './telemetry.ts'
import { allLayers, exactHitRate, summarize } from './totals.ts'
import { TotalsTable } from './TotalsTable.tsx'

const clock = (total: number) =>
  `${Math.floor(total / 60)}:${String(Math.floor(total % 60)).padStart(2, '0')}`

export function RecordButton({ recording, ready, onStart, onStop }: {
  recording: Recording | null; ready: boolean; onStart: () => void; onStop: () => void
}) {
  return recording?.running ? (
    <button className="record on" onClick={onStop}>
      <span aria-hidden="true">■</span> Stop {clock(seconds(recording))}
    </button>
  ) : (
    <button className="record" onClick={onStart} disabled={!ready || recording !== null}
      title={recording ? 'Save or discard the last recording first' : 'Keeps every reading until you stop, to save as a file'}>
      <span aria-hidden="true">●</span> Record
    </button>
  )
}

function save(name: string, type: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  // The browser reads the blob after the click has returned.
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}

/** More rows than this are slow to lay out, and nobody scrolls them. */
const SHOWN_READINGS = 500

/**
 * A finished recording: its summary, each layer's totals, the readings, and
 * the files it can be saved as. Memoized, for it does not change while the
 * page around it does several times a second.
 */
export const RecordingPanel = memo(function RecordingPanel({ recording, onDiscard }: {
  recording: Recording; onDiscard: () => void
}) {
  const [saved, setSaved] = useState(false)
  const { ticks, init, ended } = recording
  const totals = useMemo(() => layerTotals(recording), [recording])
  useEffect(() => {
    if (saved || ticks.length === 0) return
    const warn = (event: BeforeUnloadEvent) => event.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [saved, ticks.length])

  const stem = fileStem(recording)
  const file = (suffix: string, type: string, text: () => string) => () => {
    save(`${stem}${suffix}`, type, text())
    setSaved(true)
  }
  return (
    <section className="panel recording" aria-label="Recording">
      <div className="recording-head">
        <p>
          <b>Recording: {whole(ticks.length)} readings</b> over {clock(seconds(recording))}
          <span className="muted"> of {init.model.name || 'no model'}{ended && `. Stopped because ${ended}`}</span>
        </p>
        <button className="plain" onClick={onDiscard}>{saved || ticks.length === 0 ? 'Close' : 'Discard'}</button>
      </div>
      {ticks.length > 0 && (
        <>
          <SummaryFigures ticks={ticks} all={allLayers(totals)} />
          <div className="saves">
            <button onClick={file('-totals.csv', 'text/csv', () => totalsCSV(recording))}
              title="One row per layer, for the whole recording">Save totals CSV</button>
            <button onClick={file('.csv', 'text/csv', () => readingsCSV(recording))}
              title="One row per reading, layers added up, with the model and its settings">Save readings CSV</button>
            <button onClick={file('-layers.csv', 'text/csv', () => layersCSV(recording))}
              title="One row per layer for every reading">Save layers CSV</button>
            <button onClick={file('.json', 'application/json', () => recordingJSON(recording))}
              title="Everything, as the server sent it">Save JSON</button>
          </div>
          {totals.length > 0 && (
            <>
              <h2>Each layer over the whole recording</h2>
              <TotalsTable init={init} totals={totals} />
            </>
          )}
          <details>
            <summary>Readings</summary>
            <Readings ticks={ticks} />
          </details>
        </>
      )}
    </section>
  )
})

function SummaryFigures({ ticks, all }: { ticks: TelemetryTick[]; all: ReturnType<typeof allLayers> }) {
  const run = summarize(ticks)
  const rate = exactHitRate(all)
  const figures = [
    ['Writing, average', run.tokensPerSecond === null ? '–' : `${fixed(run.tokensPerSecond, 1)} tok/s`],
    ['Writing, fastest', `${fixed(run.fastest, 1)} tok/s`],
    ['SSD read', mb(run.ssdBytes)],
    ['SSD read, fastest', `${mb(run.ssdPeakBytesPerSecond)}/s`],
    ['Peak process memory', gb(run.peakFootprint)],
    ['Swap change', `${run.swapChange >= 524_288 ? '+' : ''}${mb(run.swapChange)}`],
    ['Exact hit rate', rate === null ? '–' : percent(rate)],
    ['SSD misses', whole(all.misses)],
    ['HotRod stand-ins', whole(all.standIns)],
  ]
  return (
    <dl className="summary">
      {figures.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>
  )
}

function Readings({ ticks }: { ticks: TelemetryTick[] }) {
  const start = ticks[0]?.ts_ms ?? 0
  const sum = (values: number[]) => values.reduce((total, value) => total + value, 0)
  return (
    <>
      {ticks.length > SHOWN_READINGS && (
        <p className="muted">The first {SHOWN_READINGS} of {whole(ticks.length)}. The files have all of them.</p>
      )}
      <div className="table-box" tabIndex={0} role="region" aria-label="Readings">
        <table>
          <thead>
            <tr>
              <th>Second</th><th>State</th><th>tok/s</th><th>Prompt tok/s</th><th>Context</th>
              <th>SSD MB/s</th><th>Process GB</th><th>Swap MB</th><th>Misses</th><th>Stand-ins</th>
            </tr>
          </thead>
          <tbody>
            {ticks.slice(0, SHOWN_READINGS).map((tick) => (
              <tr key={tick.ts_ms}>
                <td>{fixed((tick.ts_ms - start) / 1000, 1)}</td><td>{tick.state}</td>
                <td>{fixed(tick.perf.tok_per_sec, 1)}</td><td>{fixed(tick.perf.prompt_tok_per_sec, 1)}</td>
                <td>{whole(tick.perf.context_used)}</td><td>{whole(inMB(ssdBytesPerSecond(tick)))}</td>
                <td>{fixed(inGB(tick.memory.footprint_bytes), 2)}</td><td>{whole(inMB(tick.memory.swap_used_bytes))}</td>
                <td>{whole(sum(tick.layers.misses))}</td><td>{whole(sum(tick.layers.hotrod_standins))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
