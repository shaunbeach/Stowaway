import { useState } from 'react'
import { ExportBuildModal } from './ExportBuildModal.tsx'
import { FitLayoutModal } from './FitLayoutModal.tsx'
import { fixed, percent, whole } from './format.ts'
import {
  askLayoutFit, layerList, layoutFitWords, layoutLabel, stabilityCue,
  type LayerFitRow, type LayoutFitAnswer, type LayoutFitRun, type LayoutFitScope,
} from './explore.ts'
import { listSavedLayouts } from './layouts.ts'
import type { PromptSize } from './trends.ts'
import { useAnswer } from './useAnswer.ts'

type FitMetric = 'demand' | 'pressure'
type FitScope = 'decode' | 'all'
type SortColumn = 'layer' | 'slots' | 'eff' | 'pressure' | 'demand' | 'miss' | 'standin' | 'sd' | 'status'

const COLUMNS: { id: SortColumn; label: string }[] = [
  { id: 'layer', label: 'L' },
  { id: 'slots', label: 'Slots' },
  { id: 'eff', label: 'Eff. experts' },
  { id: 'pressure', label: 'Pressure' },
  { id: 'demand', label: 'SSD share' },
  { id: 'miss', label: 'Miss' },
  { id: 'standin', label: 'Stand-in' },
  { id: 'sd', label: 'Job SD' },
  { id: 'status', label: 'Fit' },
]

const STATUS_RANK = { tight: 2, balanced: 1, spare: 0 } as const
const STATUS_LABEL = { tight: 'Tight', balanced: 'Balanced', spare: 'Spare' } as const

const dayText = (day: string) =>
  new Date(`${day}T12:00:00`).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })

function runOptionLabel(run: LayoutFitRun): string {
  const when = run.first_ms !== null
    ? new Date(run.first_ms).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })
    : (run.day ? dayText(run.day) : 'Unknown time')
  return `${when} · ${run.run_id.slice(0, 8)} · ${layoutLabel(run.layout)} · ${whole(run.replies)} ${run.replies === 1 ? 'reply' : 'replies'}`
}

/** Does the slot layout match what the model's layers actually ask for across real jobs? */
export function SlotFit({ model, prompt, fit, news }: {
  model: string; prompt: PromptSize; fit?: LayoutFitAnswer; news: number
}) {
  const [day, setDay] = useState('')
  const [runId, setRunId] = useState('')
  const [chosenLayout, setChosenLayout] = useState('')
  const [scopeKind, setScopeKind] = useState<FitScope>('decode')
  const [metric, setMetric] = useState<FitMetric>('demand')
  const [over, setOver] = useState<number | null>(null)
  const [sort, setSort] = useState<{ by: SortColumn; down: boolean }>({ by: 'demand', down: true })
  const [fitModalOpen, setFitModalOpen] = useState(false)
  const [exportLayout, setExportLayout] = useState<string | null>(null)
  const [savedVersion, setSavedVersion] = useState(0)

  const { answer: savedList } = useAnswer(
    (signal) => listSavedLayouts(signal),
    String(savedVersion),
  )
  const savedLayouts = savedList ?? []

  const narrowed = day !== '' || runId !== ''
  const { answer: filtered, error } = useAnswer(
    narrowed ? (signal) => askLayoutFit(model, prompt, day, runId, signal) : null,
    JSON.stringify([model, prompt, day, runId, news]),
  )
  const activeFit = narrowed ? (filtered ?? fit) : fit
  const days = activeFit?.days ?? fit?.days ?? []
  const allRuns = activeFit?.runs ?? fit?.runs ?? []
  const visibleRuns = day ? allRuns.filter((run) => run.day === day) : allRuns
  const selectedRun = visibleRuns.find((run) => run.run_id === runId) ?? visibleRuns[0] ?? null
  const layouts = activeFit?.layouts ?? []

  if (!narrowed && layouts.length === 0) {
    return (
      <section className="card finding">
        <header><h2>Does the slot layout fit the work?</h2></header>
        <p className="note">Not enough per-layer records yet: this needs at least 5 finished replies with layer stats.</p>
      </section>
    )
  }

  const pickDay = (nextDay: string) => {
    setDay(nextDay)
    if (nextDay && runId && !allRuns.some((run) => run.run_id === runId && run.day === nextDay)) {
      setRunId('')
    }
  }

  const entry = layouts.find(({ layout }) => layout === chosenLayout) ?? layouts[0] ?? null
  const useDecode = entry !== null && scopeKind === 'decode' && entry.decode !== null
  const scope: LayoutFitScope | null = entry ? (useDecode ? entry.decode! : entry.all) : null
  const uniformEntry = layouts.find(({ layout }) => layout === 'uniform') ?? null
  const localUniformCv = uniformEntry
    ? (useDecode && uniformEntry.decode ? uniformEntry.decode.demand_cv : uniformEntry.all.demand_cv) : null
  const baselineUniformCv = activeFit?.uniform_cv
    ? (useDecode && activeFit.uniform_cv.decode !== null ? activeFit.uniform_cv.decode : activeFit.uniform_cv.all) : null
  const uniformCv = localUniformCv ?? baselineUniformCv

  const words = entry && scope ? layoutFitWords(entry, scope, uniformCv) : null
  const fairShare = scope && scope.num_layers > 0 ? 1 / scope.num_layers : 0
  const maxVal = !scope ? 1.8 : metric === 'demand'
    ? Math.max(1.8, ...scope.layers.map(({ demand_ratio }) => demand_ratio ?? 0))
    : Math.max(1.5, ...scope.layers.map(({ pressure }) => pressure ?? 0))
  const refPct = Math.min(100, (1 / maxVal) * 100)
  const hovered = !scope || over === null ? null : scope.layers.find(({ layer }) => layer === over) ?? null

  const sortedRows = scope ? [...scope.layers].sort((a, b) => {
    const val = (row: LayerFitRow): number => ({
      layer: row.layer,
      slots: row.slots ?? -1,
      eff: row.effective_experts ?? -1,
      pressure: row.pressure ?? -1,
      demand: row.demand_ratio ?? -1,
      miss: row.miss_rate ?? -1,
      standin: row.standin_rate ?? -1,
      sd: row.entropy_sd ?? -1,
      status: STATUS_RANK[row.status],
    })[sort.by]
    const order = val(a) - val(b)
    return (sort.down ? -order : order) || a.layer - b.layer
  }) : []

  const chooseSort = (by: SortColumn) => setSort((now) => now.by === by
    ? { by, down: !now.down }
    : { by, down: by !== 'layer' })

  return (
    <section className="card finding">
      <header>
        <h2>Does the slot layout fit the work?</h2>
        <div className="fit-controls">
          {layouts.length > 1 && entry && (
            <div className="toggle" role="group" aria-label="Slot layout">
              {layouts.map((item) => (
                <button key={item.layout} aria-pressed={item.layout === entry.layout}
                  onClick={() => setChosenLayout(item.layout)}>
                  {layoutLabel(item.layout)}
                </button>
              ))}
            </div>
          )}
          {entry?.decode && (
            <div className="toggle" role="group" aria-label="Replies included">
              <button aria-pressed={useDecode} onClick={() => setScopeKind('decode')}>Decode-focused</button>
              <button aria-pressed={!useDecode} onClick={() => setScopeKind('all')}>All replies</button>
            </div>
          )}
          <div className="toggle" role="group" aria-label="Chart metric">
            <button aria-pressed={metric === 'demand'} onClick={() => setMetric('demand')}>SSD share</button>
            <button aria-pressed={metric === 'pressure'} onClick={() => setMetric('pressure')}>Working-set pressure</button>
          </div>
          <button type="button" className="primary" onClick={() => setFitModalOpen(true)}>
            Fit Layout
          </button>
          {savedLayouts.length > 0 && (
            <button type="button" onClick={() => {
              const matching = savedLayouts.find((item) => item.name === entry?.layout)?.name
              setExportLayout(matching ?? savedLayouts[0]!.name)
            }}>
              Export Build
            </button>
          )}
        </div>
      </header>

      {(days.length > 1 || allRuns.length > 1) && (
        <div className="filters fit-filters">
          {days.length > 0 && (
            <select value={day} onChange={(event) => pickDay(event.target.value)} aria-label="Day">
              <option value="">All days ({days.length})</option>
              {days.map((item) => (
                <option key={item.day} value={item.day}>
                  {dayText(item.day)} · {whole(item.replies)} {item.replies === 1 ? 'reply' : 'replies'}
                </option>
              ))}
            </select>
          )}
          {visibleRuns.length > 0 && (
            <select value={runId} onChange={(event) => setRunId(event.target.value)} aria-label="Server run">
              <option value="">{day ? `All runs on ${dayText(day)} (${visibleRuns.length})` : `All runs (${visibleRuns.length})`}</option>
              {visibleRuns.map((run) => (
                <option key={run.run_id} value={run.run_id}>{runOptionLabel(run)}</option>
              ))}
            </select>
          )}
          {narrowed && (
            <button type="button" className="plain" onClick={() => { setDay(''); setRunId('') }}>All history</button>
          )}
        </div>
      )}

      {error && <p className="problem" role="alert">{error}</p>}
      {!error && narrowed && !filtered && <p className="note">Reading selected slice…</p>}
      {!error && (!entry || !scope || !words) && (!narrowed || filtered) && (
        <p className="note">No finished replies with per-layer stats match this day or run.</p>
      )}

      {entry && scope && words && (
        <>
          <p className="says" aria-live="polite">{words.headline}</p>

          <dl className="summary fit-summary">
            <div>
              <dt>Cross-job stability</dt>
              <dd>{scope.stability_r === null ? '–' : `r = ${fixed(scope.stability_r, 2)}`}</dd>
              <small>{scope.stability_r === null && scope.replies < 3 ? 'Needs 3+ replies' : stabilityCue(scope.stability_r)}</small>
            </div>
            <div>
              <dt>SSD spread (CV)</dt>
              <dd>{scope.demand_cv === null ? '–' : fixed(scope.demand_cv, 2)}</dd>
              <small>
                {words.cvChange !== null
                  ? `${words.cvChange < 0 ? '−' : '+'}${Math.round(Math.abs(words.cvChange) * 100)}% vs uniform`
                  : scope.top5_demand_share !== null ? `Top 5 layers: ${percent(scope.top5_demand_share)}` : 'Lower is evener'}
              </small>
            </div>
            <div>
              <dt>Tight layers</dt>
              <dd className={words.tight.length > 0 ? 'worse' : undefined}>{whole(words.tight.length)} of {scope.num_layers}</dd>
              <small>{layerList(words.tight, 4)}</small>
            </div>
            <div>
              <dt>Spare headroom</dt>
              <dd className={words.spare.length > 0 ? 'better' : undefined}>{whole(words.spare.length)} of {scope.num_layers}</dd>
              <small>{layerList(words.spare, 4)}</small>
            </div>
            <div>
              <dt>Sample</dt>
              <dd>{whole(scope.replies)} {scope.replies === 1 ? 'reply' : 'replies'}</dd>
              <small>{whole(scope.runs)} {scope.runs === 1 ? 'run' : 'runs'}{useDecode ? ' · prefill ≤ 256' : ''}</small>
            </div>
          </dl>

          <div className="fit-plot-wrap" onPointerLeave={() => setOver(null)}>
            <div className="fit-plot" role="img"
              aria-label={`Per-layer ${metric === 'demand' ? 'SSD demand share' : 'working-set pressure'} across ${scope.num_layers} layers`}>
              <span className="fit-ref-layer" aria-hidden="true">
                <span className="fit-ref" style={{ bottom: `${refPct}%` }}>
                  <em>{metric === 'demand' ? `1.0× fair (${percent(fairShare)})` : '1.0× slots'}</em>
                </span>
              </span>
              {scope.layers.map((row) => {
                const raw = metric === 'demand' ? row.demand_ratio : row.pressure
                const height = raw === null ? 0 : Math.max(2, (raw / maxVal) * 100)
                const active = over === row.layer
                return (
                  <button key={row.layer} type="button"
                    className={`fit-bar-col ${active ? 'over' : ''}`}
                    onPointerEnter={() => setOver(row.layer)}
                    onFocus={() => setOver(row.layer)}
                    onBlur={() => setOver(null)}
                    aria-label={`Layer ${row.layer}: ${row.slots ?? '?'} slots, ${STATUS_LABEL[row.status]}, ${
                      row.demand_share === null ? 'no SSD data' : `${percent(row.demand_share)} SSD share`}`}>
                    <span className="fit-bar-track">
                      <span className={`fit-bar status-${row.status}`} style={{ height: `${height}%` }} />
                    </span>
                    <em>{row.layer % 5 === 0 || row.layer === scope.num_layers - 1 ? row.layer : ''}</em>
                  </button>
                )
              })}
            </div>
            {hovered && (
              <div className="chart-tip fit-tip"
                style={{ left: `${Math.max(14, Math.min(86, ((hovered.layer + 0.5) / scope.num_layers) * 100))}%` }}>
                <p>Layer {hovered.layer} · {hovered.slots ?? '–'} slots · {STATUS_LABEL[hovered.status]}</p>
                <p><b>{hovered.effective_experts === null ? '–' : fixed(hovered.effective_experts, 1)}</b> effective experts
                  {hovered.pressure !== null && ` (${fixed(hovered.pressure, 2)}× slots)`}</p>
                <p><b>{hovered.demand_share === null ? '–' : percent(hovered.demand_share)}</b> SSD share
                  {hovered.demand_ratio !== null && ` (${fixed(hovered.demand_ratio, 2)}× fair)`}</p>
                <p><b>{hovered.miss_rate === null ? '–' : percent(hovered.miss_rate)}</b> miss · <b>{hovered.standin_rate === null ? '–' : percent(hovered.standin_rate)}</b> stand-in</p>
                {hovered.entropy_sd !== null && <p><b>±{fixed(hovered.entropy_sd, 2)} bits</b> cross-job entropy SD</p>}
              </div>
            )}
          </div>

          <div className="fit-legend">
            <span><i className="status-tight" />Tight</span>
            <span><i className="status-balanced" />Balanced</span>
            <span><i className="status-spare" />Spare headroom</span>
            <span className="fit-axis-note">
              Across: layer 0–{scope.num_layers - 1}. Up: {metric === 'demand' ? 'share of SSD demand bytes relative to equal split.' : 'effective experts (2^entropy) divided by slots.'}
            </span>
          </div>

          {words.notes.map((note) => <p key={note} className="note">{note}</p>)}

          <details className="layer-details">
            <summary>All {scope.num_layers} layers ({layoutLabel(entry.layout)})</summary>
            <div className="table-box detail-table">
              <table>
                <thead>
                  <tr>
                    {COLUMNS.map(({ id, label }) => (
                      <th key={id} aria-sort={sort.by === id ? (sort.down ? 'descending' : 'ascending') : undefined}>
                        <button type="button" onClick={() => chooseSort(id)}>
                          {label}{sort.by === id && (sort.down ? ' ▼' : ' ▲')}
                        </button>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {sortedRows.map((row) => (
                    <tr key={row.layer}>
                      <td>L{row.layer}</td>
                      <td>{row.slots ?? '–'}</td>
                      <td>{row.effective_experts === null ? '–' : fixed(row.effective_experts, 1)}</td>
                      <td>{row.pressure === null ? '–' : `${fixed(row.pressure, 2)}×`}</td>
                      <td>{row.demand_share === null ? '–' : `${percent(row.demand_share)} (${fixed(row.demand_ratio ?? 0, 2)}×)`}</td>
                      <td>{row.miss_rate === null ? '–' : percent(row.miss_rate)}</td>
                      <td>{row.standin_rate === null ? '–' : percent(row.standin_rate)}</td>
                      <td>{row.entropy_sd === null ? '–' : `±${fixed(row.entropy_sd, 2)}`}</td>
                      <td className={row.status === 'tight' ? 'worse' : row.status === 'spare' ? 'better' : undefined}>
                        {STATUS_LABEL[row.status]}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}

      {fitModalOpen && (
        <FitLayoutModal
          model={model}
          day={day}
          runId={runId}
          prompt={prompt}
          allReplies={!useDecode}
          savedLayouts={savedLayouts}
          onClose={() => setFitModalOpen(false)}
          onSaved={() => setSavedVersion((v) => v + 1)}
          onDeleted={() => setSavedVersion((v) => v + 1)}
          onExport={(layoutName) => {
            setFitModalOpen(false)
            setExportLayout(layoutName)
          }}
        />
      )}

      {exportLayout && (
        <ExportBuildModal
          model={model}
          initialLayout={exportLayout}
          savedLayouts={savedLayouts}
          run={selectedRun}
          onClose={() => setExportLayout(null)}
        />
      )}
    </section>
  )
}
