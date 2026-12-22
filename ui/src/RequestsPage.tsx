import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { ReadingHistory } from './NoServer.tsx'
import { RequestDetail } from './RequestDetail.tsx'
import { fixed, whole } from './format.ts'
import {
  askRequests, byDay, cachedShare, clock, duration, outcome, shortModel,
  type Filter, type RequestList, type RequestRow,
} from './history.ts'
import { setupName, type SetupFacts } from './trends.ts'

const STATUSES: { id: Filter['status']; label: string }[] = [
  { id: '', label: 'All' }, { id: 'completed', label: 'Finished' },
  { id: 'cancelled', label: 'Stopped' }, { id: 'failed', label: 'Failed' },
]

/** Every recorded request, newest first; one of them in full beside the list. */
export function RequestsPage({ news, shown, of }: {
  /** Goes up when there may be something new. */
  news: number
  shown: boolean
  /** Only the requests of this setup, to begin with. */
  of: SetupFacts | null
}) {
  const [filter, setFilter] = useState<Filter>({ model: of?.model_id ?? '', status: '', setup: of })
  const [list, setList] = useState<RequestList | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [chosen, setChosen] = useState<string | null>(null)
  const loadingMore = useRef(false)
  const end = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!shown) return
    const abort = new AbortController()
    // The record is written just after the reply's last reading.
    const wait = setTimeout(() => {
      askRequests(filter, null, abort.signal).then((first) => {
        setError(null)
        setList((before) => before && joined(first, before) || first)
      }, (problem: Error) => { if (!abort.signal.aborted) setError(problem.message) })
    }, news > 1 ? 600 : 0)
    return () => { clearTimeout(wait); abort.abort() }
  }, [filter, news, shown])

  const choose = (change: Partial<Filter>) => {
    setList((before) => before && { ...before, requests: [], next: null })
    setFilter({ ...filter, ...change })
  }

  const next = list?.next ?? null
  const more = useCallback(() => {
    if (!next || loadingMore.current) return
    loadingMore.current = true
    askRequests(filter, next, new AbortController().signal).then((page) => {
      setList((now) => now?.next === next ? { ...page, requests: [...now.requests, ...page.requests] } : now)
    }, (problem: Error) => setError(problem.message)).finally(() => { loadingMore.current = false })
  }, [filter, next])
  // Scrolling near the end brings the next rows.
  useEffect(() => {
    const mark = end.current
    if (!mark) return
    const watcher = new IntersectionObserver(([entry]) => { if (entry?.isIntersecting) more() }, { rootMargin: '600px' })
    watcher.observe(mark)
    return () => watcher.disconnect()
  }, [more])

  const rows = list?.requests ?? []
  const selected = chosen ?? rows[0]?.request_id ?? null
  const move = (event: KeyboardEvent) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key]
    if (!step) return
    event.preventDefault()
    const to = rows[rows.findIndex((row) => row.request_id === selected) + step]
    if (!to) return
    setChosen(to.request_id)
    document.getElementById(to.request_id)?.scrollIntoView({ block: 'nearest' })
  }

  return (
    <div className="requests">
      <header className="page-head">
        <h1>Requests</h1>
        <div className="filters">
          <select value={filter.model} onChange={(event) => choose({ model: event.target.value, setup: null })} aria-label="Model">
            <option value="">All models</option>
            {list?.models.map(({ model_id, requests }) => (
              <option key={model_id} value={model_id}>{shortModel(model_id)} ({whole(requests)})</option>
            ))}
          </select>
          <div className="toggle" role="group" aria-label="Outcome">
            {STATUSES.map(({ id, label }) => (
              <button key={id} aria-pressed={filter.status === id} onClick={() => choose({ status: id })}>{label}</button>
            ))}
          </div>
          {filter.setup && (
            <button className="chosen" onClick={() => choose({ setup: null })} title="Show every setup again">
              {setupName(filter.setup)} <span aria-hidden="true">✕</span>
            </button>
          )}
          {list && <span className="note">{whole(list.total)} {list.total === 1 ? 'request' : 'requests'}</span>}
        </div>
      </header>
      {error && <p className="problem" role="alert">{error}</p>}
      {!list && !error && <ReadingHistory />}
      {list && rows.length === 0 && !error && list.total === 0 && (
        <section className="empty"><h2>Nothing here</h2><p>No recorded request matches. Try another model or outcome.</p></section>
      )}
      <div className="split">
        <div className="card list" tabIndex={0} role="region" aria-label="Requests" onKeyDown={move} hidden={rows.length === 0}>
          <table>
            <thead>
              <tr>
                <th>Time</th>{!filter.model && <th className="model-cell">Model</th>}<th>Result</th><th>Prompt</th><th>Reused</th>
                <th>Reply</th><th>First token</th><th>tok/s</th>
              </tr>
            </thead>
            {byDay(rows).map(({ day, rows }) => (
              <tbody key={day}>
                <tr className="day"><th colSpan={filter.model ? 7 : 8}>{day}</th></tr>
                {rows.map((row) => (
                  <Row key={row.request_id} row={row} withModel={!filter.model} selected={row.request_id === selected}
                    onChoose={setChosen} />
                ))}
              </tbody>
            ))}
          </table>
          <div ref={end} className="more">{next ? 'Loading more…' : ''}</div>
        </div>
        {selected && rows.length > 0 && <RequestDetail id={selected} />}
      </div>
    </div>
  )
}

function Row({ row, withModel, selected, onChoose }: {
  row: RequestRow; withModel: boolean; selected: boolean; onChoose: (id: string) => void
}) {
  const { label, tone } = outcome(row)
  const reused = cachedShare(row)
  return (
    <tr id={row.request_id} aria-selected={selected} onClick={() => onChoose(row.request_id)}>
      <td>{clock(row.ts_ms)}</td>
      {withModel && <td className="model-cell" title={row.model_id ?? undefined}>{shortModel(row.model_id)}</td>}
      <td><span className={`pill ${tone}`}>{label}</span></td>
      <td>{number(row.prompt_tokens)}</td>
      <td>{reused === null ? '–' : fixedShare(reused)}</td>
      <td>{number(row.completion_tokens)}</td>
      <td>{duration(row.ttft_ms)}</td>
      <td>{row.decode_tok_s === null ? '–' : <b>{fixed(row.decode_tok_s, 1)}</b>}</td>
    </tr>
  )
}

const number = (value: number | null) => (value === null ? '–' : whole(value))
/** Whole percents, but never 100% when something was read. */
const fixedShare = (share: number) => `${share === 1 ? 100 : Math.min(99, Math.round(share * 100))}%`

/** The first rows again, with those already scrolled to kept behind them. */
function joined(first: RequestList, before: RequestList): RequestList | null {
  const last = first.requests.at(-1)
  const at = before.requests.findIndex((row) => row.request_id === last?.request_id)
  return at < 0 ? null : { ...first, requests: [...first.requests, ...before.requests.slice(at + 1)], next: before.next }
}
