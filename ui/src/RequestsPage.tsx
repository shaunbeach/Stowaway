import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { ReadingHistory } from './NoServer.tsx'
import { RequestDetail } from './RequestDetail.tsx'
import { fixed, gb, percent, whole } from './format.ts'
import {
  askRequests, byDay, byRun, clock, defaultFilter, duration, outcome, shortModel, thermalTone,
  type CacheTier, type DatePreset, type Filter, type GroupBy, type RequestList, type RequestRow,
  type RequestSummary, type SortBy,
} from './history.ts'
import { setupName, type SetupFacts } from './trends.ts'

const STATUSES: { id: Filter['status']; label: string }[] = [
  { id: '', label: 'All' }, { id: 'completed', label: 'Finished' },
  { id: 'cancelled', label: 'Stopped' }, { id: 'failed', label: 'Failed' },
]

const DATE_PRESETS: { id: DatePreset; label: string }[] = [
  { id: 'today', label: 'Today' }, { id: '24h', label: '24h' }, { id: '7d', label: '7d' },
  { id: '30d', label: '30d' }, { id: 'all', label: 'All' }, { id: 'custom', label: 'Custom' },
]

const GROUP_OPTIONS: { id: GroupBy; label: string }[] = [
  { id: 'day', label: 'Day' }, { id: 'run', label: 'Run' }, { id: 'flat', label: 'Flat' },
]

/** Every recorded request with analyst filters, sorting, grouping, and summary strip. */
export function RequestsPage({ news, shown, of }: {
  /** Goes up when there may be something new. */
  news: number
  shown: boolean
  /** Only the requests of this setup, to begin with. */
  of: SetupFacts | null
}) {
  const [filter, setFilter] = useState<Filter>(() => defaultFilter(of))
  const [searchInput, setSearchInput] = useState('')
  const [groupBy, setGroupBy] = useState<GroupBy>('day')
  const [list, setList] = useState<RequestList | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [chosen, setChosen] = useState<string | null>(null)
  const [detailId, setDetailId] = useState<string | null>(null)
  const loadingMore = useRef(false)
  const moreAbort = useRef<AbortController | null>(null)
  const lastFetched = useRef<string>('')
  const end = useRef<HTMLDivElement>(null)

  // Debounce search text into filter.q so typing doesn't spam Python queries.
  useEffect(() => {
    const trimmed = searchInput.trim()
    if (trimmed === filter.q) return
    const timer = setTimeout(() => {
      moreAbort.current?.abort()
      loadingMore.current = false
      setChosen(null)
      setError(null)
      setLoading(true)
      setFilter((prev) => ({ ...prev, q: trimmed }))
    }, 200)
    return () => clearTimeout(timer)
  }, [searchInput, filter.q])

  const fetchKey = useMemo(() => JSON.stringify({ filter, news }), [filter, news])

  useEffect(() => {
    if (!shown) return
    if (lastFetched.current === fetchKey && list) return
    const abort = new AbortController()
    const isNewsRefresh = lastFetched.current !== '' && news > 1 && list !== null
    setLoading(true)
    // The record is written just after the reply's last reading.
    const wait = setTimeout(() => {
      askRequests(filter, null, abort.signal).then((first) => {
        if (abort.signal.aborted) return
        lastFetched.current = fetchKey
        setError(null)
        setLoading(false)
        setList((before) => (isNewsRefresh && before && filter.sortBy === 'ts_ms' && filter.sortDir === 'desc'
          ? joined(first, before) : null) ?? first)
      }, (problem: Error) => {
        if (!abort.signal.aborted) {
          setLoading(false)
          setError(problem.message)
        }
      })
    }, isNewsRefresh ? 600 : 0)
    return () => { clearTimeout(wait); abort.abort() }
  }, [fetchKey, filter, news, shown])

  const choose = (change: Partial<Filter>) => {
    moreAbort.current?.abort()
    loadingMore.current = false
    setChosen(null)
    setError(null)
    setLoading(true)
    setFilter((prev) => ({ ...prev, ...change }))
  }

  const resetFilters = () => {
    setSearchInput('')
    choose(defaultFilter(null))
  }

  const toggleSort = (column: SortBy) => {
    if (filter.sortBy === column) {
      choose({ sortDir: filter.sortDir === 'desc' ? 'asc' : 'desc' })
    } else {
      choose({ sortBy: column, sortDir: 'desc' })
    }
  }

  const next = list?.next ?? null
  const more = useCallback(() => {
    if (!next || loadingMore.current || loading) return
    loadingMore.current = true
    moreAbort.current?.abort()
    const abort = new AbortController()
    moreAbort.current = abort
    askRequests(filter, next, abort.signal).then((page) => {
      if (abort.signal.aborted) return
      setList((now) => now?.next === next ? { ...page, requests: [...now.requests, ...page.requests] } : now)
    }, (problem: Error) => {
      if (!abort.signal.aborted) setError(problem.message)
    }).finally(() => {
      if (moreAbort.current === abort) loadingMore.current = false
    })
  }, [filter, next, loading])

  useEffect(() => () => { moreAbort.current?.abort() }, [])

  // Scrolling near the end brings the next rows.
  useEffect(() => {
    const mark = end.current
    if (!mark) return
    const watcher = new IntersectionObserver(([entry]) => { if (entry?.isIntersecting) more() }, { rootMargin: '600px' })
    watcher.observe(mark)
    return () => watcher.disconnect()
  }, [more])

  const rows = list?.requests ?? []
  const selected = chosen && rows.some((row) => row.request_id === chosen)
    ? chosen : rows[0]?.request_id ?? null

  // Debounce rapid arrow-key stepping before spawning detail queries.
  useEffect(() => {
    if (!selected) { setDetailId(null); return }
    const timer = setTimeout(() => setDetailId(selected), detailId ? 100 : 0)
    return () => clearTimeout(timer)
  }, [selected])

  const move = (event: KeyboardEvent) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key]
    if (!step) return
    event.preventDefault()
    const to = rows[rows.findIndex((row) => row.request_id === selected) + step]
    if (!to) return
    setChosen(to.request_id)
    document.getElementById(to.request_id)?.scrollIntoView({ block: 'nearest' })
  }

  const hasActiveFilter = Boolean(
    filter.model || filter.status || filter.setup || filter.datePreset !== 'all'
    || filter.runId || filter.hotrodBudget || filter.cacheTier || filter.workspace || filter.q,
  )

  const groups = useMemo(() => {
    if (groupBy === 'flat') return [{ key: 'all', label: null as string | null, rows }]
    if (groupBy === 'run') return byRun(rows)
    return byDay(rows).map(({ day, rows: dayRows }) => ({ key: day, label: day, rows: dayRows }))
  }, [groupBy, rows])

  const colCount = filter.model ? 8 : 9

  return (
    <div className="requests">
      <header className="page-head analyst-head">
        <div className="analyst-title">
          <h1>Requests</h1>
          <div className="toggle" role="group" aria-label="Date range">
            {DATE_PRESETS.map(({ id, label }) => (
              <button key={id} aria-pressed={filter.datePreset === id} onClick={() => choose({ datePreset: id })}>{label}</button>
            ))}
          </div>
          {filter.datePreset === 'custom' && (
            <div className="date-range">
              <input type="date" aria-label="From date" value={filter.fromDate}
                onChange={(event) => choose({ fromDate: event.target.value })} />
              <span className="note">to</span>
              <input type="date" aria-label="To date" value={filter.toDate}
                onChange={(event) => choose({ toDate: event.target.value })} />
            </div>
          )}
          <div className="toggle" role="group" aria-label="Group by">
            {GROUP_OPTIONS.map(({ id, label }) => (
              <button key={id} aria-pressed={groupBy === id} onClick={() => setGroupBy(id)}>{label}</button>
            ))}
          </div>
          {list && (
            <span className="note">
              {loading ? 'Updating…' : `${whole(list.total)} ${list.total === 1 ? 'request' : 'requests'}`}
            </span>
          )}
        </div>
        <div className="filters analyst-filters">
          <input className="search-box" type="search" placeholder="Search id, run, sha, error…"
            aria-label="Search requests" value={searchInput}
            onChange={(event) => setSearchInput(event.target.value)} />
          <select value={filter.model} onChange={(event) => choose({ model: event.target.value, setup: null })} aria-label="Model">
            <option value="">All models</option>
            {list?.models.map(({ model_id, requests }) => (
              <option key={model_id} value={model_id}>{shortModel(model_id)} ({whole(requests)})</option>
            ))}
          </select>
          <select value={filter.runId} onChange={(event) => choose({ runId: event.target.value })} aria-label="Run">
            <option value="">All runs</option>
            {list?.facets?.runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {shortModel(run.model_id)} · {run.hotrod === 0 ? 'off' : run.hotrod_budget ?? 'unb'} · {run.run_id.slice(0, 7)} ({whole(run.requests)})
              </option>
            ))}
          </select>
          <select value={filter.hotrodBudget} onChange={(event) => choose({ hotrodBudget: event.target.value })} aria-label="HotRod budget">
            <option value="">All HotRod</option>
            {list?.facets?.hotrod_budgets.map(({ budget, requests }) => (
              <option key={budget} value={budget}>HotRod {budget} ({whole(requests)})</option>
            ))}
          </select>
          <select value={filter.cacheTier} onChange={(event) => choose({ cacheTier: event.target.value as '' | CacheTier })} aria-label="Cache tier">
            <option value="">All cache</option>
            {(list?.facets?.cache_tiers ?? ['live', 'ram', 'disk', 'none']).map((tier) => (
              <option key={tier} value={tier}>Cache: {tier}</option>
            ))}
          </select>
          {list?.facets && list.facets.workspaces.length > 0 && (
            <select value={filter.workspace} onChange={(event) => choose({ workspace: event.target.value })} aria-label="Workspace">
              <option value="">All workspaces</option>
              {list.facets.workspaces.map((ws) => <option key={ws} value={ws}>{ws}</option>)}
            </select>
          )}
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
          {hasActiveFilter && (
            <button className="plain" onClick={resetFilters}>Clear</button>
          )}
        </div>
      </header>
      {list?.summary && list.summary.count > 0 && <SummaryStrip summary={list.summary} />}
      {error && <p className="problem" role="alert">{error}</p>}
      {!list && !error && <ReadingHistory />}
      {list && !loading && rows.length === 0 && !error && list.total === 0 && (
        <section className="empty"><h2>Nothing here</h2><p>No recorded request matches these filters.</p></section>
      )}
      <div className="split">
        <div className="card list" tabIndex={0} role="region" aria-label="Requests" onKeyDown={move} hidden={rows.length === 0}>
          <table>
            <thead>
              <tr>
                <SortHeader label="Time" column="ts_ms" filter={filter} onSort={toggleSort} />
                {!filter.model && <th className="model-cell">Model</th>}
                <th>Result</th>
                <SortHeader label="Prompt" column="prompt_tokens" filter={filter} onSort={toggleSort} />
                <SortHeader label="First token" column="ttft_ms" filter={filter} onSort={toggleSort} />
                <SortHeader label="tok/s" column="decode_tok_s" filter={filter} onSort={toggleSort} />
                <SortHeader label="Hit / Stand-in" column="standin_rate" filter={filter} onSort={toggleSort} />
                <SortHeader label="SSD" column="ssd_read_bytes" filter={filter} onSort={toggleSort} />
                <SortHeader label="Heat" column="thermal_worst" filter={filter} onSort={toggleSort} />
              </tr>
            </thead>
            {groups.map(({ key, label, rows: groupRows }) => (
              <tbody key={key}>
                {label && <tr className="day"><th colSpan={colCount}>{label}</th></tr>}
                {groupRows.map((row) => (
                  <Row key={row.request_id} row={row} withModel={!filter.model} selected={row.request_id === selected}
                    onChoose={setChosen} />
                ))}
              </tbody>
            ))}
          </table>
          <div ref={end} className="more">{next ? 'Loading more…' : ''}</div>
        </div>
        {detailId && rows.length > 0 && <RequestDetail id={detailId} />}
      </div>
    </div>
  )
}

function SummaryStrip({ summary }: { summary: RequestSummary }) {
  const hitText = summary.exact_hit_rate === null ? '–'
    : `${percent(summary.exact_hit_rate)} / ${percent(summary.standin_rate ?? 0)} / ${percent(summary.miss_rate ?? 0)}`
  return (
    <dl className="card summary-strip" aria-label="Filtered summary">
      <div><dt>Requests</dt><dd>{whole(summary.completed)} / {whole(summary.count)}</dd></div>
      <div><dt>Tokens (in / out)</dt><dd>{whole(summary.prompt_tokens)} / {whole(summary.completion_tokens)}</dd></div>
      <div><dt>Decode p50 / p95</dt><dd>{summary.decode_tok_s_p50 === null ? '–' : `${fixed(summary.decode_tok_s_p50, 1)} / ${summary.decode_tok_s_p95 === null ? '–' : fixed(summary.decode_tok_s_p95, 1)}`}</dd></div>
      <div><dt>TTFT p50 / p95</dt><dd>{duration(summary.ttft_ms_p50)} / {duration(summary.ttft_ms_p95)}</dd></div>
      <div><dt>Hit / Stand-in / Miss</dt><dd>{hitText}</dd></div>
      <div><dt>SSD read</dt><dd>{fixed(summary.ssd_total_gb, 2)} GB</dd></div>
    </dl>
  )
}

function SortHeader({ label, column, filter, onSort }: {
  label: string; column: SortBy; filter: Filter; onSort: (column: SortBy) => void
}) {
  const active = filter.sortBy === column
  const arrow = active ? (filter.sortDir === 'desc' ? ' ↓' : ' ↑') : ''
  return (
    <th aria-sort={active ? (filter.sortDir === 'desc' ? 'descending' : 'ascending') : undefined}>
      <button onClick={() => onSort(column)}>{label}{arrow}</button>
    </th>
  )
}

function Row({ row, withModel, selected, onChoose }: {
  row: RequestRow; withModel: boolean; selected: boolean; onChoose: (id: string) => void
}) {
  const { label, tone } = outcome(row)
  const ssdBytes = (row.demand_read_bytes ?? 0) + (row.prefetch_read_bytes ?? 0)
  const hasSSD = row.demand_read_bytes !== undefined && row.demand_read_bytes !== null
  const hitLabel = row.exact_hit_rate === null ? '–'
    : `${Math.round(row.exact_hit_rate * 100)}% / ${Math.round((row.standin_rate ?? 0) * 100)}%`
  return (
    <tr id={row.request_id} aria-selected={selected} onClick={() => onChoose(row.request_id)}>
      <td>{clock(row.ts_ms)}</td>
      {withModel && <td className="model-cell" title={row.model_id ?? undefined}>{shortModel(row.model_id)}</td>}
      <td><span className={`pill ${tone}`}>{label}</span></td>
      <td>{number(row.prompt_tokens)}</td>
      <td>{duration(row.ttft_ms)}</td>
      <td>{row.decode_tok_s === null ? '–' : <b>{fixed(row.decode_tok_s, 1)}</b>}</td>
      <td>{hitLabel}</td>
      <td>{hasSSD ? gb(ssdBytes) : '–'}</td>
      <td>{row.thermal_worst ? <span className={`pill thermal ${thermalTone(row.thermal_worst)}`}>{row.thermal_worst}</span> : '–'}</td>
    </tr>
  )
}

const number = (value: number | null) => (value === null ? '–' : whole(value))

/** The first rows again, with those already scrolled to kept behind them. */
function joined(first: RequestList, before: RequestList): RequestList | null {
  const last = first.requests.at(-1)
  const at = before.requests.findIndex((row) => row.request_id === last?.request_id)
  return at < 0 ? null : { ...first, requests: [...first.requests, ...before.requests.slice(at + 1)], next: before.next }
}
