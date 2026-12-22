import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { LayerMap, MetricChoice } from './LayerMap.tsx'
import { ShareBar } from './ShareBar.tsx'
import { celsius, fixed, gb, mb, percent, whole } from './format.ts'
import {
  againstUsual, askRequest, clock, dayName, duration, expertParts, outcome, shortModel, timeParts,
  type LayerRow, type RequestInFull,
} from './history.ts'
import type { Layer, Metric } from './layers.ts'
import { exactHitRate } from './totals.ts'

export function RequestDetail({ id }: { id: string }) {
  const [full, setFull] = useState<RequestInFull | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    const abort = new AbortController()
    askRequest(id, abort.signal).then((answer) => { setFull(answer); setError(null) },
      (problem: Error) => { if (!abort.signal.aborted) setError(problem.message) })
    return () => abort.abort()
  }, [id])
  if (error) return <aside className="card detail"><p className="problem" role="alert">{error}</p></aside>
  // The one before stays until this one is here, so nothing blinks.
  if (!full) return <aside className="card detail" aria-busy="true" />
  return <Detail full={full} />
}

type Fact = [name: string, value: ReactNode] | false

function Facts({ title, facts }: { title: string; facts: Fact[] }) {
  const known = facts.filter((fact) => fact !== false)
  if (known.length === 0) return null
  return (
    <section>
      <h3>{title}</h3>
      <dl className="facts">{known.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
    </section>
  )
}

function Detail({ full: { request, run, layers, usual, heat } }: { full: RequestInFull }) {
  const { label, tone } = outcome(request)
  const date = new Date(request.ts_ms)
  const time = timeParts(request)
  const experts = expertParts(request)
  const compared = usual && againstUsual(request.decode_tok_s, usual.decode_tok_s)
  return (
    <aside className="card detail" aria-label="The chosen request">
      <header>
        <p className="note">{dayName(date, new Date())}, {clock(request.ts_ms)}</p>
        <h2 title={request.model_id ?? undefined}>{shortModel(request.model_id)}</h2>
        <span className={`pill ${tone}`}>{label}</span>
        {request.error_code && <span className="note"> {request.error_code}</span>}
      </header>
      <div className="big">
        <div>
          <p className="figure">{request.decode_tok_s === null ? '–' : fixed(request.decode_tok_s, 1)} <small>tok/s</small></p>
          {compared ? <p className={compared.slower ? 'note slower' : 'note faster'}
            title={`Against the middle of ${usual.replies} earlier replies with a prompt of about this size`}>
            <span aria-hidden="true">{compared.slower ? '▼' : '▲'}</span> {compared.text}</p>
            : <p className="note">{usual ? 'About as fast as usual' : 'Writing speed'}</p>}
        </div>
        <div>
          <p className="figure">{duration(request.total_ms)}</p>
          <p className="note">First token after {duration(request.ttft_ms)}</p>
        </div>
      </div>
      {time.length > 0 && (
        <section><h3>Where the time went</h3><ShareBar label="Time" parts={time} format={duration} /></section>
      )}
      {experts.length > 0 && (
        <section><h3>Where its experts were</h3><ShareBar label="Expert lookups" parts={experts} format={percent} /></section>
      )}
      <Facts title="Tokens" facts={[
        request.prompt_tokens !== null && ['Prompt', whole(request.prompt_tokens)],
        request.cached_tokens !== null && ['Reused from the last turn', whole(request.cached_tokens)],
        request.prefill_tokens !== null && ['Read again', whole(request.prefill_tokens)],
        request.prefill_tok_s !== null && ['Reading speed', `${fixed(request.prefill_tok_s, 0)} tok/s`],
        request.completion_tokens !== null && ['Reply', whole(request.completion_tokens)],
        !!request.reasoning_tokens && ['Of that, thinking', whole(request.reasoning_tokens)],
      ]} />
      <Facts title="Smoothness" facts={[
        request.itl_p50_ms !== null && ['Usual gap between tokens', duration(request.itl_p50_ms)],
        request.itl_p95_ms !== null && ['Slowest 5% took over', duration(request.itl_p95_ms)],
        request.itl_max_ms !== null && ['Longest gap', duration(request.itl_max_ms)],
        request.itl_stalls !== null && ['Stalls over half a second', whole(request.itl_stalls)],
      ]} />
      {layers.length > 0 && <LayerSection rows={layers} />}
      <Facts title="SSD and expert cache" facts={[
        request.demand_read_bytes !== null && ['Read on demand', gb(request.demand_read_bytes)],
        request.prefetch_read_bytes !== null && ['Read ahead', gb(request.prefetch_read_bytes)],
        request.prefetch_issued !== null && request.prefetch_used !== null
          && ['Read ahead and used', `${whole(request.prefetch_used)} of ${whole(request.prefetch_issued)}`],
        request.evictions !== null && ['Experts pushed out', whole(request.evictions)],
        request.reloads !== null && ['Read in again', whole(request.reloads)],
        request.churn !== null && ['New experts each token', percent(request.churn)],
      ]} />
      <Facts title="The Mac" facts={[
        request.footprint_bytes !== null && ['Memory in use', gb(request.footprint_bytes)],
        request.swap_used_bytes !== null && ['Swap', mb(request.swap_used_bytes)],
        request.thermal_worst !== null && ['Heat, at worst', capital(request.thermal_worst)],
        !!heat?.gpu_temp_c && ['GPU, at its hottest', celsius(heat.gpu_temp_c)],
        !!heat?.cpu_temp_c && ['CPU, at its hottest', celsius(heat.cpu_temp_c)],
        request.power_source !== null && ['Power', request.power_source === 'ac' ? 'Mains' : capital(request.power_source)],
        !!request.low_power_mode && ['Low Power Mode', 'On'],
      ]} />
      {run && <Facts title="How the server was set up" facts={[
        run.hotrod !== null && ['HotRod', run.hotrod ? run.hotrod_budget ?? 'default budget' : 'Off'],
        run.expert_slots !== null && ['Expert slots a layer', whole(run.expert_slots)],
        run.ram_target_bytes !== null && ['Memory target', gb(run.ram_target_bytes)],
        run.reasoning_effort !== null && ['Thinking effort', capital(run.reasoning_effort)],
        run.quant !== null && ['Quantization', run.quant],
        run.git_sha !== null && ['Build', run.git_sha.slice(0, 8) + (run.git_dirty ? ', edited' : '')],
      ]} />}
      {!!request.backfilled && (
        <p className="note aside">From an old log, which did not have token gaps or each layer's figures.</p>
      )}
    </aside>
  )
}

const capital = (word: string) => word.charAt(0).toUpperCase() + word.slice(1)

function LayerSection({ rows }: { rows: LayerRow[] }) {
  const [metric, setMetric] = useState<Metric>('exact_hit_rate')
  const layers = useMemo(() => rows.map((row): Layer => ({
    index: row.layer, type: '',
    exactHitRate: exactHitRate({
      exactHits: row.exact_hits ?? 0, standIns: row.hotrod_standins ?? 0, misses: row.misses ?? 0,
    }),
    misses: row.misses ?? 0, standIns: row.hotrod_standins ?? 0,
    slots: row.active_slots, fullSlots: Math.max(...rows.map((other) => other.active_slots ?? 0)),
  })), [rows])
  const most = Math.max(0, ...layers.map((layer) => (metric === 'misses' ? layer.misses : layer.standIns)))
  return (
    <section>
      <h3>Each layer</h3>
      <MetricChoice metric={metric} onChoose={setMetric} />
      <LayerMap layers={layers} metric={metric} most={most} compact />
    </section>
  )
}
