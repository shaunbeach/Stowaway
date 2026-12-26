import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { LayerMap, MetricChoice } from './LayerMap.tsx'
import { ShareBar } from './ShareBar.tsx'
import { celsius, fixed, gb, inMB, mb, percent, whole } from './format.ts'
import {
  againstUsual, askRequest, clock, dayName, duration, expertParts, itlBuckets, outcome, shortModel,
  stageGroups, timeParts, type ITLBucket, type LayerRow, type RequestInFull, type RunFacts,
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
  const stages = stageGroups(request.stages_ms)
  const experts = expertParts(request)
  const histogram = itlBuckets(request.itl_bucket_edges_ms, request.itl_bucket_counts)
  const compared = usual && againstUsual(request.decode_tok_s, usual.decode_tok_s)
  const rawStages = request.stages_ms
    ? Object.entries(request.stages_ms).filter(([, value]) => value > 0).sort((a, b) => b[1] - a[1])
    : []
  return (
    <aside className="card detail" aria-label="The chosen request">
      <header>
        <p className="note">{dayName(date, new Date())}, {clock(request.ts_ms)}</p>
        <h2 title={request.model_id ?? undefined}>{shortModel(request.model_id)}</h2>
        <span className={`pill ${tone}`}>{label}</span>
        {request.error_code && <span className="note"> {request.error_code}</span>}
        {(request.workspace || request.client) && (
          <p className="note">{[request.workspace, request.client].filter(Boolean).join(' · ')}</p>
        )}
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
      {stages.length > 0 && (
        <section>
          <h3>Engine stages</h3>
          <ShareBar label="Engine stages" parts={stages} format={duration} />
          {rawStages.length > 0 && (
            <details className="stage-raw">
              <summary>All {rawStages.length} stages</summary>
              <dl className="facts">
                {rawStages.map(([name, value]) => (
                  <div key={name}><dt>{name}</dt><dd>{duration(value)}</dd></div>
                ))}
              </dl>
            </details>
          )}
        </section>
      )}
      {experts.length > 0 && (
        <section><h3>Where its experts were</h3><ShareBar label="Expert lookups" parts={experts} format={percent} /></section>
      )}
      <Facts title="Tokens" facts={[
        request.prompt_tokens !== null && ['Prompt', whole(request.prompt_tokens)],
        request.cached_tokens !== null && ['Reused from the last turn', whole(request.cached_tokens)],
        !!request.cache_tier && ['Prompt cache tier', request.cache_tier],
        request.prefill_tokens !== null && ['Read again', whole(request.prefill_tokens)],
        request.prefill_tok_s !== null && ['Reading speed', `${fixed(request.prefill_tok_s, 0)} tok/s`],
        request.first_content_ms !== undefined && request.first_content_ms !== null
          && ['First answer token', duration(request.first_content_ms)],
        request.completion_tokens !== null && ['Reply', whole(request.completion_tokens)],
        !!request.reasoning_tokens && ['Of that, thinking', whole(request.reasoning_tokens)],
      ]} />
      <section>
        <h3>Smoothness</h3>
        <dl className="facts">
          {request.itl_p50_ms !== null && <div><dt>Usual gap (p50)</dt><dd>{duration(request.itl_p50_ms)}</dd></div>}
          {request.itl_p95_ms !== null && <div><dt>Slowest 5% (p95)</dt><dd>{duration(request.itl_p95_ms)}</dd></div>}
          {request.itl_p99_ms !== undefined && request.itl_p99_ms !== null && (
            <div><dt>Slowest 1% (p99)</dt><dd>{duration(request.itl_p99_ms)}</dd></div>
          )}
          {request.itl_max_ms !== null && <div><dt>Longest gap</dt><dd>{duration(request.itl_max_ms)}</dd></div>}
          {request.itl_stalls !== null && <div><dt>Stalls ≥ 500 ms</dt><dd>{whole(request.itl_stalls)}</dd></div>}
        </dl>
        {histogram.length > 0 && <ITLHistogram buckets={histogram} />}
      </section>
      {layers.length > 0 && <LayerSection rows={layers} slotsPerLayer={run?.slots_per_layer ?? null} />}
      <Facts title="SSD and expert cache" facts={[
        request.demand_read_bytes !== null && ['Read on demand', gb(request.demand_read_bytes)],
        request.prefetch_read_bytes !== null && ['Read ahead', gb(request.prefetch_read_bytes)],
        request.load_exposed_ms !== undefined && request.load_exposed_ms !== null
          && ['Exposed SSD wait', duration(request.load_exposed_ms)],
        request.load_p95_ms !== null && ['Miss batch p95', duration(request.load_p95_ms)],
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
        !!heat?.gpu_power_w && ['GPU power, mean', `${fixed(heat.gpu_power_w, 1)} W`],
        request.power_source !== null && ['Power', request.power_source === 'ac' ? 'Mains' : capital(request.power_source)],
        !!request.low_power_mode && ['Low Power Mode', 'On'],
      ]} />
      {run && <Facts title="How the server was set up" facts={runFacts(run)} />}
      {!!request.backfilled && (
        <p className="note aside">From an old log, which did not have token gaps or each layer's figures.</p>
      )}
    </aside>
  )
}

function runFacts(run: RunFacts): Fact[] {
  const levers = [
    run.hotrod_knapsack ? 'knapsack' : null,
    run.hotrod_regret_promote ? 'regret' : null,
    run.hotrod_ghost_lfu ? 'ghost-LFU' : null,
    run.hotrod_prefill_seed ? 'prefill-seed' : null,
    run.hotrod_byte_scale ? 'byte-scale' : null,
  ].filter(Boolean)
  return [
    run.hotrod !== null && ['HotRod', run.hotrod
      ? `${run.hotrod_budget ?? 'unbounded'}${run.hotrod_min_rank !== undefined && run.hotrod_min_rank !== null ? ` (rank ≥ ${run.hotrod_min_rank})` : ''}`
      : 'Off'],
    levers.length > 0 && ['HotRod levers', levers.join(', ')],
    (run.base_expert_slots !== undefined && run.base_expert_slots !== null)
      ? ['Expert slots (base / max)', `${whole(run.base_expert_slots)} / ${whole(run.expert_slots ?? run.base_expert_slots)}`]
      : run.expert_slots !== null && ['Expert slots a layer', whole(run.expert_slots)],
    !!run.slot_layout && ['Slot layout', run.slot_layout],
    run.ram_target_bytes !== null && ['Memory target', gb(run.ram_target_bytes)],
    run.reasoning_effort !== null && ['Thinking effort', capital(run.reasoning_effort)],
    run.quant !== null && ['Quantization', run.quant],
    run.git_sha !== null && ['Build', run.git_sha.slice(0, 8) + (run.git_dirty ? ', edited' : '')],
  ]
}

function ITLHistogram({ buckets }: { buckets: ITLBucket[] }) {
  const peak = Math.max(...buckets.map((b) => b.count), 1)
  return (
    <div className="itl-hist" role="img" aria-label="Inter-token latency histogram">
      {buckets.map((bucket) => (
        <div key={bucket.label} className="itl-bin"
          title={`${bucket.label} ms: ${whole(bucket.count)} tokens (${percent(bucket.share)})`}>
          <span className="itl-bar-wrap">
            <i className={bucket.stall ? 'itl-bar stall' : 'itl-bar'}
              style={{ height: `${Math.max(4, Math.round((bucket.count / peak) * 100))}%` }} />
          </span>
          <em>{bucket.label}</em>
        </div>
      ))}
    </div>
  )
}

const capital = (word: string) => word.charAt(0).toUpperCase() + word.slice(1)

function LayerSection({ rows, slotsPerLayer }: { rows: LayerRow[]; slotsPerLayer: number[] | null }) {
  const [metric, setMetric] = useState<Metric>('exact_hit_rate')
  const layers = useMemo(() => {
    const fallbackMax = rows.reduce((best, row) => Math.max(best, row.active_slots ?? 0), 0)
    return rows.map((row): Layer => ({
      index: row.layer, type: '',
      exactHitRate: exactHitRate({
        exactHits: row.exact_hits ?? 0, standIns: row.hotrod_standins ?? 0, misses: row.misses ?? 0,
      }),
      misses: row.misses ?? 0, standIns: row.hotrod_standins ?? 0,
      slots: row.active_slots,
      fullSlots: slotsPerLayer?.[row.layer] ?? fallbackMax,
    }))
  }, [rows, slotsPerLayer])
  const most = Math.max(0, ...layers.map((layer) => (metric === 'misses' ? layer.misses : layer.standIns)))
  return (
    <section>
      <h3>Each layer</h3>
      <MetricChoice metric={metric} onChoose={setMetric} />
      <LayerMap layers={layers} metric={metric} most={most} compact />
      <details className="layer-details">
        <summary>Layer table ({rows.length} layers)</summary>
        <div className="table-box detail-table">
          <table>
            <thead>
              <tr>
                <th>L</th><th>Hit</th><th>Stand-in</th><th>Miss</th><th>Demand</th><th>Prefetch</th><th>Distinct</th><th>Churn</th><th>Slots</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => {
                const hit = exactHitRate({
                  exactHits: row.exact_hits ?? 0, standIns: row.hotrod_standins ?? 0, misses: row.misses ?? 0,
                })
                const full = slotsPerLayer?.[row.layer]
                return (
                  <tr key={row.layer}>
                    <td>{row.layer}</td>
                    <td>{hit === null ? '–' : percent(hit)}</td>
                    <td>{row.hotrod_standins === null ? '–' : whole(row.hotrod_standins)}</td>
                    <td>{row.misses === null ? '–' : whole(row.misses)}</td>
                    <td>{row.demand_read_bytes === undefined || row.demand_read_bytes === null ? '–' : `${fixed(inMB(row.demand_read_bytes), 1)}M`}</td>
                    <td>{row.prefetch_read_bytes === undefined || row.prefetch_read_bytes === null ? '–' : `${fixed(inMB(row.prefetch_read_bytes), 1)}M`}</td>
                    <td>{row.distinct_experts === undefined || row.distinct_experts === null ? '–' : whole(row.distinct_experts)}</td>
                    <td>{row.churn === undefined || row.churn === null ? '–' : percent(row.churn)}</td>
                    <td>{row.active_slots === null ? '–' : full ? `${row.active_slots}/${full}` : row.active_slots}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  )
}
