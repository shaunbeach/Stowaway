// The answers of tools/stowaway_history.py, and how the Requests page words them.
// Sizes are bytes, times milliseconds, and null means "not measured".

import type { SetupFacts } from './trends.ts'

type Measured = number | null

export type Status = 'completed' | 'cancelled' | 'failed'
export type CacheTier = 'live' | 'ram' | 'disk' | 'none'
export type SortBy = 'ts_ms' | 'decode_tok_s' | 'ttft_ms' | 'prompt_tokens' | 'standin_rate' | 'ssd_read_bytes' | 'thermal_worst'
export type SortDir = 'desc' | 'asc'
export type DatePreset = 'today' | '24h' | '7d' | '30d' | 'all' | 'custom'
export type GroupBy = 'day' | 'run' | 'flat'

export interface RequestRow {
  request_id: string
  run_id?: string | null
  ts_ms: number
  started_ts_ms?: Measured
  model_id: string | null
  status: Status
  finish_reason: string | null
  error_code?: string | null
  backfilled: Measured
  prompt_tokens: Measured
  cached_tokens: Measured
  completion_tokens: Measured
  ttft_ms: Measured
  total_ms: Measured
  decode_tok_s: Measured
  exact_hit_rate: Measured
  standin_rate: Measured
  miss_rate: Measured
  demand_read_bytes?: Measured
  prefetch_read_bytes?: Measured
  cache_tier?: string | null
  workspace?: string | null
  client?: string | null
  thermal_worst: string | null
  server_id?: string | null
  hotrod?: Measured
  hotrod_budget?: Measured
  git_sha?: string | null
}

export interface RequestSummary {
  count: number
  completed: number
  prompt_tokens: number
  completion_tokens: number
  decode_tok_s_p50: Measured
  decode_tok_s_p95: Measured
  ttft_ms_p50: Measured
  ttft_ms_p95: Measured
  exact_hit_rate: Measured
  standin_rate: Measured
  miss_rate: Measured
  ssd_demand_bytes: number
  ssd_prefetch_bytes: number
  ssd_total_gb: number
}

export interface RunFacet {
  run_id: string
  server_id: string | null
  model_id: string | null
  hotrod: Measured
  hotrod_budget: Measured
  git_sha: string | null
  first_ms: Measured
  last_ms: Measured
  requests: number
}

export interface RequestFacets {
  runs: RunFacet[]
  hotrod_budgets: { budget: string; requests: number }[]
  cache_tiers: string[]
  workspaces: string[]
}

export interface RequestList {
  requests: RequestRow[]
  total: number
  summary?: RequestSummary
  /** Asks for the rows after these; null at the end. */
  next: string | null
  models: { model_id: string; requests: number }[]
  facets?: RequestFacets
}

export interface FullRequest extends RequestRow {
  error_code: string | null
  error_phase: string | null
  prefill_tokens: Measured
  reasoning_tokens: Measured
  tool_calls: Measured
  queue_ms: Measured
  load_ms: Measured
  prepare_ms?: Measured
  cache_lookup_ms?: Measured
  vision_ms: Measured
  prefill_ms: Measured
  first_content_ms?: Measured
  decode_ms: Measured
  prefill_tok_s: Measured
  itl_count?: Measured
  itl_p50_ms: Measured
  itl_p95_ms: Measured
  itl_p99_ms?: Measured
  itl_max_ms: Measured
  itl_stalls: Measured
  itl_bucket_edges_ms?: number[] | null
  itl_bucket_counts?: number[] | null
  evictions: Measured
  reloads: Measured
  prefetch_issued: Measured
  prefetch_used: Measured
  usage_entropy_bits: Measured
  churn: Measured
  demand_read_bytes: Measured
  prefetch_read_bytes: Measured
  load_p50_ms?: Measured
  load_p95_ms: Measured
  load_p99_ms?: Measured
  load_exposed_ms?: Measured
  stages_ms?: Record<string, number> | null
  footprint_bytes: Measured
  kv_bytes?: Measured
  expert_cache_bytes?: Measured
  swap_used_bytes: Measured
  pressure?: string | null
  thermal_start?: string | null
  power_source: string | null
  low_power_mode: Measured
}

export interface RunFacts {
  run_id?: string | null
  server_id?: string | null
  server_started_ts_ms?: Measured
  time: string | null
  quant: string | null
  git_sha: string | null
  git_dirty: Measured
  expert_slots: Measured
  base_expert_slots?: Measured
  slot_layout?: string | null
  slots_per_layer?: number[] | null
  hotrod: Measured
  hotrod_budget: Measured
  hotrod_min_rank?: Measured
  hotrod_knapsack?: Measured
  hotrod_regret_promote?: Measured
  hotrod_ghost_lfu?: Measured
  hotrod_prefill_seed?: Measured
  hotrod_prefetch_gate_threshold?: Measured
  hotrod_byte_scale?: Measured
  elastic_slots: Measured
  ram_target_bytes: Measured
  max_context: Measured
  kv_bits: Measured
  thinking: string | null
  reasoning_effort: string | null
}

export interface LayerRow {
  layer: number
  exact_hits: Measured
  hotrod_standins: Measured
  misses: Measured
  demand_read_bytes?: Measured
  prefetch_read_bytes?: Measured
  active_slots: Measured
  distinct_experts?: Measured
  usage_entropy_bits?: Measured
  churn?: Measured
}

export interface RequestInFull {
  request: FullRequest
  run: RunFacts | null
  layers: LayerRow[]
  /** From the samples taken while it ran; null without any. */
  heat: { cpu_temp_c: Measured; gpu_temp_c: Measured; gpu_power_w: Measured } | null
  /** The middle of the replies like it before it; null when there are few. */
  usual: { decode_tok_s: Measured; ttft_ms: Measured; replies: number } | null
}

export interface Filter {
  model: string
  status: '' | Status
  setup: SetupFacts | null
  datePreset: DatePreset
  fromDate: string
  toDate: string
  runId: string
  hotrodBudget: string
  cacheTier: '' | CacheTier
  workspace: string
  q: string
  sortBy: SortBy
  sortDir: SortDir
}

export function defaultFilter(of: SetupFacts | null = null): Filter {
  return {
    model: of?.model_id ?? '',
    status: '',
    setup: of,
    datePreset: 'all',
    fromDate: '',
    toDate: '',
    runId: '',
    hotrodBudget: '',
    cacheTier: '',
    workspace: '',
    q: '',
    sortBy: 'ts_ms',
    sortDir: 'desc',
  }
}

export function dateRange(
  preset: DatePreset,
  fromDate: string,
  toDate: string,
  now = new Date(),
): { from_ts?: string; to_ts?: string } {
  const nowMs = now.getTime()
  if (preset === 'all') return {}
  if (preset === 'today') {
    const start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
    return { from_ts: String(start) }
  }
  if (preset === '24h') return { from_ts: String(nowMs - 86_400_000) }
  if (preset === '7d') return { from_ts: String(nowMs - 7 * 86_400_000) }
  if (preset === '30d') return { from_ts: String(nowMs - 30 * 86_400_000) }
  const bounds: { from_ts?: string; to_ts?: string } = {}
  if (fromDate) {
    const ms = new Date(`${fromDate}T00:00:00`).getTime()
    if (Number.isFinite(ms)) bounds.from_ts = String(ms)
  }
  if (toDate) {
    const ms = new Date(`${toDate}T23:59:59.999`).getTime()
    if (Number.isFinite(ms)) bounds.to_ts = String(ms)
  }
  return bounds
}

export function requestQueryParams(filter: Filter, before: string | null, now = new Date()): Record<string, string> {
  const range = dateRange(filter.datePreset, filter.fromDate, filter.toDate, now)
  const q = filter.q.trim()
  return {
    limit: '100',
    ...(filter.model && { model: filter.model }),
    ...(filter.status && { status: filter.status }),
    ...(filter.setup && { setup: filter.setup.id }),
    ...(range.from_ts && { from_ts: range.from_ts }),
    ...(range.to_ts && { to_ts: range.to_ts }),
    ...(filter.runId && { run_id: filter.runId }),
    ...(filter.hotrodBudget && { hotrod_budget: filter.hotrodBudget }),
    ...(filter.cacheTier && { cache_tier: filter.cacheTier }),
    ...(filter.workspace && { workspace: filter.workspace }),
    ...(q && { q }),
    ...(filter.sortBy !== 'ts_ms' && { sort_by: filter.sortBy }),
    ...(filter.sortDir !== 'desc' && { sort_dir: filter.sortDir }),
    ...(before && { before }),
  }
}

export async function ask<Answer>(question: string, options: Record<string, string>, signal: AbortSignal): Promise<Answer> {
  const response = await fetch(`/history/${question}?${new URLSearchParams(options)}`, { signal })
  const answer = await response.json() as Answer & { error?: string }
  if (!response.ok) throw new Error(answer.error ?? 'The history could not be read.')
  return answer
}

export const askRequests = (filter: Filter, before: string | null, signal: AbortSignal) =>
  ask<RequestList>('requests', requestQueryParams(filter, before), signal)

export const askRequest = (id: string, signal: AbortSignal) => ask<RequestInFull>('request', { id }, signal)

/** The rows under the day they fell on, both newest first. */
export function byDay(rows: RequestRow[], now = new Date()): { day: string; rows: RequestRow[] }[] {
  const days: { day: string; rows: RequestRow[] }[] = []
  for (const row of rows) {
    const day = dayName(new Date(row.ts_ms), now)
    const last = days.at(-1)
    if (last?.day === day) last.rows.push(row)
    else days.push({ day, rows: [row] })
  }
  return days
}

/** The rows grouped by their server run, preserving row order. */
export function byRun(rows: RequestRow[]): { key: string; label: string; rows: RequestRow[] }[] {
  const groups: { key: string; label: string; rows: RequestRow[] }[] = []
  const byKey = new Map<string, { key: string; label: string; rows: RequestRow[] }>()
  for (const row of rows) {
    const key = row.run_id ?? 'unknown'
    let group = byKey.get(key)
    if (!group) {
      const budget = row.hotrod === 0 ? 'HotRod off'
        : row.hotrod_budget !== undefined && row.hotrod_budget !== null ? `HotRod ${row.hotrod_budget}`
        : row.hotrod === 1 ? 'HotRod unbounded' : ''
      const sha = row.git_sha ? row.git_sha.slice(0, 7) : ''
      const label = [shortModel(row.model_id), budget, sha, key.slice(0, 8)].filter(Boolean).join(' · ')
      group = { key, label, rows: [] }
      byKey.set(key, group)
      groups.push(group)
    }
    group.rows.push(row)
  }
  return groups
}

export function dayName(day: Date, now: Date): string {
  const midnight = (date: Date) => new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime()
  const ago = Math.round((midnight(now) - midnight(day)) / 86_400_000)
  if (ago === 0) return 'Today'
  if (ago === 1) return 'Yesterday'
  return day.toLocaleDateString('en-US', {
    weekday: 'long', month: 'long', day: 'numeric', ...(day.getFullYear() !== now.getFullYear() && { year: 'numeric' }),
  })
}

export const clock = (ts: number) =>
  new Date(ts).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })

/** Every install here ends in its bit width, which tells none of them apart. */
export const shortModel = (id: string | null) => (id ?? 'Unknown model').replace(/_\d+-Bit$/i, '')

export type Tone = 'good' | 'plain' | 'warning' | 'critical'

export function outcome({ status, finish_reason }: Pick<RequestRow, 'status' | 'finish_reason'>): { label: string; tone: Tone } {
  if (status === 'failed') return { label: 'Failed', tone: 'critical' }
  if (status === 'cancelled') return { label: 'Stopped', tone: 'warning' }
  if (finish_reason === 'length') return { label: 'Cut off', tone: 'warning' }
  if (finish_reason === 'tool_calls') return { label: 'Tool call', tone: 'plain' }
  return { label: 'Answered', tone: 'good' }
}

export function thermalTone(level: string | null | undefined): Tone {
  if (level === 'nominal') return 'good'
  if (level === 'moderate') return 'warning'
  if (level === 'heavy' || level === 'trapping' || level === 'sleeping') return 'critical'
  return 'plain'
}

export function duration(ms: Measured): string {
  if (ms === null) return '–'
  if (ms < 1000) return `${Math.round(ms)} ms`
  if (ms < 59_950) return `${(ms / 1000).toFixed(1)} s`
  const seconds = Math.round(ms / 1000)
  const [hours, minutes] = [Math.floor(seconds / 3600), Math.floor((seconds % 3600) / 60)]
  return hours > 0 ? `${hours} h ${minutes} min` : `${minutes} min ${seconds % 60} s`
}

export interface Part { name: string; value: number; tone: string }

/** Where a request's time went. Empty when that was not measured. */
export function timeParts(request: FullRequest): Part[] {
  const { queue_ms, load_ms, vision_ms, prefill_ms, decode_ms, total_ms } = request
  if (prefill_ms === null && decode_ms === null) return []
  const parts = [
    { name: 'Waiting', value: queue_ms ?? 0, tone: 'rest' },
    { name: 'Loading the model', value: load_ms ?? 0, tone: 'four' },
    { name: 'Looking at images', value: vision_ms ?? 0, tone: 'two' },
    { name: 'Reading the prompt', value: prefill_ms ?? 0, tone: 'three' },
    { name: 'Writing', value: decode_ms ?? 0, tone: 'one' },
  ]
  const known = parts.reduce((sum, part) => sum + part.value, 0)
  const other = { name: 'Everything else', value: Math.max(0, (total_ms ?? 0) - known), tone: 'rest' }
  // Under half a percent is a sliver nobody can see or act on.
  return [...parts, other].filter((part) => part.value > Math.max(known, total_ms ?? 0) * 0.005)
}

/** Groups the 16 engine `stages_ms` keys into 4 stacked-bar buckets (excluding the outer `layer_body` envelope). */
export function stageGroups(stages: Record<string, number> | null | undefined): Part[] {
  if (!stages) return []
  const sum = (keys: string[]) => keys.reduce((total, key) => total + Math.max(0, stages[key] ?? 0), 0)
  const parts: Part[] = [
    { name: 'GPU compute', value: sum(['attention_encode', 'experts_encode', 'head', 'head_fused', 'embed', 'ngram_gather']), tone: 'one' },
    { name: 'Router & wait', value: sum(['router_wait', 'router_readback', 'cache_plan']), tone: 'two' },
    { name: 'SSD load', value: sum(['ssd_queue', 'ssd_load']), tone: 'three' },
    { name: 'Sampling & other', value: sum(['step_setup', 'sampling', 'token_callback', 'loop_other']), tone: 'rest' },
  ]
  const total = parts.reduce((acc, p) => acc + p.value, 0)
  if (total <= 0) return []
  return parts.filter((part) => part.value > total * 0.005)
}

export interface ITLBucket { label: string; count: number; share: number; stall: boolean }

/** Formats the `itl` histogram buckets, trimming leading and trailing empty bins. */
export function itlBuckets(
  edges: number[] | null | undefined,
  counts: number[] | null | undefined,
): ITLBucket[] {
  if (!edges || !counts || counts.length === 0) return []
  const total = counts.reduce((sum, n) => sum + n, 0)
  if (total <= 0) return []
  const edgeText = (ms: number) => (ms >= 1000 ? `${ms / 1000}s` : `${ms}`)
  const all: ITLBucket[] = counts.map((count, index) => {
    const low = index === 0 ? 0 : edges[index - 1] ?? 0
    const high = index < edges.length ? edges[index]! : null
    const label = high === null ? `≥${edgeText(low)}`
      : index === 0 ? `<${edgeText(high)}`
      : `${edgeText(low)}–${edgeText(high)}`
    return { label, count, share: count / total, stall: low >= 500 }
  })
  const first = all.findIndex((b) => b.count > 0)
  let last = all.length - 1
  while (last > first && all[last]!.count === 0) last -= 1
  return all.slice(Math.max(0, first), last + 1)
}

/** Where the experts came from, as shares. */
export function expertParts({ exact_hit_rate, standin_rate, miss_rate }: RequestRow): Part[] {
  if (exact_hit_rate === null) return []
  return [
    { name: 'In memory', value: exact_hit_rate, tone: 'one' },
    { name: 'HotRod stand-in', value: standin_rate ?? 0, tone: 'two' },
    { name: 'Read from the SSD', value: miss_rate ?? 0, tone: 'three' },
  ]
}

/** How a speed compares with the usual one; null when they are about the same. */
export function againstUsual(speed: Measured, usual: Measured | undefined): { text: string; slower: boolean } | null {
  if (!speed || !usual) return null
  const change = Math.round((speed / usual - 1) * 100)
  if (Math.abs(change) < 5) return null
  return { text: `${Math.abs(change)}% ${change < 0 ? 'slower' : 'faster'} than usual`, slower: change < 0 }
}

/** The share of the prompt that did not have to be read again. */
export const cachedShare = ({ prompt_tokens, cached_tokens }: Pick<RequestRow, 'prompt_tokens' | 'cached_tokens'>) =>
  prompt_tokens && cached_tokens !== null ? cached_tokens / prompt_tokens : null
