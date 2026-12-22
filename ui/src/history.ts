// The answers of tools/stowaway_history.py, and how the Requests page words them.
// Sizes are bytes, times milliseconds, and null means "not measured".

import type { SetupFacts } from './trends.ts'

type Measured = number | null

export type Status = 'completed' | 'cancelled' | 'failed'

export interface RequestRow {
  request_id: string
  ts_ms: number
  model_id: string | null
  status: Status
  finish_reason: string | null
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
  thermal_worst: string | null
}

export interface RequestList {
  requests: RequestRow[]
  total: number
  /** Asks for the rows after these; null at the end. */
  next: string | null
  models: { model_id: string; requests: number }[]
}

export interface FullRequest extends RequestRow {
  error_code: string | null
  error_phase: string | null
  prefill_tokens: Measured
  reasoning_tokens: Measured
  tool_calls: Measured
  queue_ms: Measured
  load_ms: Measured
  vision_ms: Measured
  prefill_ms: Measured
  decode_ms: Measured
  prefill_tok_s: Measured
  itl_p50_ms: Measured
  itl_p95_ms: Measured
  itl_max_ms: Measured
  itl_stalls: Measured
  evictions: Measured
  reloads: Measured
  prefetch_issued: Measured
  prefetch_used: Measured
  usage_entropy_bits: Measured
  churn: Measured
  demand_read_bytes: Measured
  prefetch_read_bytes: Measured
  load_p95_ms: Measured
  footprint_bytes: Measured
  swap_used_bytes: Measured
  power_source: string | null
  low_power_mode: Measured
}

export interface RunFacts {
  time: string | null
  quant: string | null
  git_sha: string | null
  git_dirty: Measured
  expert_slots: Measured
  hotrod: Measured
  hotrod_budget: Measured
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
  active_slots: Measured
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

export interface Filter { model: string; status: '' | Status; setup: SetupFacts | null }

export async function ask<Answer>(question: string, options: Record<string, string>, signal: AbortSignal): Promise<Answer> {
  const response = await fetch(`/history/${question}?${new URLSearchParams(options)}`, { signal })
  const answer = await response.json() as Answer & { error?: string }
  if (!response.ok) throw new Error(answer.error ?? 'The history could not be read.')
  return answer
}

export const askRequests = ({ model, status, setup }: Filter, before: string | null, signal: AbortSignal) =>
  ask<RequestList>('requests', {
    limit: '100', ...(model && { model }), ...(status && { status }), ...(setup && { setup: setup.id }), ...(before && { before }),
  }, signal)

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
