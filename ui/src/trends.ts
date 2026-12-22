// The setups, trends and comparisons of tools/stowaway_history.py, and how the
// two pages word them. A setup is a model with its HotRod budget and expert
// slots, or with the commit Stowaway was built from.

import { ask, duration, shortModel } from './history.ts'
import { fixed, gb, mb, percent, whole } from './format.ts'

type Measured = number | null

export interface Setup {
  id: string
  kind: 'set' | 'build'
  model_id: string
  hotrod?: Measured
  hotrod_budget?: Measured
  expert_slots?: Measured
  git_sha?: string
  replies: number
  decode_tok_s: number
  first_ms: number
  last_ms: number
}

export interface TrendDay {
  day: string
  ts_ms: number
  replies: number
  decode_tok_s: Measured
  prefill_tok_s: Measured
  ttft_ms: Measured
  prompt_tokens: Measured
  exact_hit_rate: Measured
  standin_rate: Measured
  miss_rate: Measured
  completion_tokens: Measured
  /** The HotRod budgets of that day, with commas between; null if unknown. */
  hotrod: string | null
  gpu_temp_c: Measured
}

export interface Slower {
  hotrod: Measured
  slots: Measured
  prompt: string
  measure: string
  before: number
  after: number
  change: string
}

export interface Trends { days: TrendDay[]; slower: Slower[]; compared: number; lately_ms: Measured }

export interface Side { replies: number; first_ms: Measured; last_ms: Measured; speeds: number[] | null }
export interface Measure {
  name: string
  better: 'higher' | 'lower' | ''
  a: Measured
  b: Measured
  /** False where the difference may be chance; null with too few replies to say. */
  clear: boolean | null
}
/** The days both sides ran, and the share of each side's replies from them. */
export interface Together { days: number; a: number; b: number }
export interface Comparison {
  a: Side
  b: Side
  /** Null where a side has no replies. */
  together: Together | null
  measures: Measure[]
  settings: { setting: string; A: string; B: string }[]
}

export type PromptSize = '' | 'short' | 'medium' | 'long'
export const PROMPT_SIZES: { id: PromptSize; label: string }[] = [
  { id: '', label: 'All prompts' }, { id: 'short', label: 'Under 8k' },
  { id: 'medium', label: '8k to 32k' }, { id: 'long', label: 'Over 32k' },
]

export const askSetups = (signal: AbortSignal) => ask<{ setups: Setup[] }>('setups', {}, signal)

export const askTrends = (chosen: { model: string; setup: string; prompt: PromptSize; days: number }, signal: AbortSignal) =>
  ask<Trends>('trends', {
    model: chosen.model, ...(chosen.setup && { setup: chosen.setup }), ...(chosen.prompt && { prompt: chosen.prompt }),
    ...(chosen.days > 0 && { days: String(chosen.days) }),
  }, signal)

export const askComparison = (a: string, b: string, prompt: PromptSize, signal: AbortSignal) =>
  ask<Comparison>('compare', { a, b, ...(prompt && { prompt }) }, signal)

/** What a setup's name is made of. */
export type SetupFacts = Pick<Setup, 'id' | 'model_id' | 'hotrod' | 'hotrod_budget' | 'expert_slots' | 'git_sha'> & { kind?: Setup['kind'] }

/** What sets a setup apart from the model's others. */
export function setupName(setup: SetupFacts): string {
  if (setup.kind === 'build') return `Build ${(setup.git_sha ?? '').slice(0, 8)}`
  const { hotrod, hotrod_budget: budget, expert_slots: slots } = setup
  const known = [
    hotrod === 0 ? 'HotRod off' : budget != null ? `HotRod ${budget}` : hotrod ? 'HotRod' : null,
    slots != null ? `${slots} slots` : null,
  ].filter((part) => part !== null)
  return known.length > 0 ? known.join(', ') : 'Settings not recorded'
}

export const modelsOf = (setups: Setup[]) => [...new Set(setups.map((setup) => setup.model_id))]

/**
 * What to compare first: the newest setup with the one most used beside it, of
 * the same model where there is one.
 */
export function firstPair(setups: Setup[]): { a: string; b: string } | null {
  const plain = setups.filter((setup) => setup.kind === 'set')
  const [newest, ...others] = plain
  if (!newest || others.length === 0) return null
  const same = others.filter((setup) => setup.model_id === newest.model_id)
  const other = (same.length > 0 ? same : others).reduce((most, setup) => (setup.replies > most.replies ? setup : most))
  return { a: other.id, b: newest.id }
}

export interface Wording { label: string; format: (value: number) => string; judged: boolean }

/** The measures the page shows, in this order. `judged`: more or less is plainly better. */
export const MEASURES: Record<string, Wording> = {
  decode_tok_s: { label: 'Writing speed', format: (value) => `${fixed(value, 1)} tok/s`, judged: true },
  prefill_tok_s: { label: 'Reading speed', format: (value) => `${fixed(value, 0)} tok/s`, judged: true },
  ttft_ms: { label: 'Wait for the first token', format: duration, judged: true },
  itl_p50_ms: { label: 'Usual gap between tokens', format: duration, judged: true },
  itl_p95_ms: { label: 'Slowest 5% of gaps', format: duration, judged: true },
  itl_max_ms: { label: 'Longest gap', format: duration, judged: true },
  exact_hit_rate: { label: 'Experts in memory', format: percent, judged: false },
  standin_rate: { label: 'HotRod stand-ins', format: percent, judged: false },
  miss_rate: { label: 'Experts read from the SSD', format: percent, judged: true },
  read_bytes_per_token: { label: 'SSD reads per token', format: mb, judged: true },
  footprint_bytes: { label: 'Memory in use', format: gb, judged: false },
  prompt_tokens: { label: 'Prompt', format: (value) => `${whole(value)} tokens`, judged: false },
  completion_tokens: { label: 'Reply', format: (value) => `${whole(value)} tokens`, judged: false },
}

export type Verdict = { text: string; tone: 'better' | 'worse' | 'same' }

/** How B stands to A. A difference that may be chance is said to be one. */
export function verdict({ name, a, b, better, clear }: Measure): Verdict | null {
  if (a === null || b === null) return null
  const share = name.endsWith('_rate')
  if (!share && a === 0) return null
  const text = share ? `${signed((b - a) * 100)} points` : `${signed((b / a - 1) * 100, 0)}%`
  if (clear === false) return { text: `${text}, may be chance`, tone: 'same' }
  if (!MEASURES[name]?.judged || better === '' || a === b || clear === null) return { text, tone: 'same' }
  return { text, tone: b > a === (better === 'higher') ? 'better' : 'worse' }
}

const signed = (value: number, places = 1) => {
  const text = fixed(Math.abs(value), places)
  return Number(text) === 0 ? text : `${value < 0 ? '−' : '+'}${text}`
}

/** Under half of a side's replies come from days the other side ran too. */
export const mostlyApart = (share: number) => share < 0.5

/** Why a difference may not be the settings' doing: the sides ran on other days. */
export function daysApart(together: Together | null): string | null {
  if (!together || !(mostlyApart(together.a) || mostlyApart(together.b))) return null
  const { days, a, b } = together
  const met = days === 0 ? 'A and B never ran on the same day.'
    : `A and B ran on the same day only ${days === 1 ? 'once' : `${days} times`}: ${
      a <= b ? `${Math.round(a * 100)}% of A's` : `${Math.round(b * 100)}% of B's`} replies are from ${days === 1 ? 'that day' : 'those days'}.`
  return `${met} Stowaway itself, or what was asked, may have made the difference. To be sure, run both on one day.`
}

/** The one sentence at the top of a comparison. */
export function headline(measures: Measure[], a: Side, b: Side, together: Together | null = null): string {
  if (a.replies === 0 || b.replies === 0) return 'One side has no replies with prompts of this size.'
  const speed = measures.find(({ name }) => name === 'decode_tok_s')
  if (!speed?.a || !speed.b) return 'Writing speed was not measured on both sides.'
  if (speed.clear === null) return 'Too few replies on one side to tell a difference from chance.'
  const change = Math.round((speed.b / speed.a - 1) * 100)
  if (!speed.clear || change === 0) return 'B writes about as fast as A.'
  const found = `${Math.abs(change)}% ${change > 0 ? 'faster' : 'slower'} than A`
  // What was seen on other days is no statement about the setups.
  return together?.days === 0 ? `B wrote ${found}, on other days.` : `B writes ${found}.`
}

/** Prompts of other sizes change speed by themselves. */
export function promptsDiffer(measures: Measure[]): boolean {
  const prompt = measures.find(({ name }) => name === 'prompt_tokens')
  return !!prompt?.a && !!prompt.b && Math.max(prompt.a, prompt.b) > 1.25 * Math.min(prompt.a, prompt.b)
}

const SETTINGS: Record<string, string> = {
  model_id: 'Model', quant: 'Quantization', manifest_sha256: 'Install', git_sha: 'Commit', git_dirty: 'Edited sources',
  build_uuid: 'Build', expert_slots: 'Expert slots a layer', hotrod: 'HotRod', hotrod_budget: 'HotRod budget',
  elastic_slots: 'Elastic slots', ram_target_bytes: 'Memory target', max_context: 'Longest context', kv_bits: 'KV bits',
  thinking: 'Thinking', reasoning_effort: 'Thinking effort', prompt_cache_mode: 'Prompt cache', sequences: 'At once',
  macos_version: 'macOS', env: 'Environment settings',
}
const YES_NO = new Set(['git_dirty', 'hotrod', 'elastic_slots'])

export const settingName = (name: string) => SETTINGS[name] ?? name

/** A side with several values has them all, with commas between. */
export function settingText(name: string, text: string): string {
  return text.split(', ').map((value) => {
    if (value === '-') return 'not recorded'
    if (YES_NO.has(name)) return value === '1' ? 'on' : 'off'
    return name.endsWith('_bytes') && Number(value) ? gb(Number(value)) : value
  }).join(', ')
}

export const dates = (first: Measured, last: Measured): string => {
  if (first === null || last === null) return ''
  const [from, to] = [first, last].map((ts) => new Date(ts).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }))
  return from === to ? from ?? '' : `${from} to ${to}`
}

export const setupTitle = (setup: Setup) => `${shortModel(setup.model_id)}, ${setupName(setup)}`

const PROMPT_WORDS: Record<string, string> = { '<8k': 'under 8k', '8-32k': 'of 8k to 32k', '>32k': 'over 32k' }

/** One finding of "what got slower lately", in words. */
export function slowerText({ hotrod, slots, prompt, measure, before, after, change }: Slower) {
  const wording = MEASURES[measure]
  const format = wording?.format ?? String
  return {
    what: wording?.label ?? measure,
    change: change.replace('-', '−'),
    detail: [`${format(before)} before, ${format(after)} now`, `prompts ${PROMPT_WORDS[prompt] ?? prompt}`,
      hotrod !== null && `HotRod ${hotrod}`, slots !== null && `${slots} slots`].filter(Boolean).join(' · '),
  }
}
