// What the Explore page shows: the answer of `stowaway_history.py explore`, the
// words for it, and where its marks go.

import { ask } from './history.ts'
import { fixed, percent } from './format.ts'
import { HEAT } from './mac.ts'
import { mostlyApart, type PromptSize, type Setup } from './trends.ts'

type Measured = number | null

export interface SetupPoint {
  id: string
  model_id: string
  hotrod: Measured
  hotrod_budget: Measured
  expert_slots: Measured
  replies: number
  decode_tok_s: number
  /** The middle half of its replies lies between these speeds. */
  quarters: [number, number]
  standin_rate: Measured
  read_bytes_per_token: Measured
  /** The share of its replies from days HotRod off ran too; null where it never ran. */
  beside_off: Measured
}

export interface HeatLevel {
  level: string
  replies: number
  /** Null where there are too few replies to say. */
  decode_tok_s: Measured
}

export interface HotRodSetting { hotrod: Measured; hotrod_budget: Measured }

/** Hottest against coolest, as a share, and the range chance leaves it in. */
export interface Difference { change: number; low: number; high: number; replies: number }

export interface HeatAnswer {
  /** `off`: the share of the level's replies with HotRod off. */
  levels: (HeatLevel & { off: number })[]
  settings: (HotRodSetting & { levels: HeatLevel[] })[]
  together: Difference | null
  held: Difference | null
}

export interface WaitGroup {
  from: number
  to: Measured
  replies: number
  p50_ms: number
  p95_ms: Measured
  p99_ms: Measured
  of_replies: number
  of_waiting: number
}

export type WaitsBy = 'read' | 'prompt'
export type LayerFitStatus = 'tight' | 'spare' | 'balanced'

export interface LayerFitRow {
  layer: number
  slots: Measured
  effective_experts: Measured
  pressure: Measured
  demand_share: Measured
  demand_ratio: Measured
  miss_rate: Measured
  standin_rate: Measured
  churn: Measured
  entropy_sd: Measured
  status: LayerFitStatus
}

export interface LayoutFitScope {
  replies: number
  runs: number
  num_layers: number
  stability_r: Measured
  stability_p10: Measured
  run_stability_r: Measured
  demand_cv: Measured
  top5_demand_share: Measured
  layers: LayerFitRow[]
}

export interface LayoutFitEntry {
  layout: string
  all: LayoutFitScope
  decode: LayoutFitScope | null
}

export interface LayoutFitDay { day: string; replies: number; runs: number }

export interface RunLaunchConfig {
  ram_gb: Measured
  prompt_cache_ram_mib: Measured
  hotrod: Measured
  hotrod_budget: Measured
  hotrod_min_rank: Measured
  reasoning_budget: Measured
  reasoning_budget_message: string | null
  no_mmproj: boolean
  thinking: string | null
  concurrency: Measured
  port: Measured
  max_context: Measured
  kv_bits: Measured
}

export interface LayoutFitRun {
  run_id: string
  day: string | null
  first_ms: Measured
  last_ms: Measured
  replies: number
  layout: string
  hotrod: Measured
  hotrod_budget: Measured
  launch?: RunLaunchConfig
}

export interface LayoutFitAnswer {
  layouts: LayoutFitEntry[]
  days?: LayoutFitDay[]
  runs?: LayoutFitRun[]
  uniform_cv?: { all: Measured; decode: Measured } | null
}

export interface Exploration {
  setups: SetupPoint[]
  heat: HeatAnswer
  waits: Record<WaitsBy, WaitGroup[]>
  layout_fit?: LayoutFitAnswer
}

export const askExploration = (model: string, prompt: PromptSize, signal: AbortSignal) =>
  ask<Exploration>('explore', { model, ...(prompt && { prompt }) }, signal)

export const askLayoutFit = (
  model: string, prompt: PromptSize, day: string, runId: string, signal: AbortSignal,
) => ask<LayoutFitAnswer>('layout_fit', {
  model, ...(prompt && { prompt }), ...(day && { day }), ...(runId && { run_id: runId }),
}, signal)

// HotRod's settings

export const settingLabel = ({ hotrod, hotrod_budget: budget }: HotRodSetting): string =>
  hotrod === 0 ? 'Off' : budget !== null ? String(budget) : hotrod ? 'On' : 'Not recorded'

const inWords = (setting: HotRodSetting) => `HotRod ${settingLabel(setting).replace(/^O/, 'o')}`

/**
 * The colour of each HotRod setting of a model: grey for off, then darker with
 * the budget. Taken from every setup of the model, so that choosing a prompt
 * size repaints nothing.
 */
export function settingTones(setups: Pick<Setup, 'hotrod' | 'hotrod_budget'>[]): (setting: HotRodSetting) => string {
  const budgets = [...new Set(setups.filter(({ hotrod }) => hotrod !== 0).map(({ hotrod_budget: budget }) => budget ?? null))]
    .sort((a, b) => (a ?? 0) - (b ?? 0))
  const first = budgets.length === 1 ? 4 : 3
  return ({ hotrod, hotrod_budget }) =>
    hotrod === 0 ? 'rest' : `step-${Math.min(6, first + Math.max(0, budgets.indexOf(hotrod_budget)))}`
}

/** Mostly run on other days than HotRod off, so not measured beside it. */
export const elsewhere = ({ beside_off }: SetupPoint) => beside_off !== null && mostlyApart(beside_off)

export type Placed = SetupPoint & { standin_rate: number }
export const placeable = (setups: SetupPoint[]): Placed[] =>
  setups.filter((setup): setup is Placed => setup.standin_rate !== null)

/**
 * The setups that no other beats with as few stand-ins, of those run beside
 * HotRod off. Where it never ran, nothing says which setups shared their days.
 */
export function frontier(setups: Placed[]): Placed[] {
  let best = 0
  return setups.filter((setup) => setup.beside_off !== null && !elsewhere(setup))
    .sort((a, b) => a.standin_rate - b.standin_rate || b.decode_tok_s - a.decode_tok_s)
    .filter(({ decode_tok_s }) => decode_tok_s > best && (best = decode_tok_s, true))
}

/** The fastest HotRod setup against HotRod off, where both ran on the same days. */
export function tradeHeadline(setups: SetupPoint[]): string | null {
  const off = setups.filter(({ hotrod }) => hotrod === 0).sort((a, b) => b.replies - a.replies)[0]
  const beside = setups.filter((setup) => setup.hotrod && !elsewhere(setup))
  const alike = beside.filter(({ expert_slots }) => expert_slots === off?.expert_slots)
  const best = (alike.length > 0 ? alike : beside).sort((a, b) => b.decode_tok_s - a.decode_tok_s)[0]
  if (!off) return 'HotRod off was not used here, so what HotRod buys cannot be told.'
  if (!best) return null
  const times = best.decode_tok_s / off.decode_tok_s
  const price = best.standin_rate === null ? '' : `, with stand-ins for ${percent(best.standin_rate)} of its experts`
  return times < 1.05 ? `HotRod writes no faster than HotRod off here${price}.`
    : `${inWords(best)} writes ${fixed(times, 1)} times as fast as HotRod off${price}.`
}

export type LabelSide = 'above' | 'below' | 'right' | 'left'

/** Where each point's label goes so that none covers another, in a plot of this many pixels. */
export function labelSides(points: { x: number; y: number }[], labelWidth = 34): LabelSide[] {
  const [half, tall, gap] = [labelWidth / 2, 16, 9]
  const boxes = points.map(({ x, y }) => ({ left: x - 7, right: x + 7, top: y - 7, bottom: y + 7 }))
  return points.map(({ x, y }, own) => {
    const places = {
      above: { left: x - half, right: x + half, top: y - gap - tall, bottom: y - gap },
      below: { left: x - half, right: x + half, top: y + gap, bottom: y + gap + tall },
      right: { left: x + gap, right: x + gap + labelWidth, top: y - tall / 2, bottom: y + tall / 2 },
      left: { left: x - gap - labelWidth, right: x - gap, top: y - tall / 2, bottom: y + tall / 2 },
    }
    const free = (['above', 'below', 'right', 'left'] as const).find((side) => boxes.every((box, i) =>
      i === own || box.right <= places[side].left || box.left >= places[side].right
        || box.bottom <= places[side].top || box.top >= places[side].bottom)) ?? 'above'
    boxes.push(places[free])
    return free
  })
}

// Heat

export const heatLabel = (level: string) => HEAT[level]?.label ?? level

const signedPercent = (share: number) => {
  const whole = Math.round(share * 100)
  return whole === 0 ? '0%' : `${whole < 0 ? '−' : '+'}${Math.abs(whole)}%`
}

/** The settings with 30 replies at some level: the others show nothing, and weigh next to nothing. */
export const drawnSettings = ({ settings }: HeatAnswer) =>
  settings.filter(({ levels }) => levels.some(({ decode_tok_s }) => decode_tok_s !== null))

/** What the heat seems to do, and what to think of it. */
export function heatWords(heat: HeatAnswer, holding: boolean): { headline: string; notes: string[] } {
  const { levels, together, held } = heat
  const settings = drawnSettings(heat)
  const found = holding ? held : together
  const [cool, hot] = [levels[0], levels.at(-1)]
  if (!found || !cool || !hot) {
    return {
      headline: 'Too few replies to compare.',
      notes: [holding ? 'No HotRod setting has 30 replies that began cool and 30 that began hot.'
        : 'This needs 30 replies that began on a cool Mac and 30 on a hot one.'],
    }
  }
  const name = heatLabel(hot.level).toLowerCase()
  const clear = found.low > 0 || found.high < 0
  const range = `${signedPercent(found.change)}, and likely between ${signedPercent(found.low)} and ${signedPercent(found.high)}.`
  const change = `${Math.abs(Math.round(found.change * 100))}% ${found.change > 0 ? 'faster' : 'slower'}`
  if (!holding) {
    const mixed = settings.length > 1
    return {
      headline: clear ? `Replies that began on a ${name} Mac were written ${change}.`
        : `Replies that began on a ${name} Mac were written about as fast.`,
      notes: [range, ...(mixed ? [cool.off - hot.off > 0.1
        ? `But ${Math.round(cool.off * 100)}% of the replies on a cool Mac had HotRod off, and ${Math.round(hot.off * 100)}% of those on a ${name} one. This shows HotRod's speed, not the heat's.`
        : 'But the HotRod settings were not the same on a cool Mac and a hot one.'] : [])],
    }
  }
  const left = settings.filter((setting) => setting.levels[0]?.decode_tok_s == null || setting.levels.at(-1)?.decode_tok_s == null)
  return {
    headline: clear ? `With the same HotRod setting, a ${name} Mac wrote ${change}.`
      : 'With the same HotRod setting, heat made no clear difference.',
    notes: [range, ...left.map((setting) => {
      const [first, last] = [setting.levels[0]?.replies ?? 0, setting.levels.at(-1)?.replies ?? 0]
      return `${inWords(setting)} is left out: only ${Math.min(first, last)} of its replies began ${last <= first ? name : 'cool'}.`
    })],
  }
}

// Waits

const tokens = (count: number) => (count < 1024 ? String(count) : `${Math.round(count / 1024)}k`)

export const groupLabel = ({ from, to }: Pick<WaitGroup, 'from' | 'to'>) =>
  to === null ? `Over ${tokens(from)}` : from === 0 ? `Under ${tokens(to)}` : `${tokens(from)} to ${tokens(to)}`

/** The group with the most waiting for its number of replies. */
export function waitHeadline(groups: WaitGroup[], by: WaitsBy): string {
  const worst = groups.reduce<WaitGroup | null>((most, group) =>
    (!most || group.of_waiting / group.of_replies > most.of_waiting / most.of_replies ? group : most), null)
  if (!worst || groups.length < 2) return 'Too few different replies to compare.'
  const size = groupLabel(worst).replace(/^[OU]/, (letter) => letter.toLowerCase())
  const share = (value: number) => (value < 0.1 ? percent(value) : `${Math.round(value * 100)}%`)
  return `${share(worst.of_replies)} of the replies made ${share(worst.of_waiting)} of the waiting: ${
    by === 'read' ? `those that had to read ${size} tokens` : `those with a prompt of ${size} tokens`}.`
}

const TICKS = [100, 1000, 10_000, 60_000, 600_000, 3_600_000]

/** A scale where each step is so many times the one before: waits go from a second to minutes. */
export function waitScale(groups: WaitGroup[]): { at: (ms: number) => number; ticks: number[] } {
  const known = groups.flatMap(({ p50_ms, p95_ms, p99_ms }) => [p50_ms, p95_ms, p99_ms])
    .filter((value): value is number => value !== null && value > 0)
  const [low, high] = [Math.log(Math.min(...known) / 1.6), Math.log(Math.max(...known) * 1.6)]
  const at = (ms: number) => ((Math.log(Math.max(ms, 1)) - low) / (high - low)) * 100
  return { at, ticks: TICKS.filter((tick) => at(tick) > 4 && at(tick) < 96) }
}

// Slot layout fit

export const layoutLabel = (name: string): string =>
  ({ uniform: 'Uniform', uneven: 'Uneven (earlier)', unknown: 'Unrecorded' }[name] ?? name)

export const stabilityCue = (r: Measured): string =>
  r === null ? 'Not recorded' : r >= 0.85 ? 'Very steady across jobs' : r >= 0.7 ? 'Fairly steady across jobs' : 'Varies by job'

export const layerList = (rows: LayerFitRow[], max = 5): string =>
  rows.length === 0 ? 'None'
    : rows.slice(0, max).map(({ layer }) => `L${layer}`).join(', ') + (rows.length > max ? ` +${rows.length - max}` : '')

export function layoutFitWords(entry: LayoutFitEntry, scope: LayoutFitScope, uniformCv: Measured): {
  headline: string
  notes: string[]
  tight: LayerFitRow[]
  spare: LayerFitRow[]
  cvChange: number | null
} {
  const tight = scope.layers.filter(({ status }) => status === 'tight')
    .sort((a, b) => (b.demand_ratio ?? 0) - (a.demand_ratio ?? 0) || a.layer - b.layer)
  const spare = scope.layers.filter(({ status }) => status === 'spare')
    .sort((a, b) => (a.pressure ?? 99) - (b.pressure ?? 99) || a.layer - b.layer)
  const cvChange = entry.layout !== 'uniform' && uniformCv !== null && uniformCv > 0 && scope.demand_cv !== null
    ? (scope.demand_cv - uniformCv) / uniformCv : null

  const label = layoutLabel(entry.layout)
  const stability = scope.stability_r === null ? null
    : scope.stability_r >= 0.85 ? `Layer routing stays steady across jobs (r = ${fixed(scope.stability_r, 2)})`
      : scope.stability_r >= 0.7 ? `Layer routing is fairly steady across jobs (r = ${fixed(scope.stability_r, 2)})`
        : `Jobs spread experts differently across layers (r = ${fixed(scope.stability_r, 2)})`

  let balance: string
  if (cvChange !== null && Math.abs(cvChange) >= 0.05) {
    const pct = Math.round(Math.abs(cvChange) * 100)
    balance = cvChange < 0
      ? `${label} spreads SSD reads ${pct}% more evenly than uniform`
      : `${label} is ${pct}% less even on SSD reads than uniform`
  } else if (tight.length === 0) {
    balance = `SSD reads are balanced across all ${scope.num_layers} layers`
  } else if (spare.length > 0) {
    balance = `${tight.length} ${tight.length === 1 ? 'layer is' : 'layers are'} tight on SSD reads while ${spare.length} ${spare.length === 1 ? 'has' : 'have'} spare slots`
  } else {
    balance = `${tight.length} ${tight.length === 1 ? 'layer is' : 'layers are'} tight on SSD reads`
  }

  const headline = stability ? `${stability}, and ${balance}.` : `${balance.replace(/^./, (c) => c.toUpperCase())}.`
  const notes: string[] = []
  if (tight.length > 0 && spare.length > 0) {
    notes.push(`Tightest: ${layerList(tight, 6)}. Most headroom: ${layerList(spare, 6)}.`)
  } else if (tight.length > 0) {
    notes.push(`Tightest: ${layerList(tight, 6)}.`)
  }
  if (scope.stability_r !== null) {
    const parts = [
      scope.run_stability_r !== null ? `across server runs r = ${fixed(scope.run_stability_r, 2)}` : null,
      scope.stability_p10 !== null ? `10th-percentile reply r = ${fixed(scope.stability_p10, 2)}` : null,
    ].filter(Boolean)
    if (parts.length > 0) notes.push(`Routing shape agreement: ${parts.join(', ')}.`)
  }
  notes.push('Tight: ≥1.35× fair share of SSD demand bytes and effective working set ≥1.0× slots. Spare: working set ≤0.78× slots and ≤0.72× fair share.')
  return { headline, notes, tight, spare, cvChange }
}
