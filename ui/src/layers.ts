import { percent, whole } from './format.ts'
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'

export type Metric = 'hit_rate' | 'ssd_misses' | 'hotrod_standins' | 'active_slots'

export const METRICS: { id: Metric; label: string }[] = [
  { id: 'hit_rate', label: 'Hit Rate' },
  { id: 'ssd_misses', label: 'SSD Misses' },
  { id: 'hotrod_standins', label: 'HotRod Stand-ins' },
  { id: 'active_slots', label: 'Active Slots' },
]

export interface Layer {
  index: number
  type: string
  /** Null until the layer has been asked for an expert. */
  hitRate: number | null
  misses: number
  standIns: number
  slots: number
  fullSlots: number
}

/** Every layer's newest reading. `ticks` is the recent history, oldest first. */
export function layersOf(init: TelemetryInit, ticks: TelemetryTick[]): Layer[] {
  const now = ticks.at(-1)?.layers
  return Array.from({ length: init.model.num_layers }, (_, index) => {
    const fullSlots = init.config.slots_per_layer[index] ?? 0
    const used = ticks.some(
      ({ layers }) => (layers.hit_rate[index] ?? 0) > 0 || (layers.ssd_misses[index] ?? 0) > 0,
    )
    return {
      index,
      type: init.model.layer_types[index] ?? 'moe',
      hitRate: used ? (now?.hit_rate[index] ?? null) : null,
      misses: now?.ssd_misses[index] ?? 0,
      standIns: now?.hotrod_standins[index] ?? 0,
      slots: now?.active_slots[index] ?? fullSlots,
      fullSlots,
    }
  })
}

export const isShrunk = (layer: Layer) => layer.slots < layer.fullSlots

export function valueText(layer: Layer, metric: Metric): string {
  switch (metric) {
    case 'hit_rate': return layer.hitRate === null ? '–' : percent(layer.hitRate)
    case 'ssd_misses': return whole(layer.misses)
    case 'hotrod_standins': return whole(layer.standIns)
    case 'active_slots': return whole(layer.slots)
  }
}

/** One hue, dark to light: more is brighter. Level 0 is "nothing". */
export const LEVELS = 6
const HIT_RATE_STEPS = [0.5, 0.8, 0.9, 0.95, 0.98]
const SLOT_STEPS = [0.5, 0.7, 0.8, 0.9, 1]

const step = (value: number, steps: number[]) =>
  1 + steps.filter((edge) => value >= edge).length

/**
 * The colour level of a layer, 0 to LEVELS. Rates and slots have fixed steps;
 * counts are scaled to `most` (`highestCount`), so the colours do not jump from
 * one reading to the next.
 */
export function level(layer: Layer, metric: Metric, most: number): number {
  switch (metric) {
    case 'hit_rate': return layer.hitRate === null ? 0 : step(layer.hitRate, HIT_RATE_STEPS)
    case 'active_slots':
      return layer.fullSlots === 0 ? 0 : step(layer.slots / layer.fullSlots, SLOT_STEPS)
    default: {
      const count = metric === 'ssd_misses' ? layer.misses : layer.standIns
      return count === 0 || most === 0 ? 0 : Math.min(LEVELS, Math.ceil((count / most) * LEVELS))
    }
  }
}

/**
 * The highest count in the recent readings of the state the engine is in now:
 * reading a prompt misses far more than writing does, and would leave every
 * layer dark for the rest of the reply.
 */
export function highestCount(ticks: TelemetryTick[], metric: Metric): number {
  if (metric !== 'ssd_misses' && metric !== 'hotrod_standins') return 0
  const state = ticks.at(-1)?.state
  return ticks.filter((tick) => tick.state === state).reduce((most, tick) => Math.max(most, ...tick.layers[metric]), 0)
}

const RATE_LABELS = ['<50%', '50', '80', '90', '95', '98%+']
const SLOT_LABELS = ['<50%', '50', '70', '80', '90', 'all']

/** The legend: each level in use, and what it stands for. */
export function scaleOf(metric: Metric, most: number): { level: number; label: string }[] {
  if (metric === 'hit_rate' || metric === 'active_slots') {
    const labels = metric === 'hit_rate' ? RATE_LABELS : SLOT_LABELS
    return labels.map((label, i) => ({ level: i + 1, label }))
  }
  const scale = [{ level: 0, label: '0' }]
  let covered = 0
  for (let level = 1; level <= LEVELS && most > 0; level += 1) {
    // With few counts some levels hold no whole number, and are left out.
    const highest = Math.floor((most * level) / LEVELS)
    if (highest === covered) continue
    scale.push({ level, label: highest === covered + 1 ? whole(highest) : `${whole(covered + 1)}–${whole(highest)}` })
    covered = highest
  }
  return scale
}
