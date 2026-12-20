import { percent, whole } from './format.ts'
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'
import { hitRate, type Reply } from './totals.ts'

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
  /** Null until the reply has asked the layer for an expert. */
  hitRate: number | null
  misses: number
  standIns: number
  /** Null without a model in memory and a reply to show. */
  slots: number | null
  fullSlots: number
}

/**
 * What the map shows of each layer: the newest reading while a reply is being
 * worked on, and the whole reply after it. That stays, also without the model
 * in memory, until the next reply or a reset.
 */
export function layersOf(init: TelemetryInit, tick: TelemetryTick | undefined, reply: Reply | null): Layer[] {
  return Array.from({ length: init.model.num_layers }, (_, index) => {
    const total = reply?.layers[index]
    const layer = {
      index,
      type: init.model.layer_types[index] ?? 'moe',
      fullSlots: init.config.slots_per_layer[index] ?? 0,
    }
    const slots = tick?.layers.active_slots[index] ?? null
    if (!reply?.running) {
      return {
        ...layer,
        hitRate: total ? hitRate(total) : null,
        misses: total?.misses ?? 0,
        standIns: total?.standIns ?? 0,
        slots: total?.fewestSlots ?? slots,
      }
    }
    // The server repeats the last reply's rate until this one asks the layer.
    const asked = total !== undefined && (total.lookups > 0 || total.misses > 0)
    return {
      ...layer,
      hitRate: asked ? (tick?.layers.hit_rate[index] ?? null) : null,
      misses: tick?.layers.ssd_misses[index] ?? 0,
      standIns: tick?.layers.hotrod_standins[index] ?? 0,
      slots,
    }
  })
}

export const slotsGivenUp = ({ slots, fullSlots }: Layer) => slots === null ? 0 : Math.max(0, fullSlots - slots)

export function valueText(layer: Layer, metric: Metric): string {
  switch (metric) {
    case 'hit_rate': return layer.hitRate === null ? '–' : percent(layer.hitRate)
    case 'ssd_misses': return whole(layer.misses)
    case 'hotrod_standins': return whole(layer.standIns)
    case 'active_slots': return layer.slots === null ? '–' : whole(layer.slots)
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
      return layer.slots === null || layer.fullSlots === 0 ? 0 : step(layer.slots / layer.fullSlots, SLOT_STEPS)
    default: {
      const count = metric === 'ssd_misses' ? layer.misses : layer.standIns
      return count === 0 || most === 0 ? 0 : Math.min(LEVELS, Math.ceil((count / most) * LEVELS))
    }
  }
}

/**
 * The count the darkest-to-brightest scale ends at. After a reply it is the
 * highest layer's. During one it is the highest of the recent readings in the
 * state the engine is in now: reading a prompt misses far more than writing
 * does, and would leave every layer dark for the rest of the reply.
 */
export function highestCount(ticks: TelemetryTick[], reply: Reply | null, metric: Metric): number {
  if (metric !== 'ssd_misses' && metric !== 'hotrod_standins') return 0
  if (!reply?.running) {
    return Math.max(0, ...(reply?.layers ?? []).map((total) => metric === 'ssd_misses' ? total.misses : total.standIns))
  }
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
