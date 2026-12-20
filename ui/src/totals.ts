// Readings hold what happened since the one before. This adds them up.
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'

export interface LayerTotal {
  lookups: number
  misses: number
  standIns: number
  /** Null until a reading of a loaded model has come. */
  fewestSlots: number | null
}

export const noTotals = (layers: number): LayerTotal[] =>
  Array.from({ length: layers }, () => ({ lookups: 0, misses: 0, standIns: 0, fewestSlots: null }))

export function addReading(totals: LayerTotal[], { layers }: TelemetryTick): LayerTotal[] {
  return totals.map((total, i) => {
    const slots = layers.active_slots[i]
    return {
      lookups: total.lookups + (layers.lookups?.[i] ?? 0),
      misses: total.misses + (layers.ssd_misses[i] ?? 0),
      standIns: total.standIns + (layers.hotrod_standins[i] ?? 0),
      fewestSlots: slots === undefined ? total.fewestSlots : Math.min(slots, total.fewestSlots ?? slots),
    }
  })
}

/** Null without lookups: nothing was asked, or the server is too old to say. */
export const hitRate = ({ lookups, misses }: { lookups: number; misses: number }) =>
  lookups === 0 ? null : 1 - misses / lookups

export const allLayers = (totals: LayerTotal[]) =>
  totals.reduce(
    (all, total) => ({
      lookups: all.lookups + total.lookups,
      misses: all.misses + total.misses,
      standIns: all.standIns + total.standIns,
    }),
    { lookups: 0, misses: 0, standIns: 0 },
  )

/** What the layers did for the latest reply, kept after it has finished. */
export interface Reply {
  layers: LayerTotal[]
  running: boolean
  /** The page did not see all of it. */
  partial: boolean
}

/**
 * A reply runs from the first reading that is not idle to the first that is
 * again, which still holds its last counts. Requests with no idle reading
 * between them, as a tool loop sends them, count as one.
 */
export function followReply(
  reply: Reply | null, init: TelemetryInit, tick: TelemetryTick, first: boolean,
): Reply | null {
  const working = tick.state !== 'idle'
  if (!working && !reply?.running) return reply
  const before = reply?.running
    ? reply
    : { layers: noTotals(init.model.num_layers), partial: first }
  return { layers: addReading(before.layers, tick), running: working, partial: before.partial }
}

export interface Summary {
  /** Tokens written over the time spent writing them; null if none were. */
  tokensPerSecond: number | null
  fastest: number
  ssdReadMB: number
  ssdPeakMBs: number
  peakGB: number
  swapChangeMB: number
}

export function summarize(ticks: TelemetryTick[]): Summary {
  let tokens = 0
  let writingMs = 0
  let ssdReadMB = 0
  ticks.forEach((tick, i) => {
    const before = ticks[i - 1]
    if (!before) return
    if (before.state === 'decoding' && tick.state === 'decoding'
      && tick.perf.context_used >= before.perf.context_used) {
      tokens += tick.perf.context_used - before.perf.context_used
      writingMs += tick.ts_ms - before.ts_ms
    }
    // The total starts over when the model is loaded again.
    const read = tick.perf.ssd_read_total_mb - before.perf.ssd_read_total_mb
    ssdReadMB += read >= 0 ? read : tick.perf.ssd_read_total_mb
  })
  const highest = (value: (tick: TelemetryTick) => number) =>
    ticks.reduce((most, tick) => Math.max(most, value(tick)), 0)
  return {
    tokensPerSecond: tokens === 0 ? null : tokens / (writingMs / 1000),
    fastest: highest((tick) => tick.perf.tok_per_sec),
    ssdReadMB,
    ssdPeakMBs: highest((tick) => tick.perf.ssd_read_mb_s),
    peakGB: highest((tick) => tick.memory.wired_gb),
    swapChangeMB: (ticks.at(-1)?.memory.swap_used_mb ?? 0) - (ticks[0]?.memory.swap_used_mb ?? 0),
  }
}
