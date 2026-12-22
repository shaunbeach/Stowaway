// A recording is every reading between Record and Stop, kept in this tab only,
// and the files it can be saved as.
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'
import { addReading, exactHitRate, noTotals, type LayerTotal } from './totals.ts'

export interface Recording {
  init: TelemetryInit
  ticks: TelemetryTick[]
  running: boolean
  /** Why it ended by itself, if it did. */
  ended?: string
}

/** Over five hours of steady work, and about 150 MB in the tab. */
export const MOST_TICKS = 50_000

export const startRecording = (init: TelemetryInit): Recording => ({ init, ticks: [], running: true })

export const stopRecording = (recording: Recording, ended?: string): Recording =>
  recording.running ? { ...recording, running: false, ended } : recording

export function recordTick(recording: Recording, tick: TelemetryTick): Recording {
  if (!recording.running) return recording
  const ticks = [...recording.ticks, tick]
  const next = { ...recording, ticks }
  return ticks.length < MOST_TICKS ? next : stopRecording(next, 'it reached its longest length')
}

/**
 * `init` comes again after a reconnect, and then changes nothing. Another
 * model, or the same one restarted with other settings, ends the recording:
 * one file describes one setup.
 */
export function recordInit(recording: Recording, init: TelemetryInit): Recording {
  return JSON.stringify(init) === JSON.stringify(recording.init)
    ? recording
    : stopRecording(recording, 'the model or its settings changed')
}

export function seconds(recording: Recording): number {
  const { ticks } = recording
  return ((ticks.at(-1)?.ts_ms ?? 0) - (ticks[0]?.ts_ms ?? 0)) / 1000
}

type Cell = string | number | boolean | null | undefined

const cell = (value: Cell) => {
  const text = value === null || value === undefined ? '' : String(value)
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
}

const csv = (rows: Record<string, Cell>[]) =>
  rows.length === 0
    ? ''
    : [Object.keys(rows[0]!), ...rows.map((row) => Object.values(row))]
        .map((line) => line.map(cell).join(',') + '\r\n').join('')

const sum = (values: number[]) => values.reduce((total, value) => total + value, 0)

const when = (recording: Recording, tick: TelemetryTick) => ({
  time: new Date(tick.ts_ms).toISOString(),
  elapsed_s: (tick.ts_ms - recording.ticks[0]!.ts_ms) / 1000,
  state: tick.state,
})

/**
 * One row a reading, the layers added up. The model and its settings are
 * columns and not lines above the header, which a spreadsheet cannot read.
 */
export function readingsCSV(recording: Recording): string {
  const { model, config, hardware } = recording.init
  return csv(recording.ticks.map((tick) => ({
    ...when(recording, tick),
    tok_per_sec: tick.perf.tok_per_sec,
    prompt_tok_per_sec: tick.perf.prompt_tok_per_sec,
    context_used: tick.perf.context_used,
    ssd_demand_bytes_per_sec: tick.perf.ssd_demand_bytes_per_sec,
    ssd_prefetch_bytes_per_sec: tick.perf.ssd_prefetch_bytes_per_sec,
    ssd_demand_bytes_total: tick.perf.ssd_demand_bytes_total,
    ssd_prefetch_bytes_total: tick.perf.ssd_prefetch_bytes_total,
    footprint_bytes: tick.memory.footprint_bytes,
    pinned_non_experts_bytes: tick.memory.pinned_non_experts_bytes,
    expert_cache_bytes: tick.memory.expert_cache_bytes,
    kv_cache_bytes: tick.memory.kv_cache_bytes,
    swap_used_bytes: tick.memory.swap_used_bytes,
    pressure: tick.memory.pressure,
    exact_hits: sum(tick.layers.exact_hits),
    hotrod_standins: sum(tick.layers.hotrod_standins),
    misses: sum(tick.layers.misses),
    active_slots: sum(tick.layers.active_slots),
    model: model.name,
    architecture: model.architecture,
    hotrod_budget: config.hotrod_budget ?? 'off',
    elastic_slots: config.elastic_slots,
    ram_cap_bytes: config.ram_cap_bytes,
    max_context: config.max_context,
    wired_limit_bytes: hardware.wired_limit_bytes,
    total_ram_bytes: hardware.total_ram_bytes,
  })))
}

/** One row a layer for every reading. */
export function layersCSV(recording: Recording): string {
  const { model, config } = recording.init
  return csv(recording.ticks.flatMap((tick) => {
    const time = when(recording, tick)
    return Array.from({ length: model.num_layers }, (_, layer) => ({
      ...time,
      layer,
      layer_type: model.layer_types[layer],
      exact_hits: tick.layers.exact_hits[layer],
      hotrod_standins: tick.layers.hotrod_standins[layer],
      misses: tick.layers.misses[layer],
      active_slots: tick.layers.active_slots[layer],
      slots_at_start: config.slots_per_layer[layer],
      model: model.name,
      hotrod_budget: config.hotrod_budget ?? 'off',
    }))
  }))
}

export const layerTotals = ({ init, ticks }: Recording): LayerTotal[] =>
  ticks.reduce(addReading, noTotals(init.model.num_layers))

/** One row a layer, for the whole recording. */
export function totalsCSV(recording: Recording): string {
  const { model, config } = recording.init
  return csv(layerTotals(recording).map((total, layer) => ({
    layer,
    layer_type: model.layer_types[layer],
    exact_hit_rate: exactHitRate(total)?.toFixed(6),
    exact_hits: total.exactHits,
    hotrod_standins: total.standIns,
    misses: total.misses,
    fewest_active_slots: total.fewestSlots,
    slots_at_start: config.slots_per_layer[layer],
    seconds: seconds(recording),
    model: model.name,
    hotrod_budget: config.hotrod_budget ?? 'off',
  })))
}

/** Everything, as the server sent it. */
export const recordingJSON = ({ init, ticks }: Recording) => JSON.stringify({ init, ticks })

/** `stowaway-<model>-<local date and time>`, safe as a file name. */
export function fileStem(recording: Recording): string {
  const at = new Date(recording.ticks[0]?.ts_ms ?? 0)
  const two = (value: number) => String(value).padStart(2, '0')
  const day = `${at.getFullYear()}${two(at.getMonth() + 1)}${two(at.getDate())}`
  const time = `${two(at.getHours())}${two(at.getMinutes())}${two(at.getSeconds())}`
  const model = recording.init.model.name.replace(/[^A-Za-z0-9._-]+/g, '-').slice(0, 80) || 'no-model'
  return `stowaway-${model}-${day}-${time}`
}
