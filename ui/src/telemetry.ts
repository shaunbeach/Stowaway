// The events of GET /v1/telemetry (docs/server-api.md, "Live telemetry").
// Every `_gb` is GiB and every `_mb` MiB.

import { recordInit, recordTick, type Recording } from './recording.ts'
import { followReply, noTotals, type Reply } from './totals.ts'

export type EngineState = 'idle' | 'prefill' | 'decoding'
export type Pressure = 'green' | 'yellow' | 'red'

export interface TelemetryInit {
  schema_version: number
  model: {
    name: string
    architecture: string
    num_layers: number
    num_experts: number
    active_experts: number
    layer_types: string[]
  }
  config: {
    hotrod_budget: number | null
    elastic_slots: boolean
    ram_cap_gb: number | null
    max_context: number
    slots_per_layer: number[]
  }
  hardware: { total_ram_gb: number; wired_limit_gb: number }
}

export interface TelemetryTick {
  ts_ms: number
  state: EngineState
  perf: {
    tok_per_sec: number
    prompt_tok_per_sec: number
    context_used: number
    ssd_read_mb_s: number
    ssd_read_total_mb: number
  }
  memory: {
    wired_gb: number
    pinned_non_experts_gb: number
    expert_cache_gb: number
    kv_cache_gb: number
    swap_used_mb: number
    pressure: Pressure
  }
  layers: {
    active_slots: number[]
    hit_rate: number[]
    /** What `hit_rate` is a share of. A server from before it leaves it out. */
    lookups?: number[]
    ssd_misses: number[]
    hotrod_standins: number[]
  }
}

export const HISTORY_TICKS = 60
const PATH = '/v1/telemetry'

/**
 * The stream's address for what was typed in the header: nothing is this
 * page's own server, and a host, a base URL or the full address all work.
 * Null when it is not an http(s) address.
 */
export function telemetryURL(typed: string): string | null {
  const text = typed.trim()
  if (text === '') return PATH
  try {
    const url = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(text) ? text : `http://${text}`)
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return null
    const base = url.pathname.replace(/\/+$/, '').replace(/\/v1(\/telemetry)?$/, '')
    return url.origin + base + PATH
  } catch {
    return null
  }
}

export interface Feed {
  init: TelemetryInit | null
  /** The last HISTORY_TICKS readings, oldest first. */
  ticks: TelemetryTick[]
  /** Swap when this page first saw this server, to show what was added since. */
  firstSwapMB: number | null
  recording: Recording | null
  /** The latest reply's totals; null before the first. */
  reply: Reply | null
  /** Reset, and no layer asked for an expert since. */
  cleared: boolean
}

export const emptyFeed: Feed = { init: null, ticks: [], firstSwapMB: null, recording: null, reply: null, cleared: false }

/** Another model has other layers, so its readings start over. */
export function withInit(feed: Feed, init: TelemetryInit): Feed {
  const same =
    feed.init?.model.name === init.model.name &&
    feed.init.model.num_layers === init.model.num_layers
  return {
    ...feed,
    init,
    ticks: same ? feed.ticks : [],
    recording: feed.recording && recordInit(feed.recording, init),
    reply: same ? feed.reply : null,
  }
}

export function withTick(feed: Feed, tick: TelemetryTick): Feed {
  const cleared = feed.cleared && !(tick.layers.lookups ?? tick.layers.ssd_misses).some((n) => n > 0)
  return {
    ...feed,
    cleared,
    ticks: [...feed.ticks, cleared ? withoutRates(tick) : tick].slice(-HISTORY_TICKS),
    firstSwapMB: feed.firstSwapMB ?? tick.memory.swap_used_mb,
    recording: feed.recording && recordTick(feed.recording, tick),
    reply: feed.init && followReply(feed.reply, feed.init, tick, feed.ticks.length === 0),
  }
}

/** A layer keeps its last hit rate while idle, which a reset has to hide. */
const withoutRates = (tick: TelemetryTick): TelemetryTick =>
  ({ ...tick, layers: { ...tick.layers, hit_rate: tick.layers.hit_rate.map(() => 0) } })

/**
 * Clears what the page has gathered: the graphs, the last reply's totals and
 * the swap it compares with. The newest reading stays, as it is how things are
 * now, and so does a recording, which has its own Discard.
 */
export function withReset(feed: Feed): Feed {
  const now = feed.ticks.at(-1)
  return {
    ...feed,
    ticks: now ? [withoutRates(now)] : [],
    firstSwapMB: now?.memory.swap_used_mb ?? null,
    reply: feed.init && feed.reply?.running
      ? { layers: noTotals(feed.init.model.num_layers), running: true, partial: true }
      : null,
    cleared: true,
  }
}

/** The link broke: what a running reply did until it is back is not counted. */
export const withGap = (feed: Feed): Feed =>
  feed.reply?.running ? { ...feed, reply: { ...feed.reply, partial: true } } : feed
