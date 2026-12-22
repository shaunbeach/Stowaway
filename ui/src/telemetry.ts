// The events of GET /v1/telemetry (docs/reference/server-api.md, "Live telemetry").
// Sizes are bytes and times milliseconds.

import { recordInit, recordTick, type Recording } from './recording.ts'
import { followReply, noReply, type Reply } from './totals.ts'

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
    ram_cap_bytes: number | null
    max_context: number
    slots_per_layer: number[]
  }
  hardware: { total_ram_bytes: number; wired_limit_bytes: number }
}

export interface TelemetryTick {
  ts_ms: number
  state: EngineState
  perf: {
    tok_per_sec: number
    prompt_tok_per_sec: number
    context_used: number
    /** Read because a step asked for it, and read ahead of one. */
    ssd_demand_bytes_per_sec: number
    ssd_prefetch_bytes_per_sec: number
    /** Since the model was loaded. */
    ssd_demand_bytes_total: number
    ssd_prefetch_bytes_total: number
  }
  memory: {
    /** What the whole process holds, as Activity Monitor counts it. */
    footprint_bytes: number
    pinned_non_experts_bytes: number
    expert_cache_bytes: number
    kv_cache_bytes: number
    swap_used_bytes: number
    pressure: Pressure
  }
  layers: {
    active_slots: number[]
    /** Every lookup is one of these three. */
    exact_hits: number[]
    hotrod_standins: number[]
    misses: number[]
  }
}

/** The stream version this page reads. */
export const SCHEMA_VERSION = 2
export const HISTORY_TICKS = 60
const PATH = '/v1/telemetry'

export const ssdBytesPerSecond = ({ perf }: TelemetryTick) =>
  perf.ssd_demand_bytes_per_sec + perf.ssd_prefetch_bytes_per_sec
export const ssdBytesTotal = ({ perf }: TelemetryTick) =>
  perf.ssd_demand_bytes_total + perf.ssd_prefetch_bytes_total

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
  firstSwap: number | null
  recording: Recording | null
  /** The latest reply's totals; null before the first. */
  reply: Reply | null
  /** A reset stopped the reply: what is left of it is not counted. */
  skipping: boolean
  /** Reset, and no request since: the context is the last one's. */
  contextCleared: boolean
  /** The server's SSD total at the reset, to count from; null without one. */
  ssdFrom: number | null
  /** The version of a server this page cannot read; null for one it can. */
  otherVersion: number | null
}

export const emptyFeed: Feed = {
  init: null, ticks: [], firstSwap: null, recording: null, reply: null,
  skipping: false, contextCleared: false, ssdFrom: null, otherVersion: null,
}

/** Another model has other layers, so its readings start over. */
export function withInit(feed: Feed, init: TelemetryInit): Feed {
  if (init.schema_version !== SCHEMA_VERSION) {
    return {
      ...emptyFeed,
      recording: feed.recording && recordInit(feed.recording, init),
      otherVersion: init.schema_version,
    }
  }
  const same =
    feed.init?.model.name === init.model.name &&
    feed.init.model.num_layers === init.model.num_layers
  return {
    ...feed,
    init,
    otherVersion: null,
    ticks: same ? feed.ticks : [],
    recording: feed.recording && recordInit(feed.recording, init),
    reply: same ? feed.reply : null,
  }
}

export function withTick(feed: Feed, tick: TelemetryTick): Feed {
  if (feed.otherVersion !== null) return feed
  const ssdTotal = ssdBytesTotal(tick)
  return {
    ...feed,
    ticks: [...feed.ticks, tick].slice(-HISTORY_TICKS),
    firstSwap: feed.firstSwap ?? tick.memory.swap_used_bytes,
    recording: feed.recording && recordTick(feed.recording, tick),
    reply: feed.init && !feed.skipping ? followReply(feed.reply, feed.init, tick, feed.ticks.at(-1)) : null,
    skipping: feed.skipping && tick.state !== 'idle',
    contextCleared: feed.contextCleared && (feed.skipping || tick.state === 'idle'),
    // A lower total is of a model loaded since, which counts from 0 itself.
    ssdFrom: feed.ssdFrom === null || ssdTotal < feed.ssdFrom ? null
      : feed.skipping ? ssdTotal : feed.ssdFrom,
  }
}

/**
 * Clears what the page has gathered: the graphs, the last reply's figures,
 * the context and the totals it compares with. The newest reading stays, as it
 * is how things are now, and so does a recording, which has its own Discard.
 * `stopping` says that the reply being written is stopped with it.
 */
export function withReset(feed: Feed, stopping = false): Feed {
  const now = feed.ticks.at(-1)
  return {
    ...feed,
    ticks: now ? [now] : [],
    firstSwap: now?.memory.swap_used_bytes ?? null,
    contextCleared: now !== undefined,
    ssdFrom: now ? ssdBytesTotal(now) : null,
    skipping: stopping && now !== undefined && now.state !== 'idle',
    reply: feed.init && feed.reply?.running && !stopping
      ? { ...noReply(feed.init.model.num_layers), running: true, partial: true }
      : null,
  }
}

/** The link broke: what a running reply did until it is back is not counted. */
export const withGap = (feed: Feed): Feed =>
  feed.reply?.running ? { ...feed, reply: { ...feed.reply, partial: true } } : feed
