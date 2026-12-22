import assert from 'node:assert/strict'
import { test } from 'node:test'
import { highestCount, layersOf, level, scaleOf } from './layers.ts'
import { emptyFeed, HISTORY_TICKS, telemetryURL, withInit, withTick } from './telemetry.ts'
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'
import type { Reply } from './totals.ts'

const init = (name: string, layers: number): TelemetryInit => ({
  schema_version: 2,
  model: {
    name, architecture: 'inkling_moe', num_layers: layers, num_experts: 128, active_experts: 8,
    layer_types: Array.from({ length: layers }, () => 'looped'),
  },
  config: {
    hotrod_budget: null, elastic_slots: true, ram_cap_bytes: null, max_context: 4096,
    slots_per_layer: Array.from({ length: layers }, () => 96),
  },
  hardware: { total_ram_bytes: 17_179_869_184, wired_limit_bytes: 12_713_103_196 },
})

const tick = (swap: number, layers: Partial<TelemetryTick['layers']> = {}): TelemetryTick => ({
  ts_ms: 0, state: 'idle',
  perf: { tok_per_sec: 0, prompt_tok_per_sec: 0, context_used: 0, ssd_demand_bytes_per_sec: 0, ssd_prefetch_bytes_per_sec: 0, ssd_demand_bytes_total: 0, ssd_prefetch_bytes_total: 0 },
  memory: { footprint_bytes: 0, pinned_non_experts_bytes: 0, expert_cache_bytes: 0, kv_cache_bytes: 0, swap_used_bytes: swap, pressure: 'green' },
  layers: { active_slots: [], exact_hits: [], hotrod_standins: [], misses: [], ...layers },
})

test('a typed server address becomes the stream address', () => {
  assert.equal(telemetryURL('  '), '/v1/telemetry')
  for (const typed of ['mac:8081', 'http://mac:8081', 'http://mac:8081/', 'http://mac:8081/v1',
    'http://mac:8081/v1/telemetry']) {
    assert.equal(telemetryURL(typed), 'http://mac:8081/v1/telemetry')
  }
  assert.equal(telemetryURL('https://mac.example/stow/'), 'https://mac.example/stow/v1/telemetry')
  assert.equal(telemetryURL('ftp://mac'), null)
  assert.equal(telemetryURL('javascript://x'), null)
  assert.equal(telemetryURL('a b'), null)
})

test('history is bounded, survives a reconnect and starts over with another model', () => {
  let feed = withInit(emptyFeed, init('a', 2))
  for (let i = 0; i < HISTORY_TICKS + 5; i += 1) feed = withTick(feed, tick(100 + i))
  assert.equal(feed.ticks.length, HISTORY_TICKS)
  assert.equal(feed.firstSwap, 100)
  assert.equal(withInit(feed, init('a', 2)).ticks.length, HISTORY_TICKS)
  assert.equal(withInit(feed, init('b', 2)).ticks.length, 0)
})

test('a server with another stream version is named, and none of its readings are shown', () => {
  let feed = withTick(withInit(emptyFeed, { ...init('a', 2), schema_version: 1 }), tick(0))
  assert.deepEqual([feed.otherVersion, feed.init, feed.ticks.length], [1, null, 0])
  feed = withTick(withInit(feed, init('a', 2)), tick(0))
  assert.deepEqual([feed.otherVersion, feed.ticks.length], [null, 1])
})

/** Totals as [exact hits, misses]; every layer also had three stand-ins. */
const reply = (running: boolean, totals: [number, number][], standIns = 3): Reply => ({
  running, partial: false, written: { tokens: 0, ms: 0 }, promptPerSecond: null,
  layers: totals.map(([exactHits, misses]) => ({ exactHits, misses, standIns, fewestSlots: 80 })),
})

test('the map is live during a reply and shows all of it afterwards', () => {
  // Layer 0 was not asked yet. Stand-ins are no exact hits.
  const now = tick(0, { exact_hits: [0, 6, 0], hotrod_standins: [0, 0, 0], misses: [0, 2, 7], active_slots: [96, 90, 96] })
  const live = layersOf(init('a', 3), now, reply(true, [[0, 0], [90, 4], [0, 7]], 0))
  assert.deepEqual(live.map((l) => l.exactHitRate), [null, 0.75, 0])
  assert.deepEqual(live.map((l) => [l.misses, l.slots]), [[0, 96], [2, 90], [7, 96]])
  assert.deepEqual(live.map((l) => level(l, 'exact_hit_rate', 0)), [0, 2, 1])
  assert.deepEqual(live.map((l) => level(l, 'active_slots', 0)), [6, 5, 6])

  // A reading without lookups keeps the reply's own rate.
  assert.equal(layersOf(init('a', 3), tick(0), reply(true, [[0, 0], [3, 1], [0, 7]], 0))[1]!.exactHitRate, 0.75)

  // Idle, and then without the model in memory: the same, with no layers read.
  const done = reply(false, [[0, 0], [93, 4], [0, 7]])
  const after = layersOf(init('a', 3), now, done)
  assert.deepEqual(after.map((l) => l.exactHitRate), [0, 0.93, 0])
  assert.deepEqual(after.map((l) => [l.misses, l.standIns, l.slots]), [[0, 3, 80], [4, 3, 80], [7, 3, 80]])
  assert.deepEqual(layersOf(init('a', 3), tick(0), done), after)

  // Nothing to show: a map without figures, not zeros that look measured.
  const [blank] = layersOf(init('a', 3), tick(0), null)
  assert.deepEqual([blank!.exactHitRate, blank!.slots, level(blank!, 'active_slots', 0)], [null, null, 0])
})

test('the scale of the counts follows what the map shows', () => {
  const ticks = [tick(0, { misses: [0, 7] }), tick(0, { misses: [1, 2] })]
  assert.equal(highestCount(ticks, reply(true, [[9, 9], [9, 9]]), 'misses'), 7)
  assert.equal(highestCount([...ticks, { ...ticks[1]!, state: 'decoding' }], reply(true, [[9, 9]]), 'misses'), 2)
  assert.equal(highestCount(ticks, reply(false, [[400, 30], [400, 12]]), 'misses'), 30)
  assert.equal(highestCount(ticks, null, 'misses'), 0)
})

test('counts use the whole scale, and the legend matches the colours', () => {
  const [layer] = layersOf(init('a', 1), tick(0, { misses: [12], hotrod_standins: [0] }), reply(true, [[12, 12]]))
  assert.equal(level(layer!, 'misses', 12), 6)
  assert.equal(level(layer!, 'misses', 72), 1)
  assert.equal(level(layer!, 'hotrod_standins', 12), 0)
  assert.deepEqual(scaleOf('misses', 12).map((s) => s.label),
    ['0', '1–2', '3–4', '5–6', '7–8', '9–10', '11–12'])
  assert.deepEqual(scaleOf('misses', 0), [{ level: 0, label: '0' }])
  assert.equal(scaleOf('exact_hit_rate', 0).length, 6)
  for (const most of [1, 2, 5, 7, 40, 133]) {
    const scale = scaleOf('misses', most)
    for (let count = 0; count <= most; count += 1) {
      const entry = scale.find((s) => s.level === level({ ...layer!, misses: count }, 'misses', most))
      const [low, high = low] = entry!.label.split('–').map(Number)
      assert.ok(count >= low! && count <= high!, `${count} of ${most}: ${entry!.label}`)
    }
  }
})
