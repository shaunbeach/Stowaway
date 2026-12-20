import assert from 'node:assert/strict'
import { test } from 'node:test'
import { highestCount, layersOf, level, scaleOf } from './layers.ts'
import { emptyFeed, HISTORY_TICKS, telemetryURL, withInit, withTick } from './telemetry.ts'
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'

const init = (name: string, layers: number): TelemetryInit => ({
  schema_version: 1,
  model: {
    name, architecture: 'inkling_moe', num_layers: layers, num_experts: 128, active_experts: 8,
    layer_types: Array.from({ length: layers }, () => 'looped'),
  },
  config: {
    hotrod_budget: null, elastic_slots: true, ram_cap_gb: null, max_context: 4096,
    slots_per_layer: Array.from({ length: layers }, () => 96),
  },
  hardware: { total_ram_gb: 16, wired_limit_gb: 11.84 },
})

const tick = (swap: number, layers: Partial<TelemetryTick['layers']> = {}): TelemetryTick => ({
  ts_ms: 0, state: 'idle',
  perf: { tok_per_sec: 0, prompt_tok_per_sec: 0, context_used: 0, ssd_read_mb_s: 0, ssd_read_total_mb: 0 },
  memory: { wired_gb: 0, pinned_non_experts_gb: 0, expert_cache_gb: 0, kv_cache_gb: 0, swap_used_mb: swap, pressure: 'green' },
  layers: { active_slots: [], hit_rate: [], ssd_misses: [], hotrod_standins: [], ...layers },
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
  assert.equal(feed.firstSwapMB, 100)
  assert.equal(withInit(feed, init('a', 2)).ticks.length, HISTORY_TICKS)
  assert.equal(withInit(feed, init('b', 2)).ticks.length, 0)
})

test('a layer nothing has asked yet has no hit rate, and one that only missed has 0', () => {
  const ticks = [
    tick(0, { hit_rate: [0, 0], ssd_misses: [0, 7] }),
    tick(0, { hit_rate: [0, 0], ssd_misses: [0, 0], active_slots: [96, 90] }),
  ]
  const layers = layersOf(init('a', 2), ticks)
  assert.deepEqual(layers.map((l) => l.hitRate), [null, 0])
  assert.deepEqual(layers.map((l) => l.slots), [96, 90])
  assert.deepEqual(layers.map((l) => level(l, 'hit_rate', 0)), [0, 1])
  assert.deepEqual(layers.map((l) => level(l, 'active_slots', 0)), [6, 5])
  assert.equal(highestCount(ticks, 'ssd_misses'), 7)
  assert.equal(highestCount([...ticks, { ...ticks[1]!, state: 'decoding' }], 'ssd_misses'), 0)
})

test('counts use the whole scale, and the legend matches the colours', () => {
  const [layer] = layersOf(init('a', 1), [tick(0, { ssd_misses: [12] })])
  assert.equal(level(layer!, 'ssd_misses', 12), 6)
  assert.equal(level(layer!, 'ssd_misses', 72), 1)
  assert.equal(level(layer!, 'hotrod_standins', 12), 0)
  assert.deepEqual(scaleOf('ssd_misses', 12).map((s) => s.label),
    ['0', '1–2', '3–4', '5–6', '7–8', '9–10', '11–12'])
  assert.deepEqual(scaleOf('ssd_misses', 0), [{ level: 0, label: '0' }])
  assert.equal(scaleOf('hit_rate', 0).length, 6)
  for (const most of [1, 2, 5, 7, 40, 133]) {
    const scale = scaleOf('ssd_misses', most)
    for (let count = 0; count <= most; count += 1) {
      const entry = scale.find((s) => s.level === level({ ...layer!, misses: count }, 'ssd_misses', most))
      const [low, high = low] = entry!.label.split('–').map(Number)
      assert.ok(count >= low! && count <= high!, `${count} of ${most}: ${entry!.label}`)
    }
  }
})
