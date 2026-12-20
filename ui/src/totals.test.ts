import assert from 'node:assert/strict'
import { test } from 'node:test'
import { layersOf } from './layers.ts'
import { startRecording } from './recording.ts'
import { emptyFeed, withGap, withInit, withReset, withTick, type EngineState, type Feed, type TelemetryInit, type TelemetryTick } from './telemetry.ts'
import { addReading, allLayers, hitRate, noTotals, summarize, writingSpeed } from './totals.ts'

const init: TelemetryInit = {
  schema_version: 1,
  model: { name: 'm', architecture: 'qwen4_moe', num_layers: 2, num_experts: 256, active_experts: 8, layer_types: ['deltanet', 'qsa'] },
  config: { hotrod_budget: 0.04, elastic_slots: true, ram_cap_gb: 11.3, max_context: 4096, slots_per_layer: [96, 96] },
  hardware: { total_ram_gb: 16, wired_limit_gb: 11.84 },
}
let clock = 0
const tick = (state: EngineState, lookups: number[], misses: number[], more: Partial<TelemetryTick['perf']> = {}, swap = 0): TelemetryTick => ({
  ts_ms: (clock += 400), state,
  perf: { tok_per_sec: 0, prompt_tok_per_sec: 0, context_used: 0, ssd_read_mb_s: 0, ssd_read_total_mb: 0, ...more },
  memory: { wired_gb: 10, pinned_non_experts_gb: 0, expert_cache_gb: 0, kv_cache_gb: 0, swap_used_mb: swap, pressure: 'green' },
  layers: { active_slots: lookups.map(() => 96), hit_rate: lookups.map(() => 0), lookups, ssd_misses: misses, hotrod_standins: misses },
})

test('a hit rate over several readings weighs each by its lookups', () => {
  // 10 of 10 missed, then none of 90: 90%, where the mean of the rates is 50%.
  const total = [tick('decoding', [10, 0], [10, 0]), tick('decoding', [90, 0], [0, 0])]
    .reduce(addReading, noTotals(2))
  assert.equal(hitRate(total[0]!), 0.9)
  assert.equal(hitRate(total[1]!), null)
  assert.deepEqual(allLayers(total), { lookups: 100, misses: 10, standIns: 10 })
})

test('a server that sends no lookups gives counts and no rate', () => {
  const old = tick('decoding', [5, 5], [1, 2])
  delete old.layers.lookups
  const total = addReading(noTotals(2), old)
  assert.deepEqual(total.map((t) => t.misses), [1, 2])
  assert.equal(hitRate(total[0]!), null)
})

test('a reply is counted to its end, kept while idle or unloaded, and replaced by the next', () => {
  let feed = withTick(withInit(emptyFeed, init), tick('idle', [0, 0], [0, 0]))
  assert.equal(feed.reply, null)
  for (const reading of [tick('prefill', [4, 4], [4, 0]), tick('decoding', [8, 8], [1, 0]),
    tick('idle', [2, 2], [1, 0]), tick('idle', [0, 0], [0, 0])]) feed = withTick(feed, reading)
  assert.deepEqual(feed.reply!.layers.map((t) => [t.lookups, t.misses]), [[14, 6], [14, 0]])
  assert.equal(feed.reply!.running, false)
  assert.equal(feed.reply!.partial, false)
  // Unloaded: the arrays are empty. Loaded again: init comes once more.
  feed = withTick(feed, { ...tick('idle', [], []), layers: { active_slots: [], hit_rate: [], lookups: [], ssd_misses: [], hotrod_standins: [] } })
  feed = withInit(feed, init)
  assert.equal(feed.reply!.layers[0]!.lookups, 14)
  assert.equal(feed.reply!.layers[0]!.fewestSlots, 96)
  feed = withTick(feed, tick('prefill', [1, 1], [0, 0]))
  assert.equal(feed.reply!.layers[0]!.lookups, 1)
  assert.equal(withInit(feed, { ...init, model: { ...init.model, name: 'other' } }).reply, null)
})

test('a reply the page saw only part of says so', () => {
  const opened = withTick(withInit(emptyFeed, init), tick('decoding', [1, 1], [0, 0]))
  assert.equal(opened.reply!.partial, true)
  let feed = withTick(withInit(emptyFeed, init), tick('idle', [0, 0], [0, 0]))
  assert.equal(withGap(feed), feed)
  feed = withGap(withTick(feed, tick('decoding', [1, 1], [0, 0])))
  assert.equal(withTick(feed, tick('idle', [1, 1], [0, 0])).reply!.partial, true)
})

test('a reset clears the page until the next message, and keeps a recording', () => {
  const idle = (): TelemetryTick => {
    const t = tick('idle', [0, 0], [0, 0], {}, 70)
    return { ...t, layers: { ...t.layers, hit_rate: [0.9, 0.8] } }
  }
  let feed = withInit(emptyFeed, init)
  feed = { ...feed, recording: startRecording(init) }
  for (const reading of [tick('decoding', [8, 8], [1, 0]), idle()]) feed = withTick(feed, reading)
  feed = withTick(withReset(feed), idle())
  assert.equal(feed.reply, null)
  assert.equal(feed.firstSwapMB, 70)
  assert.equal(feed.ticks.length, 2)
  assert.deepEqual(layersOf(init, feed.ticks.at(-1), feed.reply).map((l) => l.hitRate), [null, null])
  assert.equal(feed.recording!.ticks.length, 3)
  assert.deepEqual(feed.recording!.ticks.at(-1)!.layers.hit_rate, [0.9, 0.8])

  feed = withTick(feed, { ...tick('decoding', [4, 4], [1, 0]), layers: { ...idle().layers, lookups: [4, 4] } })
  assert.deepEqual(layersOf(init, feed.ticks.at(-1), feed.reply).map((l) => l.hitRate), [0.9, 0.8])
  assert.equal(feed.reply!.partial, false)

  // In the middle of a reply the totals start again, and say so.
  feed = withReset(feed)
  assert.deepEqual([feed.reply!.partial, feed.reply!.layers[0]!.lookups], [true, 0])
  assert.equal(withReset(emptyFeed).ticks.length, 0)
})

test('a reset that stops the reply leaves nothing of it behind', () => {
  let feed = withInit(emptyFeed, init)
  for (const reading of [tick('idle', [0, 0], [0, 0]), tick('decoding', [8, 8], [1, 0])]) feed = withTick(feed, reading)
  feed = withReset(feed, true)
  // The server needs a moment to stop, and its first idle reading has the rest.
  for (const reading of [tick('decoding', [4, 4], [1, 0]), tick('idle', [2, 2], [1, 0]), tick('idle', [0, 0], [0, 0])]) {
    feed = withTick(feed, reading)
    assert.equal(feed.reply, null)
  }
  feed = withTick(feed, tick('prefill', [3, 3], [0, 0]))
  assert.deepEqual([feed.reply!.layers[0]!.lookups, feed.reply!.partial], [3, false])
})

test('after a reset the context is blank until a request, and the SSD counts from there', () => {
  const at = (state: EngineState, context: number, ssd: number) =>
    tick(state, [1, 1], [0, 0], { context_used: context, ssd_read_total_mb: ssd })
  const shown = (feed: Feed) => [feed.contextCleared, feed.ticks.at(-1)!.perf.ssd_read_total_mb - (feed.ssdFromMB ?? 0)]
  let feed = withTick(withInit(emptyFeed, init), at('idle', 900, 5000))
  assert.deepEqual(shown(feed), [false, 5000])
  feed = withTick(withReset(feed), at('idle', 900, 5000))
  assert.deepEqual(shown(feed), [true, 0])
  feed = withTick(feed, at('decoding', 40, 5300))
  assert.deepEqual(shown(feed), [false, 300])

  // What a stopped reply still reads belongs to before the reset.
  feed = withReset(feed, true)
  for (const reading of [at('decoding', 44, 5400), at('idle', 45, 5450), at('idle', 45, 5450)]) {
    feed = withTick(feed, reading)
    assert.deepEqual(shown(feed), [true, 0])
  }
  // Loaded again, the server counts from 0 itself.
  feed = withTick(feed, at('prefill', 10, 120))
  assert.deepEqual([...shown(feed), feed.ssdFromMB], [false, 120, null])
})

test('the averages of a reply stay when it is over, and run from its first token to its last', () => {
  const at = (ms: number, state: EngineState, context: number, prompt = 0): TelemetryTick =>
    ({ ...tick(state, [1, 1], [0, 0], { context_used: context, prompt_tok_per_sec: prompt }), ts_ms: ms })
  let feed = withTick(withInit(emptyFeed, init), at(0, 'idle', 900))
  for (const reading of [at(100, 'prefill', 100, 50), at(1000, 'decoding', 101, 120), at(1400, 'decoding', 109, 120),
    at(1800, 'decoding', 109, 120), at(2000, 'idle', 121)]) feed = withTick(feed, reading)
  assert.equal(writingSpeed(feed.reply!), 20)
  assert.equal(feed.reply!.promptPerSecond, 120)
  feed = withTick(feed, at(9000, 'idle', 121))
  assert.equal(writingSpeed(feed.reply!), 20)
  feed = withTick(feed, at(9100, 'prefill', 5))
  assert.deepEqual([writingSpeed(feed.reply!), feed.reply!.promptPerSecond], [null, null])
})

test('the summary counts tokens over writing time, and reads across a reload', () => {
  const run = summarize([
    tick('prefill', [], [], { context_used: 100, ssd_read_total_mb: 500 }, 10),
    tick('decoding', [], [], { context_used: 101, ssd_read_total_mb: 600, tok_per_sec: 5 }),
    tick('decoding', [], [], { context_used: 109, ssd_read_total_mb: 650, tok_per_sec: 21 }),
    tick('idle', [], [], { context_used: 117, ssd_read_total_mb: 650 }),
    tick('idle', [], [], { context_used: 0, ssd_read_total_mb: 30 }, 4),
  ])
  assert.equal(run.tokensPerSecond, 20)
  assert.equal(run.fastest, 21)
  assert.equal(run.ssdReadMB, 180)
  assert.equal(run.swapChangeMB, -6)
  assert.equal(summarize([]).tokensPerSecond, null)
})
