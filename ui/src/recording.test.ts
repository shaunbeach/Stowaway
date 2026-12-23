import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  fileStem, layersCSV, MOST_TICKS, readingsCSV, recordingJSON, recordInit, recordMac, recordTick, seconds,
  startRecording, stopRecording, totalsCSV,
} from './recording.ts'
import type { MacMoment } from './mac.ts'
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'

const init: TelemetryInit = {
  schema_version: 2,
  model: { name: 'a, "b"/c', architecture: 'qwen4_moe', num_layers: 2, num_experts: 256, active_experts: 8, layer_types: ['deltanet', 'qsa'] },
  config: { hotrod_budget: null, elastic_slots: true, ram_cap_bytes: null, max_context: 4096, slots_per_layer: [96, 96] },
  hardware: { total_ram_bytes: 1600, wired_limit_bytes: 1184 },
}
const tick = (ts_ms: number): TelemetryTick => ({
  ts_ms, state: 'decoding',
  perf: { tok_per_sec: 16.5, prompt_tok_per_sec: 200, context_used: 10, ssd_demand_bytes_per_sec: 800, ssd_prefetch_bytes_per_sec: 50, ssd_demand_bytes_total: 900, ssd_prefetch_bytes_total: 60 },
  memory: { footprint_bytes: 1090, pinned_non_experts_bytes: 230, expert_cache_bytes: 700, kv_cache_bytes: 10, swap_used_bytes: 5, pressure: 'green' },
  layers: { active_slots: [96, 90], exact_hits: [18, 1], hotrod_standins: [2, 3], misses: [0, 4] },
})
const two = [tick(1_797_776_000_000), tick(1_797_776_000_400)].reduce(recordTick, startRecording(init))

test('a reconnect goes on recording; other settings or a stop end it', () => {
  assert.equal(recordInit(two, structuredClone(init)), two)
  const changed = recordInit(two, { ...init, config: { ...init.config, hotrod_budget: 0.04 } })
  assert.equal(changed.running, false)
  assert.equal(changed.ended, 'the model or its settings changed')
  assert.equal(recordTick(changed, tick(1)).ticks.length, 2)
  // Stopping what has already ended keeps the reason.
  assert.equal(stopRecording(changed).ended, changed.ended)
  assert.equal(seconds(two), 0.4)
})

test('a forgotten recording stops at its longest length and keeps every reading', () => {
  const nearly = { ...two, ticks: Array.from({ length: MOST_TICKS - 1 }, (_, i) => tick(i)) }
  const full = recordTick(nearly, tick(MOST_TICKS))
  assert.equal(full.running, false)
  assert.equal(full.ticks.length, MOST_TICKS)
})

test('the readings file has a row a reading, with the settings', () => {
  const [head, first, second, end] = readingsCSV(two).split('\r\n')
  assert.equal(end, '')
  assert.equal(head, 'time,elapsed_s,state,tok_per_sec,prompt_tok_per_sec,context_used,ssd_demand_bytes_per_sec,'
    + 'ssd_prefetch_bytes_per_sec,ssd_demand_bytes_total,ssd_prefetch_bytes_total,footprint_bytes,'
    + 'pinned_non_experts_bytes,expert_cache_bytes,kv_cache_bytes,swap_used_bytes,pressure,'
    + 'exact_hits,hotrod_standins,misses,active_slots,cpu_temp_c,gpu_temp_c,cpu_power_w,gpu_power_w,thermal_level,'
    + 'model,architecture,hotrod_budget,elastic_slots,ram_cap_bytes,max_context,wired_limit_bytes,total_ram_bytes')
  assert.equal(first, `${new Date(1_797_776_000_000).toISOString()},0,decoding,16.5,200,10,800,50,900,60,1090,230,700,10,5,green,`
    + '19,5,4,186,,,,,,"a, ""b""/c",qwen4_moe,off,true,,4096,1184,1600')
  assert.ok(second!.includes(',0.4,decoding,'))
})

test('the readings file attaches the nearest MacWatch sample within ten seconds', () => {
  const base = 1_797_776_000_000
  const m1: MacMoment = { ts_ms: base - 2_000, cpu_temp_c: 51.2, gpu_temp_c: 62.5, cpu_power_w: 3.1, gpu_power_w: 8.4, thermal_level: 'nominal' }
  const m2: MacMoment = { ts_ms: base + 3_000, cpu_temp_c: 54.0, gpu_temp_c: 66.0, cpu_power_w: 3.5, gpu_power_w: 9.0, thermal_level: 'moderate' }
  const stale: MacMoment = { ts_ms: base + 40_000, cpu_temp_c: 99.9, gpu_temp_c: 99.9, cpu_power_w: 9.9, gpu_power_w: 9.9, thermal_level: 'heavy' }
  let rec = startRecording(init, [{ ts_ms: base - 30_000, cpu_temp_c: 10 }, m1])
  rec = recordTick(rec, tick(base))
  rec = recordTick(rec, tick(base + 2_000))
  rec = recordTick(rec, tick(base + 20_000))
  // Deduplicates overlapping samples and keeps only those near or after start.
  rec = recordMac(rec, [m1, m2, stale])
  assert.equal(rec.mac?.length, 3)
  assert.equal(recordMac(rec, [m1, m2, stale]), rec)
  const [, r1, r2, r3] = readingsCSV(rec).trimEnd().split('\r\n')
  assert.ok(r1!.includes(',19,5,4,186,51.2,62.5,3.1,8.4,nominal,'))
  assert.ok(r2!.includes(',19,5,4,186,54,66,3.5,9,moderate,'))
  assert.ok(r3!.includes(',19,5,4,186,,,,,,"a,'))
  assert.deepEqual(JSON.parse(recordingJSON(rec)).mac, rec.mac)
})

test('the layers file has a row a layer for every reading', () => {
  const lines = layersCSV(two).trimEnd().split('\r\n')
  assert.equal(lines.length, 1 + 2 * 2)
  assert.ok(lines[2]!.includes(',decoding,1,qsa,1,3,4,90,96,'))
  assert.equal(readingsCSV(startRecording(init)), '')
})

test('the totals file adds up the whole recording for each layer', () => {
  const lines = totalsCSV(two).trimEnd().split('\r\n')
  assert.deepEqual(lines, [
    'layer,layer_type,exact_hit_rate,exact_hits,hotrod_standins,misses,fewest_active_slots,slots_at_start,seconds,model,hotrod_budget',
    '0,deltanet,0.900000,36,4,0,96,96,0.4,"a, ""b""/c",off',
    '1,qsa,0.125000,2,6,8,90,96,0.4,"a, ""b""/c",off',
  ])
})

test('JSON is what the server sent, and the name is safe', () => {
  assert.deepEqual(JSON.parse(recordingJSON(two)), { init, ticks: two.ticks })
  assert.match(fileStem(two), /^stowaway-a-b-c-\d{8}-\d{6}$/)
})
