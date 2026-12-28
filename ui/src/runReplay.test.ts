import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  computeFrameSsdMBs,
  layerBreakdown,
  layerSlotDiff,
  parseRouteTraceToReplay,
  replayFrameToEngineBayState,
  type RunReplayResponse,
} from './runReplay.ts'

function sampleReplay(): RunReplayResponse {
  return {
    source: 'telemetry',
    run: {
      run_id: 'run-replay-1234',
      model_id: 'qwen4-35b-a3b-ud-q4_k_m',
      slot_layout: 'qwen4-sensitivity',
      base_expert_slots: 96,
      slots_per_layer: [144, 104, 120, 64],
      hotrod: 1,
      hotrod_budget: 0.03,
      ram_target_bytes: Math.round(11.2 * 1_073_741_824),
    },
    frames: [
      {
        request_id: 'req-1',
        ts_ms: 1_700_000_000_000,
        time: '2026-12-27T10:00:00Z',
        prompt_tokens: 120,
        prefill_tokens: 120,
        completion_tokens: 80,
        decode_tok_s: 19.5,
        decode_ms: 4100,
        total_ms: 4500,
        demand_read_bytes: 120 * 1_048_576,
        prefetch_read_bytes: 40 * 1_048_576,
        exact_hit_rate: 0.94,
        standin_rate: 0.0,
        miss_rate: 0.06,
        footprint_bytes: Math.round(8.2 * 1_073_741_824),
        kv_bytes: 128 * 1_048_576,
        pressure: 'normal',
        layers: [
          { layer: 0, slots: 144, hits: 96, standins: 0, misses: 4, demand_bytes: 4_000_000, entropy: 5.5 },
          { layer: 1, slots: 104, hits: 95, standins: 0, misses: 5, demand_bytes: 5_000_000, entropy: 5.6 },
          { layer: 2, slots: 120, hits: 94, standins: 0, misses: 6, demand_bytes: 6_000_000, entropy: 5.8 },
          { layer: 3, slots: 64, hits: 91, standins: 0, misses: 9, demand_bytes: 9_000_000, entropy: 5.9 },
        ],
      },
      {
        request_id: 'req-2',
        ts_ms: 1_700_000_030_000,
        time: '2026-12-27T10:00:30Z',
        prompt_tokens: 2400,
        prefill_tokens: 2400,
        completion_tokens: 140,
        decode_tok_s: 11.2,
        decode_ms: 1000,
        total_ms: 1200,
        demand_read_bytes: 1500 * 1_048_576,
        prefetch_read_bytes: 300 * 1_048_576,
        exact_hit_rate: 0.62,
        standin_rate: 0.16,
        miss_rate: 0.22,
        footprint_bytes: Math.round(10.6 * 1_073_741_824),
        kv_bytes: 640 * 1_048_576,
        pressure: 'warning',
        layers: [
          { layer: 0, slots: 144, hits: 80, standins: 10, misses: 10, demand_bytes: 12_000_000, entropy: 6.1 },
          { layer: 1, slots: 104, hits: 68, standins: 14, misses: 18, demand_bytes: 22_000_000, entropy: 6.4 },
          { layer: 2, slots: 120, hits: 60, standins: 18, misses: 22, demand_bytes: 28_000_000, entropy: 6.6 },
          { layer: 3, slots: 64, hits: 40, standins: 22, misses: 38, demand_bytes: 58_000_000, entropy: 6.9 },
        ],
      },
    ],
  }
}

describe('layerBreakdown', () => {
  it('computes exact Hit / Bypass / Miss percentages summing to 1', () => {
    const bd = layerBreakdown(75, 10, 15)
    assert.equal(bd.lookups, 100)
    assert.equal(bd.hitPct, 0.75)
    assert.equal(bd.bypassPct, 0.1)
    assert.equal(bd.missPct, 0.15)
    assert.ok(Math.abs(bd.hitPct + bd.bypassPct + bd.missPct - 1) < 1e-6)
  })

  it('handles zero lookups and negative inputs safely', () => {
    const empty = layerBreakdown(0, 0, 0)
    assert.equal(empty.lookups, 0)
    assert.equal(empty.hitPct, 0)
    assert.equal(empty.bypassPct, 0)
    assert.equal(empty.missPct, 0)

    const clamped = layerBreakdown(-5, 4, 6)
    assert.equal(clamped.lookups, 10)
    assert.equal(clamped.bypassPct, 0.4)
    assert.equal(clamped.missPct, 0.6)
  })
})

describe('layerSlotDiff', () => {
  it('computes signed delta, ratio, and formatted label against uniform baseline', () => {
    const gain = layerSlotDiff(144, 96)
    assert.equal(gain.delta, 48)
    assert.equal(gain.ratio, 1.5)
    assert.equal(gain.label, '+48')

    const loss = layerSlotDiff(72, 96)
    assert.equal(loss.delta, -24)
    assert.equal(loss.ratio, 0.75)
    assert.equal(loss.label, '−24')

    const same = layerSlotDiff(96, 96)
    assert.equal(same.delta, 0)
    assert.equal(same.ratio, 1)
    assert.equal(same.label, '0')
  })
})

describe('replayFrameToEngineBayState', () => {
  it('drives 3D cylinder heat, fuel-line flow, HotRod glow, and RAM fill from each frame', () => {
    const replay = sampleReplay()
    const calm = replayFrameToEngineBayState(replay, 0, 'active')
    const burst = replayFrameToEngineBayState(replay, 1, 'active')

    assert.equal(calm.cylinders.length, 4)
    assert.equal(calm.layoutName, 'qwen4-sensitivity')
    assert.equal(calm.hud.tokPerSec, 19.5)
    assert.equal(burst.hud.tokPerSec, 11.2)
    assert.equal(computeFrameSsdMBs(replay.frames[1]!), 1800)

    // Fuel line flow speed and intensity surge on the high-SSD burst frame.
    assert.ok(burst.fuelLines.flowSpeed > calm.fuelLines.flowSpeed)
    assert.ok(burst.fuelLines.intensity > calm.fuelLines.intensity)

    // HotRod ring stays off when standins === 0 and glows when HotRod skips misses.
    assert.equal(calm.hotrod.active, false)
    assert.equal(calm.hotrod.glow, 0)
    assert.equal(burst.hotrod.active, true)
    assert.ok(burst.hotrod.glow > 0.5)

    // Flywheel cooling reservoir rises as footprint/KV grows across the run.
    assert.ok(burst.flywheel.fillRatio > calm.flywheel.fillRatio)
    assert.equal(burst.flywheel.kvUsedMiB, 640)

    // Tightest layer (L3: 64 slots, 38% miss, 22% bypass) runs hottest.
    assert.ok(burst.cylinders[3]!.heat > burst.cylinders[0]!.heat)
    assert.equal(burst.cylinders[3]!.status, 'tight')
  })

  it('switches slot display and layout label cleanly for Active vs. Uniform comparison', () => {
    const replay = sampleReplay()
    const active = replayFrameToEngineBayState(replay, 1, 'active')
    const uniform = replayFrameToEngineBayState(replay, 1, 'uniform')

    assert.equal(active.cylinders[0]!.displaySlots, 144)
    assert.equal(uniform.cylinders[0]!.displaySlots, 96)
    assert.equal(uniform.cylinders[3]!.displaySlots, 96)
    assert.equal(uniform.layoutName, 'uniform')
    // Shrinking L0 from 144 to 96 increases its estimated miss/heat pressure under uniform.
    assert.ok(uniform.cylinders[0]!.heat > active.cylinders[0]!.heat)
  })
})

describe('parseRouteTraceToReplay', () => {
  it('simulates token-by-token Ghost-LFU hits, HotRod bypasses, and KV growth', () => {
    const trace = [
      '# TINYTITAN_ROUTE_TRACE sample',
      '0 0 1 2 3 4',
      '0 1 10 11 12 13',
      '1 0 1 2 3 5',
      '1 1 10 11 14 15',
      '2 0 1 2 3 4',
      '2 1 10 11 12 13',
    ].join('\n')

    const parsed = parseRouteTraceToReplay(trace, {
      fileName: 'sample.trace',
      layoutName: 'custom-cpp',
      slotsPerLayer: [4, 2],
      uniformBase: 8,
      modelName: 'Qwen4',
      hotrodBudget: 0.03,
      ramTargetGb: 11.2,
    })

    assert.equal(parsed.source, 'trace')
    assert.equal(parsed.frames.length, 3)
    assert.equal(parsed.run.slot_layout, 'custom-cpp')
    // Token 0 is completely cold -> 0 hits; layer 1 (cap 2) overflows ranks 2–3 to HotRod stand-ins.
    assert.equal(parsed.frames[0]!.exact_hit_rate, 0)
    assert.equal(parsed.frames[0]!.miss_rate, 0.75)
    assert.equal(parsed.frames[0]!.standin_rate, 0.25)
    // Token 1 reuses resident experts (hits > 0) and continues triggering tail-rank HotRod stand-ins.
    assert.ok((parsed.frames[1]!.exact_hit_rate ?? 0) > 0.5)
    assert.ok((parsed.frames[1]!.standin_rate ?? 0) > 0)
    // KV cache grows strictly across tokens.
    assert.ok((parsed.frames[2]!.kv_bytes ?? 0) > (parsed.frames[0]!.kv_bytes ?? 0))
  })
})
