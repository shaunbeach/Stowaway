import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  buildLiveEngineBayState,
  createLiveSmoother,
  extractLiveSnapshot,
  ingestLiveSnapshot,
  isLiveSmootherSettled,
  stepLiveSmoother,
} from './engineBayLive.ts'
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'

function sampleInit(numLayers = 4): TelemetryInit {
  return {
    schema_version: 2,
    model: {
      name: 'qwen4-35b-a3b-ud-q4_k_m',
      architecture: 'qwen3_next',
      num_layers: numLayers,
      num_experts: 256,
      active_experts: 8,
      layer_types: ['deltanet', 'deltanet', 'deltanet', 'qsa'].slice(0, numLayers),
    },
    config: {
      hotrod_budget: 0.02,
      elastic_slots: false,
      ram_cap_bytes: Math.round(11.2 * 1_073_741_824),
      max_context: 262144,
      slots_per_layer: [144, 112, 128, 96].slice(0, numLayers),
    },
    hardware: {
      total_ram_bytes: 16 * 1_073_741_824,
      wired_limit_bytes: 12 * 1_073_741_824,
    },
  }
}

function makeTick(overrides: Partial<TelemetryTick> & { ts_ms: number }): TelemetryTick {
  return {
    ts_ms: overrides.ts_ms,
    state: overrides.state ?? 'decoding',
    perf: overrides.perf ?? {
      tok_per_sec: 18.5,
      prompt_tok_per_sec: 0,
      context_used: 1024,
      ssd_demand_bytes_per_sec: 900 * 1_048_576,
      ssd_prefetch_bytes_per_sec: 200 * 1_048_576,
      ssd_demand_bytes_total: 512 * 1_048_576,
      ssd_prefetch_bytes_total: 128 * 1_048_576,
    },
    memory: overrides.memory ?? {
      footprint_bytes: Math.round(9.8 * 1_073_741_824),
      pinned_non_experts_bytes: 2 * 1_073_741_824,
      expert_cache_bytes: 7 * 1_073_741_824,
      kv_cache_bytes: 480 * 1_048_576,
      swap_used_bytes: 0,
      pressure: 'green',
    },
    layers: overrides.layers ?? {
      active_slots: [144, 112, 128, 96],
      exact_hits: [56, 48, 36, 20],
      hotrod_standins: [4, 8, 12, 16],
      misses: [4, 8, 16, 28],
    },
  }
}

describe('Engine Bay Live zero-growth telemetry adapter', () => {
  it('maps live SSE fields onto cylinders, fuel lines, HotRod turbo, and flywheel/cooling accurately', () => {
    const init = sampleInit(4)
    const tick = makeTick({ ts_ms: 10_000 })
    const snap = extractLiveSnapshot(init, tick, 'connected')

    assert.equal(snap.connected, true)
    assert.equal(snap.engineState, 'decoding')
    assert.equal(snap.tokPerSec, 18.5)
    assert.equal(Math.round(snap.ssdTotalMiBs), 1100)
    // Total lookups = 4*64 = 256; lookupsPerTok = 4*8 = 32 -> 8 tokens; total stand-ins = 40 -> 5.0 stand-ins/tok.
    assert.equal(snap.standinsPerTok, 5)

    const state = buildLiveEngineBayState(snap, 'active')
    assert.equal(state.mode, 'live')
    assert.equal(state.hud.tokPerSec, 18.5)
    assert.equal(state.hud.ssdMBs, 1100)
    assert.equal(state.hotrod.active, true)
    assert.equal(state.hotrod.standinsPerTok, 5)
    assert.ok(state.hotrod.glow > 0.4)
    assert.ok(state.fuelLines.intensity > 0.45)
    assert.ok((state.flywheel.rpmScale ?? 0) > 2.0)
    assert.ok(state.flywheel.fillRatio > 0.8)
    assert.equal(state.flywheel.kvUsedMiB, 480)
    // L3 has highest miss rate (28/64 = 43.75%) so it runs hotter than L0 (4/64 = 6.25%).
    assert.ok(state.cylinders[3]!.heat > state.cylinders[0]!.heat)
    assert.ok((state.cylinders[3]!.pulse ?? 0) > 0.5)
  })

  it('pulses cylinders on bursts and smoothly decays back to idle glow & idle RPM without growing state', () => {
    const init = sampleInit(4)
    const smoother = createLiveSmoother(4)

    // Pin typed-array identities and initial key shape to guarantee zero-growth in-place updates across 2,000 ticks.
    const initialKeyCount = Object.keys(smoother).length
    const pulseBuf = smoother.layerPulse
    const heatBuf = smoother.layerHeat
    const missBuf = smoother.layerMissEma

    // Ingest 2,000 sequential 400 ms ticks while generating.
    for (let i = 0; i < 2000; i++) {
      const tick = makeTick({ ts_ms: 1000 + i * 400 })
      ingestLiveSnapshot(smoother, extractLiveSnapshot(init, tick, 'connected'))
      stepLiveSmoother(smoother, 0.067) // ~15 fps step
    }

    assert.equal(smoother.layerPulse, pulseBuf, 'must reuse fixed Float32Array without reallocation')
    assert.equal(smoother.layerHeat, heatBuf)
    assert.equal(smoother.layerMissEma, missBuf)
    assert.equal(Object.keys(smoother).length, initialKeyCount, 'no hidden growing properties or arrays added')
    for (const val of Object.values(smoother)) {
      assert.equal(Array.isArray(val), false, 'smoother must never hold growing JS arrays')
      if (val instanceof Float32Array) {
        assert.equal(val.length, 4, 'typed arrays remain fixed at numLayers')
      }
    }

    const hotPulseL3 = smoother.layerPulse[3]!
    const hotHeatL3 = smoother.layerHeat[3]!
    const activeRpm = smoother.flywheelRpm
    const activeSpool = smoother.turboSpool
    assert.ok(hotPulseL3 > 0.4)
    assert.ok(hotHeatL3 > 0.65)
    assert.ok(activeRpm > 2.0)
    assert.ok(activeSpool > 0.4)
    assert.equal(isLiveSmootherSettled(smoother), false)

    // Now model finishes generating and goes idle.
    const idleTick = makeTick({
      ts_ms: 900_000,
      state: 'idle',
      perf: {
        tok_per_sec: 0,
        prompt_tok_per_sec: 0,
        context_used: 2048,
        ssd_demand_bytes_per_sec: 0,
        ssd_prefetch_bytes_per_sec: 0,
        ssd_demand_bytes_total: 512 * 1_048_576,
        ssd_prefetch_bytes_total: 128 * 1_048_576,
      },
      layers: {
        active_slots: [144, 112, 128, 96],
        exact_hits: [0, 0, 0, 0],
        hotrod_standins: [0, 0, 0, 0],
        misses: [0, 0, 0, 0],
      },
    })
    ingestLiveSnapshot(smoother, extractLiveSnapshot(init, idleTick, 'connected'))

    // Step 10 seconds of idle frames (~150 steps at 15 fps).
    for (let f = 0; f < 150; f++) {
      stepLiveSmoother(smoother, 0.067)
    }

    assert.equal(smoother.layerPulse[3], 0, 'cylinder pulse decays smoothly to 0')
    assert.ok(smoother.layerHeat[3]! < 0.15, 'cylinder heat decays smoothly to idle glow')
    assert.ok(smoother.turboSpool < 0.01, 'HotRod turbo spools down to rest')
    assert.ok(smoother.flywheelRpm > 0.1 && smoother.flywheelRpm < 0.5, 'flywheel eases to smooth idle RPM')
    assert.equal(isLiveSmootherSettled(smoother), true)
  })

  it('handles offline / disconnected state gracefully with smooth idle defaults and zero errors', () => {
    const snap = extractLiveSnapshot(null, null, 'offline')
    assert.equal(snap.connected, false)
    assert.equal(snap.engineState, 'offline')
    assert.equal(snap.numLayers, 40)
    assert.equal(snap.tokPerSec, 0)

    const state = buildLiveEngineBayState(snap, 'active')
    assert.equal(state.cylinders.length, 40)
    assert.equal(state.hud.tokPerSec, null)
    assert.equal(state.hotrod.active, false)
    assert.equal(state.hotrod.glow, 0)
    assert.ok((state.flywheel.rpmScale ?? 0) > 0 && (state.flywheel.rpmScale ?? 0) < 0.5)

    const smoother = createLiveSmoother(40)
    ingestLiveSnapshot(smoother, snap)
    for (let i = 0; i < 60; i++) stepLiveSmoother(smoother, 0.1)
    assert.equal(isLiveSmootherSettled(smoother), true)
  })
})
