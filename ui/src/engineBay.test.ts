import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  buildEngineBayState, CAMERA_PRESETS, cylinderGeometryScale, DEFAULT_QWEN4_SLOTS, DEFAULT_UNIFORM_BASE,
  ENGINE_PARTS, layerCycleStage, layerManualCard, normalizeLayerHeat, OPERATING_PRESET_ORDER,
  PATH_STEPS, SHOP_MANUAL, SUBSYSTEM_ORDER,
} from './engineBay.ts'
import type { LayerFitRow, LayoutFitRun, LayoutFitScope } from './explore.ts'
import type { SavedLayoutSummary } from './layouts.ts'

const makeLayerRow = (
  layer: number, slots: number, miss: number, standin: number, demandRatio: number, pressure: number,
  status: LayerFitRow['status'],
): LayerFitRow => ({
  layer, slots, effective_experts: slots * pressure, pressure, demand_share: demandRatio / 4, demand_ratio: demandRatio,
  miss_rate: miss, standin_rate: standin, churn: 0.6, entropy_sd: 0.12, status,
})

test('cylinder geometry scales proportionally with slot count and stays bounded', () => {
  const uniform = cylinderGeometryScale(96, 96)
  const large = cylinderGeometryScale(144, 96)
  const small = cylinderGeometryScale(64, 96)
  assert.ok(large.diameter > uniform.diameter && large.height > uniform.height)
  assert.ok(small.diameter < uniform.diameter && small.height < uniform.height)

  const tiny = cylinderGeometryScale(8, 256)
  const huge = cylinderGeometryScale(512, 32)
  assert.ok(tiny.diameter >= 0.62 && tiny.height >= 0.58)
  assert.ok(huge.diameter <= 1.38 && huge.height <= 1.48)
})

test('heat normalization ranks hotter tight layers above cool spare layers and handles null fallback', () => {
  const inspectHeat = normalizeLayerHeat(null, null, null, 0.8)
  assert.ok(inspectHeat >= 0.1 && inspectHeat <= 0.5)

  const cool = normalizeLayerHeat(0.02, 0.6, 0.7, 0.5)
  const warm = normalizeLayerHeat(0.07, 1.1, 1.0, 0.5)
  const hot = normalizeLayerHeat(0.13, 1.8, 1.35, 0.5)
  assert.ok(cool < warm && warm < hot)
  assert.ok(cool >= 0 && hot <= 1)
})

test('inspect mode falls back cleanly to 40-layer Qwen4 default when no telemetry is loaded', () => {
  const state = buildEngineBayState({ mode: 'inspect', comparison: 'active' })
  assert.equal(state.mode, 'inspect')
  assert.equal(state.cylinders.length, DEFAULT_QWEN4_SLOTS.length)
  assert.equal(state.uniformBase, DEFAULT_UNIFORM_BASE)
  assert.equal(state.layoutName, 'qwen4-sensitivity')
  // L14 (152 slots) is visibly larger than L19 (64 slots).
  assert.ok(state.cylinders[14]!.diameterScale > state.cylinders[19]!.diameterScale)
  assert.ok(state.cylinders[14]!.heightScale > state.cylinders[19]!.heightScale)

  const uniform = buildEngineBayState({ mode: 'inspect', comparison: 'uniform' })
  assert.equal(uniform.layoutName, 'uniform')
  assert.equal(uniform.cylinders[14]!.displaySlots, DEFAULT_UNIFORM_BASE)
  assert.equal(uniform.cylinders[19]!.displaySlots, DEFAULT_UNIFORM_BASE)
  assert.equal(uniform.cylinders[14]!.heightScale, uniform.cylinders[19]!.heightScale)
})

test('inspect mode uses a selected saved layout when provided', () => {
  const saved: SavedLayoutSummary = {
    name: 'cpp-code', model_id: 'qwen4-35b-a3b', num_layers: 4, reference_base: 88,
    slots: [120, 96, 80, 56],
  }
  const state = buildEngineBayState({ mode: 'inspect', comparison: 'active', savedLayout: saved })
  assert.equal(state.layoutName, 'cpp-code')
  assert.equal(state.cylinders.length, 4)
  assert.deepEqual(state.cylinders.map((c) => c.displaySlots), [120, 96, 80, 56])
  assert.ok(state.cylinders[0]!.heightScale > state.cylinders[3]!.heightScale)
})

test('telemetry mode drives cylinder heat, fuel-line flow, HotRod glow, RAM gauge, and uniform comparison', () => {
  const scope: LayoutFitScope = {
    replies: 40, runs: 2, num_layers: 4, stability_r: 0.91, stability_p10: 0.78, run_stability_r: 0.95,
    demand_cv: 0.38, top5_demand_share: 1.0,
    layers: [
      makeLayerRow(0, 128, 0.02, 0.04, 0.65, 0.7, 'spare'),
      makeLayerRow(1, 96, 0.05, 0.08, 1.0, 0.95, 'balanced'),
      makeLayerRow(2, 64, 0.12, 0.15, 1.7, 1.3, 'tight'),
      makeLayerRow(3, 64, 0.04, 0.09, 0.65, 0.85, 'balanced'),
    ],
  }
  const uniformScope: LayoutFitScope = {
    ...scope, demand_cv: 0.74,
    layers: [
      makeLayerRow(0, 88, 0.11, 0.12, 1.8, 1.25, 'tight'),
      makeLayerRow(1, 88, 0.05, 0.08, 1.0, 0.95, 'balanced'),
      makeLayerRow(2, 88, 0.04, 0.06, 0.6, 0.8, 'spare'),
      makeLayerRow(3, 88, 0.04, 0.06, 0.6, 0.8, 'spare'),
    ],
  }
  const run: LayoutFitRun = {
    run_id: 'run-abc12345', day: '2026-12-27', first_ms: 1, last_ms: 2, replies: 40,
    layout: 'qwen4-sensitivity', hotrod: 1, hotrod_budget: 0.02,
    launch: {
      ram_gb: 11.3, prompt_cache_ram_mib: 0, hotrod: 1, hotrod_budget: 0.02, hotrod_min_rank: 1,
      reasoning_budget: 16384, reasoning_budget_message: null, no_mmproj: true,
      thinking: 'high', concurrency: 1, port: 8081, max_context: 262144, kv_bits: 8,
    },
  }

  const active = buildEngineBayState({
    mode: 'telemetry', comparison: 'active',
    telemetry: { modelId: 'qwen4-35b-a3b-ud-q4_k_m_4-Bit', layoutName: 'qwen4-sensitivity', scope, uniformScope, run },
  })
  assert.equal(active.mode, 'telemetry')
  assert.equal(active.hotrod.active, true)
  assert.equal(active.hotrod.budget, 0.02)
  assert.ok(active.hotrod.glow > 0.3)
  assert.equal(active.flywheel.ramTargetGb, 11.3)
  assert.equal(active.flywheel.promptCacheRamMiB, 0)
  // Tight L2 is hotter than spare L0.
  assert.ok(active.cylinders[2]!.heat > active.cylinders[0]!.heat)

  const uni = buildEngineBayState({
    mode: 'telemetry', comparison: 'uniform',
    telemetry: { modelId: 'qwen4-35b-a3b-ud-q4_k_m_4-Bit', layoutName: 'qwen4-sensitivity', scope, uniformScope, run },
  })
  assert.equal(uni.layoutName, 'uniform')
  assert.equal(uni.cylinders[0]!.displaySlots, 88)
  // Under uniform telemetry, L0 spikes hot while L2 cools down.
  assert.ok(uni.cylinders[0]!.heat > active.cylinders[0]!.heat)
  assert.ok(uni.fuelLines.intensity > active.fuelLines.intensity)

  // Every subsystem and cylinder produces a complete Shop Manual card.
  for (const id of SUBSYSTEM_ORDER) {
    assert.ok(SHOP_MANUAL[id].tuning.length > 0)
  }
  const card = layerManualCard(active.cylinders[2]!, active)
  assert.match(card.title, /Cylinder L2/)
  assert.match(card.subtitle, /64 slots/)
})

test('telemetry mode falls back to inspect cutaway cleanly when neither run nor live feed is available', () => {
  const fallback = buildEngineBayState({ mode: 'telemetry', comparison: 'active', telemetry: null, live: null })
  assert.equal(fallback.mode, 'inspect')
  assert.equal(fallback.cylinders.length, 40)
})

test('guided path steps have sequential badges, focused subsystems, cameras, and manual cards', () => {
  for (const pathId of ['context', 'experts', 'hotrod'] as const) {
    const steps = PATH_STEPS[pathId]
    assert.ok(steps.length >= 3, `${pathId} should have at least 3 steps`)
    steps.forEach((step, idx) => {
      assert.equal(step.step, idx + 1)
      assert.ok(step.focusSubsystems.length > 0)
      assert.equal(step.anchor.length, 3)
      assert.equal(step.cameraPos.length, 3)
      assert.equal(step.cameraTarget.length, 3)
      assert.ok(step.manual.title.length > 0 && step.manual.tuning.length > 0)
    })
  }
  // Context path highlights DeltaNet, Layer 2 N-Gram, and QSA stages.
  assert.equal(PATH_STEPS.context.some((s) => s.focusLayerKind === 'deltanet'), true)
  assert.equal(PATH_STEPS.context.some((s) => s.focusLayerKind === 'ngram'), true)
  assert.equal(PATH_STEPS.context.some((s) => s.focusLayerKind === 'qsa'), true)
})

test('operating-state presets drive HUD metrics, flow speed, HotRod glow, and cylinder heat', () => {
  const states = Object.fromEntries(
    OPERATING_PRESET_ORDER.map((preset) => [preset, buildEngineBayState({ mode: 'inspect', comparison: 'active', preset })]),
  )
  const hit = states.cache_hit!
  const warm = states.warm_miss!
  const bypass = states.hotrod_bypass!
  const stall = states.ssd_stall!

  assert.ok((hit.hud.tokPerSec ?? 0) > (warm.hud.tokPerSec ?? 0))
  assert.ok((warm.hud.tokPerSec ?? 0) > (stall.hud.tokPerSec ?? 0))
  assert.ok((hit.hud.ssdMBs ?? 0) < (warm.hud.ssdMBs ?? 0) && (warm.hud.ssdMBs ?? 0) < (stall.hud.ssdMBs ?? 0))
  assert.ok(hit.fuelLines.intensity < warm.fuelLines.intensity && warm.fuelLines.intensity < stall.fuelLines.intensity)
  assert.ok(hit.cylinders[0]!.heat < warm.cylinders[0]!.heat && warm.cylinders[0]!.heat < stall.cylinders[0]!.heat)
  assert.equal(bypass.hotrod.active, true)
  assert.ok(bypass.hotrod.glow > 0.7 && (bypass.hud.bypassPct ?? 0) > 0)
  assert.equal(hit.hotrod.active, false)
  assert.equal(hit.hotrod.glow, 0)
  assert.ok(stall.flywheel.fillRatio > hit.flywheel.fillRatio)
})

test('layerCycleStage maps 40 layers onto repeating DeltaNet x3 -> QSA cadence and highlights L2 n-gram', () => {
  assert.deepEqual(
    [0, 1, 2, 3, 4, 7, 39].map((layer) => layerCycleStage(layer, 40).stageName),
    ['DeltaNet', 'DeltaNet', 'DeltaNet', 'QSA', 'DeltaNet', 'QSA', 'QSA'],
  )
  assert.equal(layerCycleStage(2, 40).hasNgramLookup, true)
  assert.equal(layerCycleStage(6, 40).hasNgramLookup, false)
  assert.equal(layerCycleStage(14, 40).cycleIndex, 3)
  assert.equal(layerCycleStage(14, 40).stageIndex, 2)
  assert.equal(layerCycleStage(99, 40).layer, 39)
  assert.equal(layerCycleStage(-5, 40).layer, 0)
})

test('camera presets cover all seven views and parts registry maps every subsystem', () => {
  assert.deepEqual(
    CAMERA_PRESETS.map((c) => c.label),
    ['3/4', 'Front', 'Rear', 'Top', 'Left', 'Right', 'Under'],
  )
  const covered = new Set(ENGINE_PARTS.map((p) => p.subsystem))
  for (const id of SUBSYSTEM_ORDER) {
    assert.ok(covered.has(id), `parts list should cover ${id}`)
  }
})
