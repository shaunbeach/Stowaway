// Zero-growth live telemetry adapter & smoothed interpolation state for the
// Engine Bay Live mode. Consumes ONLY the single latest `/v1/telemetry` SSE
// tick + init metadata with fixed-size typed arrays (no growing history array,
// no O(N²) recording buffer).

import {
  cylinderGeometryScale,
  DEFAULT_QWEN4_SLOTS,
  DEFAULT_UNIFORM_BASE,
  defaultLayerType,
  layerSensitivityWeight,
  type CylinderTelemetry,
  type EngineBayState,
  type LayoutComparison,
} from './engineBay.ts'
import type { MacReadings } from './mac.ts'
import type { EngineState, Pressure, TelemetryInit, TelemetryTick } from './telemetry.ts'
import type { Connection } from './useTelemetry.ts'

const MIB = 1_048_576
const GIB = 1_073_741_824
/** Reference random expert SSD ceiling on M4 MacBook Air (~2.2 GB/s). */
const SSD_CEILING_MIBS = 2_200
const IDLE_HEAT = 0.11
const IDLE_FLYWHEEL_RPM = 0.28
const IDLE_FUEL_FLOW = 0.14
const IDLE_FUEL_INTENSITY = 0.07

const clamp = (value: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, value))

export type LiveEngineActivityState = EngineState | 'unloaded' | 'offline'

/**
 * Immutable single-tick snapshot derived strictly from the latest SSE tick.
 * Fixed O(numLayers) size; never retains previous ticks.
 */
export interface LiveTickSnapshot {
  connected: boolean
  connection: Connection
  tsMs: number | null
  engineState: LiveEngineActivityState
  modelName: string
  numLayers: number
  numExperts: number
  activeExperts: number
  uniformBase: number
  layoutName: string
  layerTypes: readonly string[]
  initialSlots: readonly number[]
  activeSlots: readonly number[]
  layerHits: readonly number[]
  layerStandins: readonly number[]
  layerMisses: readonly number[]
  tokPerSec: number
  promptTokPerSec: number
  ssdDemandMiBs: number
  ssdPrefetchMiBs: number
  ssdTotalMiBs: number
  ssdReadTotalMiB: number | null
  footprintGb: number | null
  ramCeilingGb: number | null
  kvUsedMiB: number | null
  expertCacheMiB: number | null
  cacheResidency: number
  pressure: 'normal' | 'warning' | 'critical'
  hotrodBudget: number | null
  hotrodEnabled: boolean
  totalHits: number
  totalStandins: number
  totalMisses: number
  totalLookups: number
  hitRate: number | null
  missRate: number | null
  standinRate: number | null
  standinsPerTok: number
}

/**
 * Fixed-size mutable smoother state for real-time 3D Live rendering.
 * Memory footprint is strictly O(numLayers) (~1 KB for 40 layers) and never
 * grows over session duration.
 */
export interface LiveSmootherState {
  numLayers: number
  lastTickTsMs: number | null
  /** True when the model is actively prefilling or decoding. */
  active: boolean
  connected: boolean
  /** Instantaneous per-layer activity pulse [0, 1], decays smoothly between bursts. */
  layerPulse: Float32Array
  /** Smoothed per-layer thermal color heat [0, 1], decays smoothly to IDLE_HEAT. */
  layerHeat: Float32Array
  /** Smoothed per-layer miss fraction [0, 1]. */
  layerMissEma: Float32Array
  /** Smoothed per-layer stand-in fraction [0, 1]. */
  layerStandinEma: Float32Array
  /** Smoothed per-layer hit fraction [0, 1]. */
  layerHitEma: Float32Array
  /** Target per-layer heat from the most recent tick. */
  targetLayerHeat: Float32Array
  /** Smoothed decode throughput (tok/s). */
  tokPerSec: number
  targetTokPerSec: number
  /** Flywheel angular velocity multiplier mapped to tok/s (smooth idle RPM when idle). */
  flywheelRpm: number
  targetFlywheelRpm: number
  /** Smoothed SSD throughput (MiB/s). */
  ssdMiBs: number
  targetSsdMiBs: number
  /** Smoothed fuel line flow speed & thermal intensity. */
  fuelFlowSpeed: number
  targetFuelFlowSpeed: number
  fuelIntensity: number
  targetFuelIntensity: number
  /** Active cache residency gauge [0.15, 0.96]. */
  cacheResidency: number
  targetCacheResidency: number
  /** Smoothed HotRod stand-ins per token and turbo spool glow [0, 1]. */
  standinsPerTok: number
  targetStandinsPerTok: number
  turboSpool: number
  targetTurboSpool: number
  /** Smoothed cooling reservoir fill ratio [0.12, 0.99]. */
  coolingFill: number
  targetCoolingFill: number
  /** Elapsed time (s) since the last incoming active burst, used for settle checks. */
  quietSec: number
}

function mapPressure(pressure: Pressure | undefined, mac: MacReadings | null): 'normal' | 'warning' | 'critical' {
  if (pressure === 'red') return 'critical'
  if (pressure === 'yellow') return 'warning'
  if (pressure === 'green') return 'normal'
  const macPressure = mac?.moments.at(-1)?.pressure
  if (macPressure === 'critical' || macPressure === 'warning') return macPressure
  return 'normal'
}

/** Extract a single latest-tick snapshot from the SSE feed (zero history retention). */
export function extractLiveSnapshot(
  init: TelemetryInit | null,
  latestTick: TelemetryTick | null,
  connection: Connection,
  mac: MacReadings | null = null,
): LiveTickSnapshot {
  const connected = connection === 'connected' && init !== null
  const hasModel = Boolean(init && init.model.num_layers > 0)
  const numLayers = hasModel ? init!.model.num_layers : DEFAULT_QWEN4_SLOTS.length
  const numExperts = hasModel && init!.model.num_experts > 0 ? init!.model.num_experts : 256
  const activeExperts = hasModel && init!.model.active_experts > 0 ? init!.model.active_experts : 8

  const initialSlots = hasModel && init!.config.slots_per_layer.length === numLayers
    ? init!.config.slots_per_layer
    : (numLayers === DEFAULT_QWEN4_SLOTS.length
        ? DEFAULT_QWEN4_SLOTS
        : Array.from({ length: numLayers }, () => DEFAULT_UNIFORM_BASE))

  const uniformBase = initialSlots.length > 0
    ? Math.max(8, Math.round(initialSlots.reduce((a, b) => a + b, 0) / initialSlots.length / 8) * 8)
    : DEFAULT_UNIFORM_BASE

  const layerTypes = Array.from({ length: numLayers }, (_, i) =>
    init?.model.layer_types[i] ?? defaultLayerType(i, numLayers),
  )

  const unloaded = Boolean(
    connected && hasModel && latestTick && latestTick.state === 'idle' && latestTick.layers.active_slots.length === 0,
  )
  const engineState: LiveEngineActivityState = !connected || !latestTick
    ? 'offline'
    : unloaded
      ? 'unloaded'
      : latestTick.state

  const activeSlots = Array.from({ length: numLayers }, (_, i) =>
    latestTick?.layers.active_slots[i] ?? initialSlots[i] ?? uniformBase,
  )
  const layerHits = Array.from({ length: numLayers }, (_, i) =>
    Math.max(0, latestTick?.layers.exact_hits[i] ?? 0),
  )
  const layerStandins = Array.from({ length: numLayers }, (_, i) =>
    Math.max(0, latestTick?.layers.hotrod_standins[i] ?? 0),
  )
  const layerMisses = Array.from({ length: numLayers }, (_, i) =>
    Math.max(0, latestTick?.layers.misses[i] ?? 0),
  )

  let totalHits = 0
  let totalStandins = 0
  let totalMisses = 0
  let sumInitialSlots = 0
  let sumActiveSlots = 0
  for (let i = 0; i < numLayers; i++) {
    totalHits += layerHits[i]!
    totalStandins += layerStandins[i]!
    totalMisses += layerMisses[i]!
    sumInitialSlots += initialSlots[i] ?? uniformBase
    sumActiveSlots += activeSlots[i] ?? uniformBase
  }
  const totalLookups = totalHits + totalStandins + totalMisses

  const hitRate = totalLookups > 0 ? totalHits / totalLookups : null
  const missRate = totalLookups > 0 ? totalMisses / totalLookups : null
  const standinRate = totalLookups > 0 ? totalStandins / totalLookups : null

  const lookupsPerToken = Math.max(1, numLayers * activeExperts)
  const approxTokensInTick = totalLookups / lookupsPerToken
  const standinsPerTok = approxTokensInTick > 0
    ? Number((totalStandins / approxTokensInTick).toFixed(2))
    : 0

  const working = engineState === 'decoding' || engineState === 'prefill'
  const tokPerSec = connected && latestTick && engineState === 'decoding'
    ? Math.max(0, latestTick.perf.tok_per_sec)
    : 0
  const promptTokPerSec = connected && latestTick && engineState === 'prefill'
    ? Math.max(0, latestTick.perf.prompt_tok_per_sec)
    : 0

  const ssdDemandMiBs = connected && latestTick ? Math.max(0, latestTick.perf.ssd_demand_bytes_per_sec) / MIB : 0
  const ssdPrefetchMiBs = connected && latestTick ? Math.max(0, latestTick.perf.ssd_prefetch_bytes_per_sec) / MIB : 0
  const ssdTotalMiBs = ssdDemandMiBs + ssdPrefetchMiBs
  const ssdReadTotalMiB = connected && latestTick
    ? Number(((latestTick.perf.ssd_demand_bytes_total + latestTick.perf.ssd_prefetch_bytes_total) / MIB).toFixed(1))
    : null

  const ramCeilingGb = init?.config.ram_cap_bytes
    ? Number((init.config.ram_cap_bytes / GIB).toFixed(1))
    : (init?.hardware.total_ram_bytes ? Number((init.hardware.total_ram_bytes / GIB).toFixed(1)) : null)
  const footprintGb = connected && latestTick && latestTick.memory.footprint_bytes > 0
    ? Number((latestTick.memory.footprint_bytes / GIB).toFixed(2))
    : null
  const kvUsedMiB = connected && latestTick
    ? Number((latestTick.memory.kv_cache_bytes / MIB).toFixed(0))
    : null
  const expertCacheMiB = connected && latestTick
    ? Number((latestTick.memory.expert_cache_bytes / MIB).toFixed(0))
    : null

  // Active cache residency: blends retained slot fraction with live RAM hit rate when active.
  const slotRetention = unloaded ? 0.12 : (sumInitialSlots > 0 ? clamp(sumActiveSlots / sumInitialSlots, 0.15, 1) : 0.75)
  const cacheResidency = !connected
    ? 0.35
    : unloaded
      ? 0.15
      : hitRate !== null && working
        ? clamp(slotRetention * 0.45 + hitRate * 0.55, 0.15, 0.96)
        : clamp(slotRetention * 0.85, 0.2, 0.92)

  const hotrodBudget = init?.config.hotrod_budget ?? null
  const hotrodEnabled = hotrodBudget !== null || totalStandins > 0
  const layoutName = !hasModel
    ? 'qwen4-sensitivity'
    : new Set(initialSlots).size > 1 ? 'active-uneven' : 'uniform'

  return {
    connected,
    connection,
    tsMs: latestTick?.ts_ms ?? null,
    engineState,
    modelName: hasModel ? init!.model.name : 'No model loaded',
    numLayers,
    numExperts,
    activeExperts,
    uniformBase,
    layoutName,
    layerTypes,
    initialSlots,
    activeSlots,
    layerHits,
    layerStandins,
    layerMisses,
    tokPerSec,
    promptTokPerSec,
    ssdDemandMiBs,
    ssdPrefetchMiBs,
    ssdTotalMiBs,
    ssdReadTotalMiB,
    footprintGb,
    ramCeilingGb,
    kvUsedMiB,
    expertCacheMiB,
    cacheResidency: Number(cacheResidency.toFixed(3)),
    pressure: mapPressure(latestTick?.memory.pressure, mac),
    hotrodBudget,
    hotrodEnabled,
    totalHits,
    totalStandins,
    totalMisses,
    totalLookups,
    hitRate,
    missRate,
    standinRate,
    standinsPerTok,
  }
}

export function createLiveSmoother(numLayers = DEFAULT_QWEN4_SLOTS.length): LiveSmootherState {
  const n = Math.max(1, numLayers)
  const layerHeat = new Float32Array(n)
  const targetLayerHeat = new Float32Array(n)
  layerHeat.fill(IDLE_HEAT)
  targetLayerHeat.fill(IDLE_HEAT)
  return {
    numLayers: n,
    lastTickTsMs: null,
    active: false,
    connected: false,
    layerPulse: new Float32Array(n),
    layerHeat,
    layerMissEma: new Float32Array(n),
    layerStandinEma: new Float32Array(n),
    layerHitEma: new Float32Array(n),
    targetLayerHeat,
    tokPerSec: 0,
    targetTokPerSec: 0,
    flywheelRpm: IDLE_FLYWHEEL_RPM,
    targetFlywheelRpm: IDLE_FLYWHEEL_RPM,
    ssdMiBs: 0,
    targetSsdMiBs: 0,
    fuelFlowSpeed: IDLE_FUEL_FLOW,
    targetFuelFlowSpeed: IDLE_FUEL_FLOW,
    fuelIntensity: IDLE_FUEL_INTENSITY,
    targetFuelIntensity: IDLE_FUEL_INTENSITY,
    cacheResidency: 0.5,
    targetCacheResidency: 0.5,
    standinsPerTok: 0,
    targetStandinsPerTok: 0,
    turboSpool: 0,
    targetTurboSpool: 0,
    coolingFill: 0.45,
    targetCoolingFill: 0.45,
    quietSec: 0,
  }
}

function ensureLayerCapacity(smoother: LiveSmootherState, numLayers: number): void {
  const n = Math.max(1, numLayers)
  if (smoother.numLayers === n) return
  smoother.numLayers = n
  smoother.layerPulse = new Float32Array(n)
  smoother.layerHeat = new Float32Array(n).fill(IDLE_HEAT)
  smoother.targetLayerHeat = new Float32Array(n).fill(IDLE_HEAT)
  smoother.layerMissEma = new Float32Array(n)
  smoother.layerStandinEma = new Float32Array(n)
  smoother.layerHitEma = new Float32Array(n)
}

/**
 * Ingest a single latest SSE snapshot into the fixed-size smoother.
 * Never allocates growing buffers; updates target scalars and triggers per-layer
 * activity pulses only when a new tick timestamp arrives.
 */
export function ingestLiveSnapshot(smoother: LiveSmootherState, snap: LiveTickSnapshot): void {
  ensureLayerCapacity(smoother, snap.numLayers)

  const isNewTick = snap.tsMs !== null && snap.tsMs !== smoother.lastTickTsMs
  if (snap.tsMs !== null) smoother.lastTickTsMs = snap.tsMs

  const working = snap.connected && (snap.engineState === 'decoding' || snap.engineState === 'prefill')
  smoother.connected = snap.connected
  smoother.active = working

  // Flywheel RPM mapped directly to decode tok/s (smooth idle RPM when idle/disconnected).
  smoother.targetTokPerSec = snap.tokPerSec
  if (snap.engineState === 'decoding' && snap.tokPerSec > 0) {
    smoother.targetFlywheelRpm = IDLE_FLYWHEEL_RPM + clamp(snap.tokPerSec / 22, 0, 1.8) * 3.2
  } else if (snap.engineState === 'prefill' && snap.promptTokPerSec > 0) {
    smoother.targetFlywheelRpm = IDLE_FLYWHEEL_RPM + 0.25 + clamp(snap.promptTokPerSec / 800, 0, 1) * 1.1
  } else {
    smoother.targetFlywheelRpm = IDLE_FLYWHEEL_RPM
  }

  // Fuel Tank & Fuel Lines: cache residency + SSD read throughput (MiB/s) + demand misses.
  smoother.targetCacheResidency = snap.cacheResidency
  smoother.targetSsdMiBs = snap.ssdTotalMiBs
  const ssdLoad = clamp(snap.ssdTotalMiBs / SSD_CEILING_MIBS, 0, 1)
  const demandLoad = clamp(snap.ssdDemandMiBs / (SSD_CEILING_MIBS * 0.75), 0, 1)
  const missLoad = clamp((snap.missRate ?? 0) * 4.2, 0, 1)
  if (working || snap.ssdTotalMiBs >= 1) {
    const intensity = clamp(Math.max(ssdLoad * 0.9, demandLoad, missLoad), IDLE_FUEL_INTENSITY, 1)
    smoother.targetFuelIntensity = intensity
    smoother.targetFuelFlowSpeed = clamp(IDLE_FUEL_FLOW + intensity * 2.25, IDLE_FUEL_FLOW, 2.45)
  } else {
    smoother.targetFuelIntensity = IDLE_FUEL_INTENSITY
    smoother.targetFuelFlowSpeed = IDLE_FUEL_FLOW
  }

  // Bypass Manifold / Turbo: HotRod stand-in rate (stand-ins/tok) & spool intensity.
  smoother.targetStandinsPerTok = working ? snap.standinsPerTok : 0
  if (working && snap.totalStandins > 0) {
    const perLayerStandinLoad = clamp(snap.standinsPerTok / Math.max(8, snap.numLayers * 1.6), 0, 1)
    const rateLoad = clamp((snap.standinRate ?? 0) * 5.2, 0, 1)
    smoother.targetTurboSpool = clamp(0.26 + Math.max(perLayerStandinLoad, rateLoad) * 0.74, 0.26, 1)
  } else {
    smoother.targetTurboSpool = 0
  }

  // Cooling Reservoir: KV + unified memory utilization against ceiling.
  if (snap.ramCeilingGb && snap.footprintGb !== null) {
    const baseFill = snap.footprintGb / snap.ramCeilingGb
    // Small KV emphasis so growing KV visibly nudges fluid level even under a wide cap.
    const kvBonus = snap.kvUsedMiB !== null ? clamp((snap.kvUsedMiB / 1024) / Math.max(2, snap.ramCeilingGb) * 0.12, 0, 0.1) : 0
    smoother.targetCoolingFill = clamp(baseFill + kvBonus, 0.12, 0.99)
  } else if (snap.kvUsedMiB !== null && snap.kvUsedMiB > 0) {
    smoother.targetCoolingFill = clamp(0.28 + (snap.kvUsedMiB / 2048) * 0.55, 0.18, 0.95)
  } else {
    smoother.targetCoolingFill = snap.connected ? 0.35 : 0.22
  }

  // Per-layer cylinder activity pulses & thermal targets.
  const expectedPerLayer = Math.max(1, snap.activeExperts * 4)
  let sawAnyLookup = false
  for (let i = 0; i < snap.numLayers; i++) {
    const hits = snap.layerHits[i] ?? 0
    const standins = snap.layerStandins[i] ?? 0
    const misses = snap.layerMisses[i] ?? 0
    const lookups = hits + standins + misses

    if (lookups > 0) {
      sawAnyLookup = true
      const hitFrac = hits / lookups
      const standinFrac = standins / lookups
      const missFrac = misses / lookups

      if (isNewTick) {
        const volumePulse = clamp(lookups / expectedPerLayer, 0.28, 1)
        const burst = clamp(volumePulse * (0.72 + missFrac * 0.55 + standinFrac * 0.28), 0.25, 1)
        smoother.layerPulse[i] = Math.max(smoother.layerPulse[i] ?? 0, burst)
        // Exponentially smooth per-layer fractions for readout continuity.
        smoother.layerHitEma[i] = (smoother.layerHitEma[i] ?? 0) * 0.35 + hitFrac * 0.65
        smoother.layerStandinEma[i] = (smoother.layerStandinEma[i] ?? 0) * 0.35 + standinFrac * 0.65
        smoother.layerMissEma[i] = (smoother.layerMissEma[i] ?? 0) * 0.35 + missFrac * 0.65
      }

      // Thermal ramp: cool steel-cyan on hits (0.18..0.34), amber on HotRod bypass (0.45..0.68), crimson on SSD misses (0.70..0.98).
      const missHeat = clamp(missFrac / 0.22, 0, 1) * 0.84
      const standinHeat = clamp(standinFrac / 0.28, 0, 1) * 0.52
      const hitBaseline = 0.18 + clamp(lookups / expectedPerLayer, 0, 1) * 0.12
      smoother.targetLayerHeat[i] = clamp(Math.max(hitBaseline, standinHeat, missHeat), IDLE_HEAT, 0.98)
    } else if (!working) {
      smoother.targetLayerHeat[i] = IDLE_HEAT
    }
  }

  if (working || sawAnyLookup || snap.ssdTotalMiBs >= 1) {
    smoother.quietSec = 0
  }
}

/**
 * Advance smoothed interpolation & burst decay by `dtSeconds`.
 * Pure in-place float math — zero heap allocations per frame.
 */
export function stepLiveSmoother(smoother: LiveSmootherState, dtSeconds: number): boolean {
  const dt = clamp(Number.isFinite(dtSeconds) ? dtSeconds : 0, 0, 0.25)
  if (dt <= 0) return false

  let changed = false
  const easeFast = 1 - Math.exp(-dt / 0.22)
  const easeMed = 1 - Math.exp(-dt / 0.42)
  const easeSlow = 1 - Math.exp(-dt / 0.85)
  const pulseDecay = Math.exp(-dt / 0.65)
  const heatRate = smoother.active ? easeFast : easeSlow

  const easeScalar = (cur: number, target: number, alpha: number): number => {
    const next = cur + (target - cur) * alpha
    if (Math.abs(next - cur) > 1e-4) changed = true
    return Math.abs(target - next) < 1e-4 ? target : next
  }

  smoother.tokPerSec = easeScalar(smoother.tokPerSec, smoother.targetTokPerSec, easeMed)
  smoother.flywheelRpm = easeScalar(smoother.flywheelRpm, smoother.targetFlywheelRpm, easeMed)
  smoother.ssdMiBs = easeScalar(smoother.ssdMiBs, smoother.targetSsdMiBs, easeFast)
  smoother.fuelFlowSpeed = easeScalar(smoother.fuelFlowSpeed, smoother.targetFuelFlowSpeed, easeMed)
  smoother.fuelIntensity = easeScalar(smoother.fuelIntensity, smoother.targetFuelIntensity, easeMed)
  smoother.cacheResidency = easeScalar(smoother.cacheResidency, smoother.targetCacheResidency, easeSlow)
  smoother.standinsPerTok = easeScalar(smoother.standinsPerTok, smoother.targetStandinsPerTok, easeMed)
  smoother.turboSpool = easeScalar(smoother.turboSpool, smoother.targetTurboSpool, smoother.active ? easeFast : easeSlow)
  smoother.coolingFill = easeScalar(smoother.coolingFill, smoother.targetCoolingFill, easeSlow)

  let anyPulse = false
  for (let i = 0; i < smoother.numLayers; i++) {
    const p = smoother.layerPulse[i] ?? 0
    if (p > 0.002) {
      const nextP = p * pulseDecay
      smoother.layerPulse[i] = nextP < 0.002 ? 0 : nextP
      changed = true
      anyPulse = true
    } else if (p !== 0) {
      smoother.layerPulse[i] = 0
    }

    const h = smoother.layerHeat[i] ?? IDLE_HEAT
    const th = smoother.targetLayerHeat[i] ?? IDLE_HEAT
    const nextH = h + (th - h) * heatRate
    if (Math.abs(nextH - h) > 1e-4) changed = true
    smoother.layerHeat[i] = Math.abs(th - nextH) < 1e-4 ? th : nextH
  }

  if (!smoother.active && !anyPulse && !changed) {
    smoother.quietSec += dt
  } else if (smoother.active || anyPulse) {
    smoother.quietSec = 0
  }

  return changed || smoother.active || anyPulse
}

/**
 * True when the live engine is disconnected or completely idle and every
 * pulse/heat/spool channel has decayed to rest (allowing redundant renders to skip).
 */
export function isLiveSmootherSettled(smoother: LiveSmootherState): boolean {
  if (smoother.active) return false
  if (smoother.turboSpool > 0.005) return false
  if (Math.abs(smoother.flywheelRpm - smoother.targetFlywheelRpm) > 0.005) return false
  if (Math.abs(smoother.fuelIntensity - smoother.targetFuelIntensity) > 0.005) return false
  if (Math.abs(smoother.coolingFill - smoother.targetCoolingFill) > 0.005) return false
  for (let i = 0; i < smoother.numLayers; i++) {
    if ((smoother.layerPulse[i] ?? 0) > 0.003) return false
    if (Math.abs((smoother.layerHeat[i] ?? IDLE_HEAT) - (smoother.targetLayerHeat[i] ?? IDLE_HEAT)) > 0.005) {
      return false
    }
  }
  return true
}

/**
 * Build an `EngineBayState` snapshot from the single latest SSE tick for HUD,
 * Shop Manual, Synced Layer Map, and initial 3D geometry sizing.
 */
export function buildLiveEngineBayState(
  snap: LiveTickSnapshot,
  comparison: LayoutComparison,
): EngineBayState {
  const numLayers = snap.numLayers
  const uniformBase = snap.uniformBase
  const working = snap.connected && (snap.engineState === 'decoding' || snap.engineState === 'prefill')

  const cylinders: CylinderTelemetry[] = Array.from({ length: numLayers }, (_, layer) => {
    const activeSlots = snap.activeSlots[layer] ?? uniformBase
    const displaySlots = comparison === 'uniform' ? uniformBase : activeSlots
    const { diameter, height } = cylinderGeometryScale(displaySlots, uniformBase)

    const hits = snap.layerHits[layer] ?? 0
    const standins = snap.layerStandins[layer] ?? 0
    const misses = snap.layerMisses[layer] ?? 0
    const lookups = hits + standins + misses

    const hitRate = lookups > 0 ? Number((hits / lookups).toFixed(4)) : null
    const missRate = lookups > 0 ? Number((misses / lookups).toFixed(4)) : null
    const standinRate = lookups > 0 ? Number((standins / lookups).toFixed(4)) : null
    const sens = layerSensitivityWeight(layer, numLayers)

    const heat = lookups > 0
      ? clamp(
          Math.max(
            0.18 + clamp(lookups / Math.max(1, snap.activeExperts * 4), 0, 1) * 0.12,
            clamp((standinRate ?? 0) / 0.28, 0, 1) * 0.52,
            clamp((missRate ?? 0) / 0.22, 0, 1) * 0.84,
          ),
          IDLE_HEAT,
          0.98,
        )
      : IDLE_HEAT

    const pulse = lookups > 0
      ? clamp((lookups / Math.max(1, snap.activeExperts * 4)) * (0.72 + (missRate ?? 0) * 0.55), 0.25, 1)
      : 0

    const kldContribution = clamp(((standinRate ?? 0) * 4.5 + (missRate ?? 0) * 1.1 + 0.05) * sens, 0, 1)
    const status: CylinderTelemetry['status'] =
      missRate !== null && missRate >= 0.09
        ? 'tight'
        : missRate !== null && missRate <= 0.03
          ? 'spare'
          : 'balanced'

    return {
      layer,
      layerType: snap.layerTypes[layer] ?? defaultLayerType(layer, numLayers),
      activeSlots,
      uniformSlots: uniformBase,
      displaySlots,
      diameterScale: diameter,
      heightScale: height,
      hitRate,
      missRate,
      standinRate,
      demandRatio: null,
      pressure: null,
      effectiveExperts: null,
      kldContribution: Number(kldContribution.toFixed(3)),
      heat: Number(heat.toFixed(3)),
      pulse: Number(pulse.toFixed(3)),
      status,
    }
  })

  const ssdLoad = clamp(snap.ssdTotalMiBs / SSD_CEILING_MIBS, 0, 1)
  const missLoad = clamp((snap.missRate ?? 0) * 4.2, 0, 1)
  const lineIntensity = working || snap.ssdTotalMiBs >= 1
    ? clamp(Math.max(ssdLoad * 0.9, missLoad), IDLE_FUEL_INTENSITY, 1)
    : IDLE_FUEL_INTENSITY
  const lineFlowSpeed = working || snap.ssdTotalMiBs >= 1
    ? clamp(IDLE_FUEL_FLOW + lineIntensity * 2.25, IDLE_FUEL_FLOW, 2.45)
    : IDLE_FUEL_FLOW

  const turboActive = working && snap.totalStandins > 0
  const turboGlow = turboActive
    ? clamp(0.26 + Math.max(clamp(snap.standinsPerTok / Math.max(8, numLayers * 1.6), 0, 1), clamp((snap.standinRate ?? 0) * 5.2, 0, 1)) * 0.74, 0.26, 1)
    : 0

  const flywheelRpm = snap.engineState === 'decoding' && snap.tokPerSec > 0
    ? IDLE_FLYWHEEL_RPM + clamp(snap.tokPerSec / 22, 0, 1.8) * 3.2
    : snap.engineState === 'prefill' && snap.promptTokPerSec > 0
      ? IDLE_FLYWHEEL_RPM + 0.25 + clamp(snap.promptTokPerSec / 800, 0, 1) * 1.1
      : IDLE_FLYWHEEL_RPM

  const fillRatio = snap.ramCeilingGb && snap.footprintGb !== null
    ? clamp(snap.footprintGb / snap.ramCeilingGb, 0.12, 0.99)
    : (snap.connected ? 0.35 : 0.22)

  const stateTag = !snap.connected
    ? 'Live · Offline'
    : snap.engineState === 'decoding'
      ? 'Live · Generating'
      : snap.engineState === 'prefill'
        ? 'Live · Reading prompt'
        : snap.engineState === 'unloaded'
          ? 'Live · Model unloaded'
          : 'Live · Idle'

  return {
    mode: 'live',
    comparison,
    preset: turboActive ? 'hotrod_bypass' : lineIntensity > 0.65 ? 'ssd_stall' : 'cache_hit',
    sourceLabel: stateTag,
    modelName: snap.modelName,
    layoutName: comparison === 'uniform' ? 'uniform' : snap.layoutName,
    uniformBase,
    cylinders,
    hud: {
      tokPerSec: snap.connected ? Number(snap.tokPerSec.toFixed(1)) : null,
      ssdMBs: snap.connected ? Math.round(snap.ssdTotalMiBs) : null,
      hitPct: snap.hitRate,
      bypassPct: snap.standinRate,
      ramGb: snap.footprintGb,
      ramCeilingGb: snap.ramCeilingGb,
    },
    fuelTank: {
      label: snap.connected ? 'Live SSD pool' : 'Server offline',
      totalReadMiB: snap.ssdReadTotalMiB,
      fillLevel: snap.cacheResidency,
      cacheResidency: snap.cacheResidency,
    },
    fuelLines: {
      flowSpeed: Number(lineFlowSpeed.toFixed(2)),
      intensity: Number(lineIntensity.toFixed(3)),
      missRate: snap.missRate,
      demandCV: null,
    },
    hotrod: {
      active: turboActive,
      budget: snap.hotrodBudget,
      standinRate: snap.standinRate,
      standinsPerTok: working ? snap.standinsPerTok : 0,
      glow: Number(turboGlow.toFixed(3)),
    },
    flywheel: {
      ramTargetGb: snap.ramCeilingGb,
      ramUsedGb: snap.footprintGb,
      fillRatio: Number(fillRatio.toFixed(3)),
      headroomGb: snap.ramCeilingGb !== null && snap.footprintGb !== null
        ? Number(Math.max(0, snap.ramCeilingGb - snap.footprintGb).toFixed(2))
        : null,
      promptCacheRamMiB: null,
      kvUsedMiB: snap.kvUsedMiB,
      pressure: snap.pressure,
      rpmScale: Number(flywheelRpm.toFixed(3)),
    },
  }
}
