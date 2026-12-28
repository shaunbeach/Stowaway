// Pure data adapter and client-side TINYTITAN_ROUTE_TRACE simulator for the
// Engine Bay Run Replay transport and Synced Layer Map.
// Kept free of DOM/WebGL imports for direct `node --test` coverage.

import {
  cylinderGeometryScale,
  DEFAULT_UNIFORM_BASE,
  defaultLayerType,
  layerSensitivityWeight,
  normalizeLayerHeat,
  type CylinderTelemetry,
  type EngineBayState,
  type LayoutComparison,
} from './engineBay.ts'
import type { RunLaunchConfig } from './explore.ts'
import { ask } from './history.ts'

export type ReplaySpeed = 0.5 | 1 | 2 | 4
export const REPLAY_SPEEDS: readonly ReplaySpeed[] = [0.5, 1, 2, 4]

export interface RunReplayLayer {
  layer: number
  slots: number | null
  hits: number
  standins: number
  misses: number
  demand_bytes: number
  entropy: number | null
}

export interface RunReplayFrame {
  request_id: string
  ts_ms: number | null
  time: string | null
  prompt_tokens: number | null
  prefill_tokens: number | null
  completion_tokens: number | null
  decode_tok_s: number | null
  decode_ms: number | null
  total_ms: number | null
  demand_read_bytes: number | null
  prefetch_read_bytes: number | null
  exact_hit_rate: number | null
  standin_rate: number | null
  miss_rate: number | null
  footprint_bytes: number | null
  kv_bytes: number | null
  pressure: string | null
  layers: RunReplayLayer[]
  /** Optional display label (e.g. `Token 42` for route-trace replay). */
  label?: string
}

export interface RunReplayMeta {
  run_id: string
  model_id: string
  slot_layout: string
  base_expert_slots: number | null
  slots_per_layer: number[] | null
  hotrod: number | null
  hotrod_budget: number | null
  ram_target_bytes: number | null
  launch?: RunLaunchConfig
}

export interface RunReplayResponse {
  run: RunReplayMeta
  frames: RunReplayFrame[]
  source?: 'telemetry' | 'trace'
}

export interface LayerBreakdown {
  lookups: number
  hits: number
  standins: number
  misses: number
  hitPct: number
  bypassPct: number
  missPct: number
}

export interface LayerSlotDiff {
  activeSlots: number
  uniformSlots: number
  delta: number
  ratio: number
  label: string
}

const clamp = (value: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, value))

export const askRunReplay = (
  runId: string,
  limit = 200,
  signal: AbortSignal,
): Promise<RunReplayResponse> =>
  ask<RunReplayResponse>('run_replay', { run_id: runId, limit: String(limit) }, signal)

/** Exact per-layer RAM Hit / HotRod Bypass / SSD Miss breakdown (sums to 1 when lookups > 0). */
export function layerBreakdown(hits: number, standins: number, misses: number): LayerBreakdown {
  const safeHits = Math.max(0, Number.isFinite(hits) ? hits : 0)
  const safeStandins = Math.max(0, Number.isFinite(standins) ? standins : 0)
  const safeMisses = Math.max(0, Number.isFinite(misses) ? misses : 0)
  const lookups = safeHits + safeStandins + safeMisses
  if (lookups <= 0) {
    return { lookups: 0, hits: 0, standins: 0, misses: 0, hitPct: 0, bypassPct: 0, missPct: 0 }
  }
  const hitPct = safeHits / lookups
  const bypassPct = safeStandins / lookups
  const missPct = safeMisses / lookups
  return {
    lookups,
    hits: safeHits,
    standins: safeStandins,
    misses: safeMisses,
    hitPct: Number(hitPct.toFixed(4)),
    bypassPct: Number(bypassPct.toFixed(4)),
    missPct: Number(missPct.toFixed(4)),
  }
}

/** Compute active-vs-uniform slot delta and ratio for a single layer. */
export function layerSlotDiff(activeSlots: number, uniformSlots: number): LayerSlotDiff {
  const safeActive = Math.max(0, Math.round(activeSlots))
  const safeUniform = Math.max(0, Math.round(uniformSlots))
  const delta = safeActive - safeUniform
  const ratio = safeUniform > 0 ? Number((safeActive / safeUniform).toFixed(3)) : 1
  const label = delta === 0 ? '0' : delta > 0 ? `+${delta}` : `−${Math.abs(delta)}`
  return { activeSlots: safeActive, uniformSlots: safeUniform, delta, ratio, label }
}

/** Derive SSD throughput in MB/s for one replay frame from read bytes and elapsed time. */
export function computeFrameSsdMBs(frame: RunReplayFrame): number | null {
  const demand = Math.max(0, frame.demand_read_bytes ?? 0)
  const prefetch = Math.max(0, frame.prefetch_read_bytes ?? 0)
  const totalBytes = demand + prefetch
  const durationMs = (frame.decode_ms && frame.decode_ms > 0)
    ? frame.decode_ms
    : (frame.total_ms && frame.total_ms > 0 ? frame.total_ms : null)
  if (durationMs === null) {
    if (totalBytes === 0 && frame.demand_read_bytes === null && frame.prefetch_read_bytes === null) return null
    return 0
  }
  const mb = totalBytes / 1_048_576
  return Math.round(mb / (durationMs / 1000))
}

/** Infer a clean uniform baseline (multiple of 8) from run metadata or frame slots. */
export function inferUniformBase(run: RunReplayMeta, layers: readonly RunReplayLayer[]): number {
  if (run.base_expert_slots && run.base_expert_slots >= 8) return run.base_expert_slots
  const source = run.slots_per_layer && run.slots_per_layer.length > 0
    ? run.slots_per_layer
    : layers.map((l) => l.slots).filter((v): v is number => v !== null && v > 0)
  if (source.length === 0) return DEFAULT_UNIFORM_BASE
  const mean = source.reduce((a, b) => a + b, 0) / source.length
  return Math.max(8, Math.round(mean / 8) * 8)
}

/** Map a recorded telemetry frame (or route-trace token frame) onto EngineBayState. */
export function replayFrameToEngineBayState(
  replay: RunReplayResponse,
  frameIndex: number,
  comparison: LayoutComparison,
): EngineBayState {
  const totalFrames = replay.frames.length
  const safeIndex = totalFrames > 0 ? clamp(Math.floor(frameIndex), 0, totalFrames - 1) : 0
  const frame = replay.frames[safeIndex]
  const run = replay.run
  const sortedLayers = frame ? [...frame.layers].sort((a, b) => a.layer - b.layer) : []
  const numLayers = sortedLayers.length || run.slots_per_layer?.length || 40
  const uniformBase = inferUniformBase(run, sortedLayers)

  const totalDemandBytes = sortedLayers.reduce((sum, r) => sum + Math.max(0, r.demand_bytes || 0), 0)
  const meanDemandBytes = sortedLayers.length > 0 ? totalDemandBytes / sortedLayers.length : 0

  let sumHits = 0
  let sumStandins = 0
  let sumMisses = 0
  let demandSqDev = 0

  const cylinders: CylinderTelemetry[] = Array.from({ length: numLayers }, (_, idx) => {
    const row = sortedLayers[idx]
    const layer = row?.layer ?? idx
    const activeSlots = row?.slots ?? run.slots_per_layer?.[layer] ?? uniformBase
    const displaySlots = comparison === 'uniform' ? uniformBase : activeSlots
    const { diameter, height } = cylinderGeometryScale(displaySlots, uniformBase)
    const bd = row ? layerBreakdown(row.hits, row.standins, row.misses) : layerBreakdown(0, 0, 0)

    sumHits += bd.hits
    sumStandins += bd.standins
    sumMisses += bd.misses

    const hasLookups = bd.lookups > 0
    const rawMiss = hasLookups ? bd.missPct : null
    const rawBypass = hasLookups ? bd.bypassPct : null
    const rawHit = hasLookups ? bd.hitPct : null

    const syntheticRatio = comparison === 'uniform' && activeSlots > 0 && uniformBase > 0
      ? activeSlots / uniformBase
      : 1

    const missRate = rawMiss !== null ? Number(clamp(rawMiss * syntheticRatio, 0, 1).toFixed(4)) : null
    const standinRate = rawBypass !== null ? Number(clamp(rawBypass * syntheticRatio, 0, 1 - (missRate ?? 0)).toFixed(4)) : null
    const hitRate = rawHit !== null && missRate !== null && standinRate !== null
      ? Number(clamp(1 - missRate - standinRate, 0, 1).toFixed(4))
      : null

    const demandRatioRaw = meanDemandBytes > 0 && row
      ? row.demand_bytes / meanDemandBytes
      : null
    const demandRatio = demandRatioRaw !== null
      ? Number((demandRatioRaw * Math.pow(syntheticRatio, 0.7)).toFixed(3))
      : null
    if (demandRatio !== null) demandSqDev += (demandRatio - 1) ** 2

    const effectiveExperts = row?.entropy !== null && row?.entropy !== undefined
      ? Number(Math.pow(2, row.entropy).toFixed(1))
      : null
    const pressure = effectiveExperts !== null && displaySlots > 0
      ? Number((effectiveExperts / displaySlots).toFixed(3))
      : null

    const sens = layerSensitivityWeight(layer, numLayers)
    // Combine miss rate, HotRod bypass heat, demand ratio, and working-set pressure.
    const baseHeat = normalizeLayerHeat(missRate, demandRatio, pressure, sens)
    const bypassBoost = standinRate !== null ? clamp(standinRate * 1.4, 0, 0.35) : 0
    const heat = clamp(baseHeat + bypassBoost * 0.45, 0.04, 1)
    const kldContribution = clamp(((standinRate ?? 0) * 5.2 + (missRate ?? 0) * 1.1 + 0.04) * sens, 0, 1)
    const status: CylinderTelemetry['status'] =
      (missRate !== null && missRate >= 0.1) || (pressure !== null && pressure >= 1.15)
        ? 'tight'
        : (missRate !== null && missRate <= 0.03 && (pressure === null || pressure <= 0.85))
          ? 'spare'
          : 'balanced'

    return {
      layer,
      layerType: defaultLayerType(layer, numLayers),
      activeSlots,
      uniformSlots: uniformBase,
      displaySlots,
      diameterScale: diameter,
      heightScale: height,
      hitRate,
      missRate,
      standinRate,
      demandRatio,
      pressure,
      effectiveExperts,
      kldContribution: Number(kldContribution.toFixed(3)),
      heat: Number(heat.toFixed(3)),
      status,
    }
  })

  const totalLookups = sumHits + sumStandins + sumMisses
  const overallHit = totalLookups > 0
    ? sumHits / totalLookups
    : (frame?.exact_hit_rate ?? null)
  const overallBypass = totalLookups > 0
    ? sumStandins / totalLookups
    : (frame?.standin_rate ?? null)
  const overallMiss = totalLookups > 0
    ? sumMisses / totalLookups
    : (frame?.miss_rate ?? null)

  const ssdMBs = frame ? computeFrameSsdMBs(frame) : null
  const demandCV = meanDemandBytes > 0 && sortedLayers.length > 1
    ? Number(Math.sqrt(demandSqDev / sortedLayers.length).toFixed(3))
    : null

  const ramTargetGb = run.ram_target_bytes
    ? Number((run.ram_target_bytes / 1_073_741_824).toFixed(1))
    : (run.launch?.ram_gb ?? null)
  const ramUsedGb = frame?.footprint_bytes
    ? Number((frame.footprint_bytes / 1_073_741_824).toFixed(2))
    : null
  const kvUsedMiB = frame?.kv_bytes !== null && frame?.kv_bytes !== undefined
    ? Number((frame.kv_bytes / 1_048_576).toFixed(0))
    : null

  // Compute reservoir fill ratio so RAM/KV growth across the run animates cleanly.
  let fillRatio = 0.62
  if (ramTargetGb && ramUsedGb !== null) {
    fillRatio = clamp(ramUsedGb / ramTargetGb, 0.14, 0.99)
  } else if (frame?.kv_bytes !== null && frame?.kv_bytes !== undefined) {
    const maxKv = Math.max(
      1,
      ...replay.frames.map((f) => f.kv_bytes ?? 0),
    )
    fillRatio = clamp(0.45 + (frame.kv_bytes / maxKv) * 0.42, 0.2, 0.94)
  } else if (totalFrames > 1) {
    fillRatio = clamp(0.55 + (safeIndex / (totalFrames - 1)) * 0.25, 0.2, 0.9)
  }

  const hotrodBudget = run.hotrod_budget ?? run.launch?.hotrod_budget ?? null
  const frameHasStandins = (overallBypass ?? 0) > 0.0005
  const hotrodEnabled = run.hotrod === 1 || run.launch?.hotrod === 1 || hotrodBudget !== null || frameHasStandins
  // Light up the bypass ring whenever HotRod is actively skipping misses on this frame.
  const hotrodGlow = frameHasStandins
    ? clamp(0.32 + (overallBypass ?? 0) * 4.8, 0.32, 1)
    : 0

  const ssdRatio = ssdMBs !== null ? clamp(ssdMBs / 2200, 0, 1) : 0
  const missIntensity = clamp((overallMiss ?? 0) * 4.2, 0, 1)
  const lineIntensity = clamp(Math.max(ssdRatio * 0.85, missIntensity), 0.08, 1)
  const lineFlowSpeed = clamp(0.35 + lineIntensity * 2.05, 0.3, 2.45)

  const readMiB = frame && (frame.demand_read_bytes !== null || frame.prefetch_read_bytes !== null)
    ? Number((((frame.demand_read_bytes ?? 0) + (frame.prefetch_read_bytes ?? 0)) / 1_048_576).toFixed(1))
    : null

  const frameTag = frame?.label
    ?? (replay.source === 'trace'
      ? `Token ${safeIndex + 1}/${Math.max(1, totalFrames)}`
      : `Reply ${safeIndex + 1}/${Math.max(1, totalFrames)}`)

  return {
    mode: 'telemetry',
    comparison,
    preset: frameHasStandins ? 'hotrod_bypass' : lineIntensity > 0.65 ? 'ssd_stall' : 'warm_miss',
    sourceLabel: `${replay.source === 'trace' ? 'Trace' : `Run ${run.run_id.slice(0, 8)}`} · ${frameTag}`,
    modelName: run.model_id,
    layoutName: comparison === 'uniform' ? 'uniform' : run.slot_layout,
    uniformBase,
    cylinders,
    hud: {
      tokPerSec: frame?.decode_tok_s !== null && frame?.decode_tok_s !== undefined
        ? Number(frame.decode_tok_s.toFixed(1))
        : null,
      ssdMBs,
      hitPct: overallHit,
      bypassPct: overallBypass,
      ramGb: ramUsedGb,
      ramCeilingGb: ramTargetGb,
    },
    fuelTank: {
      label: `${run.model_id} on SSD`,
      totalReadMiB: readMiB,
      fillLevel: 0.82,
    },
    fuelLines: {
      flowSpeed: Number(lineFlowSpeed.toFixed(2)),
      intensity: Number(lineIntensity.toFixed(3)),
      missRate: overallMiss,
      demandCV,
    },
    hotrod: {
      active: hotrodEnabled && frameHasStandins,
      budget: hotrodBudget,
      standinRate: overallBypass,
      glow: Number(hotrodGlow.toFixed(3)),
    },
    flywheel: {
      ramTargetGb,
      ramUsedGb,
      fillRatio: Number(fillRatio.toFixed(3)),
      headroomGb: ramTargetGb !== null && ramUsedGb !== null
        ? Number(Math.max(0, ramTargetGb - ramUsedGb).toFixed(2))
        : null,
      promptCacheRamMiB: run.launch?.prompt_cache_ram_mib ?? null,
      kvUsedMiB,
      pressure: frame?.pressure ?? 'normal',
    },
  }
}

export interface RouteTraceParseOptions {
  fileName: string
  layoutName: string
  slotsPerLayer: readonly number[]
  uniformBase: number
  modelName?: string
  hotrodBudget?: number | null
  ramTargetGb?: number
  maxFrames?: number
}

const RANK_WEIGHTS = [8, 4, 2, 1, 1, 1, 1, 1]
const DECAY_PERIOD = 256
const BYTES_PER_EXPERT = 1_900_000

/**
 * Parse a `TINYTITAN_ROUTE_TRACE` text file (`<pos> <layer> <e0> <e1> ...`) and
 * replay it token-by-token through a rank-weighted Ghost-LFU simulator so users
 * can scrub layer-by-layer token execution in Engine Bay without subprocesses.
 */
export function parseRouteTraceToReplay(
  text: string,
  options: RouteTraceParseOptions,
): RunReplayResponse {
  const byPos = new Map<number, Map<number, number[]>>()
  let maxLayer = Math.max(0, options.slotsPerLayer.length - 1)

  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/\s+/)
    if (parts.length < 3) continue
    const pos = Number(parts[0])
    const layer = Number(parts[1])
    if (!Number.isInteger(pos) || !Number.isInteger(layer) || pos < 0 || layer < 0) continue
    const experts: number[] = []
    for (let i = 2; i < parts.length; i++) {
      const e = Number(parts[i])
      if (Number.isInteger(e) && e >= 0) experts.push(e)
    }
    if (experts.length === 0) continue
    if (layer > maxLayer) maxLayer = layer
    let layerMap = byPos.get(pos)
    if (!layerMap) {
      layerMap = new Map()
      byPos.set(pos, layerMap)
    }
    layerMap.set(layer, experts)
  }

  const numLayers = maxLayer + 1
  const uniformBase = Math.max(8, Math.round(options.uniformBase / 8) * 8)
  const slotsPerLayer = Array.from({ length: numLayers }, (_, idx) =>
    Math.max(1, options.slotsPerLayer[idx] ?? uniformBase),
  )

  const positions = [...byPos.keys()].sort((a, b) => a - b)
  const limit = options.maxFrames ?? 500
  const keptPositions = positions.slice(0, limit)

  // Per-layer rank-weighted Ghost-LFU state (matches Stowaway's 256-step halving decay).
  const resident: Set<number>[] = Array.from({ length: numLayers }, () => new Set<number>())
  const scores: Map<number, number>[] = Array.from({ length: numLayers }, () => new Map<number, number>())
  const stepCounts = new Int32Array(numLayers)

  const ramTargetGb = options.ramTargetGb ?? 11.2
  const ramTargetBytes = Math.round(ramTargetGb * 1_073_741_824)
  const baseFootprintBytes = Math.round(ramTargetBytes * 0.72)
  const useHotrod = options.hotrodBudget !== null && options.hotrodBudget !== undefined && options.hotrodBudget > 0

  const frames: RunReplayFrame[] = []

  for (let idx = 0; idx < keptPositions.length; idx++) {
    const pos = keptPositions[idx]!
    const layerMap = byPos.get(pos)!
    const layerFrames: RunReplayLayer[] = []
    let tokHits = 0
    let tokStandins = 0
    let tokMisses = 0
    let tokDemandBytes = 0

    for (let layer = 0; layer < numLayers; layer++) {
      const cap = slotsPerLayer[layer]!
      const res = resident[layer]!
      const sc = scores[layer]!
      const experts = layerMap.get(layer) ?? []

      if (experts.length > 0) {
        stepCounts[layer] = (stepCounts[layer] ?? 0) + 1
        if (stepCounts[layer]! % DECAY_PERIOD === 0) {
          for (const [k, v] of sc) {
            const next = v >> 1
            if (next <= 0) sc.delete(k)
            else sc.set(k, next)
          }
        }
      }

      let hits = 0
      let standins = 0
      let misses = 0
      let layerDemandBytes = 0

      for (let rank = 0; rank < experts.length; rank++) {
        const exp = experts[rank]!
        const weight = RANK_WEIGHTS[rank] ?? 1
        sc.set(exp, (sc.get(exp) ?? 0) + weight)
        if (res.has(exp)) {
          hits += 1
        } else if (useHotrod && rank >= 2 && res.size >= cap) {
          // Tail-rank miss while cache is full: eligible for HotRod stand-in bypass.
          standins += 1
        } else {
          misses += 1
          layerDemandBytes += BYTES_PER_EXPERT
          if (res.size >= cap) {
            let victim = -1
            let victimScore = Infinity
            for (const cand of res) {
              const candScore = sc.get(cand) ?? 0
              if (candScore < victimScore) {
                victimScore = candScore
                victim = cand
              }
            }
            if (victim >= 0) res.delete(victim)
          }
          res.add(exp)
        }
      }

      tokHits += hits
      tokStandins += standins
      tokMisses += misses
      tokDemandBytes += layerDemandBytes

      layerFrames.push({
        layer,
        slots: cap,
        hits,
        standins,
        misses,
        demand_bytes: layerDemandBytes,
        entropy: null,
      })
    }

    const totalLookups = tokHits + tokStandins + tokMisses
    const bd = layerBreakdown(tokHits, tokStandins, tokMisses)
    // Approximate per-token latency from GPU floor (~45 ms) + M4 SSD bandwidth (~2.2 GB/s).
    const ssdMs = (tokDemandBytes / (2.2 * 1_073_741_824)) * 1000
    const decodeMs = Math.max(42, 45 + ssdMs)
    const decodeTokS = 1000 / decodeMs
    const kvBytes = Math.round((idx + 1) * 14 * 1024 + 64 * 1024 * 1024)
    const footprintBytes = Math.min(ramTargetBytes, baseFootprintBytes + kvBytes)

    frames.push({
      request_id: `trace-pos-${pos}`,
      ts_ms: null,
      time: null,
      prompt_tokens: pos,
      prefill_tokens: null,
      completion_tokens: idx + 1,
      decode_tok_s: Number(decodeTokS.toFixed(2)),
      decode_ms: Number(decodeMs.toFixed(2)),
      total_ms: Number(decodeMs.toFixed(2)),
      demand_read_bytes: tokDemandBytes,
      prefetch_read_bytes: 0,
      exact_hit_rate: totalLookups > 0 ? bd.hitPct : null,
      standin_rate: totalLookups > 0 ? bd.bypassPct : null,
      miss_rate: totalLookups > 0 ? bd.missPct : null,
      footprint_bytes: footprintBytes,
      kv_bytes: kvBytes,
      pressure: footprintBytes > ramTargetBytes * 0.92 ? 'warning' : 'normal',
      layers: layerFrames,
      label: `Token pos ${pos}`,
    })
  }

  return {
    source: 'trace',
    run: {
      run_id: `trace:${options.fileName}`,
      model_id: options.modelName ?? 'Route Trace',
      slot_layout: options.layoutName,
      base_expert_slots: uniformBase,
      slots_per_layer: slotsPerLayer,
      hotrod: useHotrod ? 1 : 0,
      hotrod_budget: options.hotrodBudget ?? null,
      ram_target_bytes: ramTargetBytes,
    },
    frames,
  }
}
