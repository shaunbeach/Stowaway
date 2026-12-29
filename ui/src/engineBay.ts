// Pure data adapter, path-step definitions, operating-state presets, layer-cycle
// cadence, camera presets, parts registry, and Shop Manual content for the 3D
// Engine Bay view. Kept free of DOM/WebGL imports for direct `node --test` coverage.

import type { LayoutFitRun, LayoutFitScope } from './explore.ts'
import type { SavedLayoutSummary } from './layouts.ts'
import type { MacReadings } from './mac.ts'
import type { Feed } from './telemetry.ts'

export type EngineBayMode = 'live' | 'inspect' | 'telemetry'
export type LayoutComparison = 'active' | 'uniform'
export type PathMode = 'explore' | 'context' | 'experts' | 'hotrod' | 'inside'
export type GuidedPathId = 'context' | 'experts' | 'hotrod'
export type OperatingPreset = 'cache_hit' | 'warm_miss' | 'hotrod_bypass' | 'ssd_stall'
export type CameraPresetId = 'three_quarter' | 'front' | 'rear' | 'top' | 'left' | 'right' | 'under'
export type SubsystemId =
  | 'fuel_tank'
  | 'fuel_lines'
  | 'engine_block'
  | 'hotrod_turbo'
  | 'flywheel_cooling'

export type PartId =
  | 'tank_vessel'
  | 'fuel_manifold'
  | 'block_housing'
  | 'bank_a'
  | 'bank_b'
  | 'turbo_housing'
  | 'flywheel_assembly'
  | 'coolant_reservoir'

export type EngineSelection =
  | { kind: 'subsystem'; id: SubsystemId }
  | { kind: 'layer'; layer: number }

export interface CutawayState {
  topOff: boolean
  frontOff: boolean
  sideOff: boolean
  /** 0 = no clip, 1..100 = sweeps local clipping plane across the 40-layer block. */
  slice: number
}

export interface CylinderTelemetry {
  layer: number
  layerType: string
  activeSlots: number
  uniformSlots: number
  displaySlots: number
  diameterScale: number
  heightScale: number
  hitRate: number | null
  missRate: number | null
  standinRate: number | null
  demandRatio: number | null
  pressure: number | null
  effectiveExperts: number | null
  kldContribution: number
  heat: number
  /** Optional real-time burst pulse intensity [0, 1] used in Live mode. */
  pulse?: number
  status: 'tight' | 'balanced' | 'spare'
}

export interface EngineHudMetrics {
  tokPerSec: number | null
  ssdMBs: number | null
  hitPct: number | null
  bypassPct: number | null
  ramGb: number | null
  ramCeilingGb: number | null
}

export interface EngineBayState {
  mode: EngineBayMode
  comparison: LayoutComparison
  preset: OperatingPreset
  sourceLabel: string
  modelName: string
  layoutName: string
  uniformBase: number
  cylinders: CylinderTelemetry[]
  hud: EngineHudMetrics
  fuelTank: {
    label: string
    totalReadMiB: number | null
    fillLevel: number
    cacheResidency?: number | null
  }
  fuelLines: {
    flowSpeed: number
    intensity: number
    missRate: number | null
    demandCV: number | null
  }
  hotrod: {
    active: boolean
    budget: number | null
    standinRate: number | null
    standinsPerTok?: number | null
    glow: number
  }
  flywheel: {
    ramTargetGb: number | null
    ramUsedGb: number | null
    fillRatio: number
    headroomGb: number | null
    promptCacheRamMiB: number | null
    kvUsedMiB: number | null
    pressure: string
    rpmScale?: number
  }
}

export interface EngineBayInput {
  mode: EngineBayMode
  comparison: LayoutComparison
  preset?: OperatingPreset
  savedLayout?: SavedLayoutSummary | null
  inspectBuiltin?: 'qwen4-sensitivity' | 'uniform'
  telemetry?: {
    modelId: string
    layoutName: string
    scope: LayoutFitScope | null
    uniformScope: LayoutFitScope | null
    run: LayoutFitRun | null
  } | null
  live?: {
    feed: Feed
    mac: MacReadings | null
  } | null
}

export interface ShopManualTuningFlag {
  flag: string
  effect: string
}

export interface ShopManualCard {
  title: string
  subtitle: string
  whatItIs: string
  healthy: string
  bottleneck: string
  tuning: ShopManualTuningFlag[]
}

export interface PathStep {
  step: number
  shortLabel: string
  /** Base world anchor [x, y, z] for the numbered 3D callout badge. */
  anchor: [number, number, number]
  /** Assembly whose pull-apart offset this badge rides with. */
  anchorAssembly: SubsystemId
  cameraPos: [number, number, number]
  cameraTarget: [number, number, number]
  focusSubsystems: SubsystemId[]
  /** Optional layer filter highlighted inside `engine_block`. */
  focusLayerKind?: 'deltanet' | 'qsa' | 'ngram' | 'all'
  manual: ShopManualCard
}

export interface LayerCycleInfo {
  layer: number
  cycleIndex: number
  stageIndex: number
  stageName: 'DeltaNet' | 'QSA'
  hasNgramLookup: boolean
  label: string
  description: string
}

export interface CameraPreset {
  id: CameraPresetId
  label: string
  pos: [number, number, number]
  target: [number, number, number]
}

export interface EnginePartDef {
  id: PartId
  name: string
  category: string
  subsystem: SubsystemId
}

/** Shipped 40-layer Qwen4 `qwen4-sensitivity` profile at base 96 (from ExpertSlotLayout.swift). */
export const DEFAULT_QWEN4_SLOTS: readonly number[] = [
  144, 112, 128, 96, 104, 96, 72, 72, 104, 104,
  72, 96, 104, 120, 152, 80, 88, 112, 144, 64,
  64, 104, 120, 112, 64, 72, 112, 72, 88, 80,
  96, 72, 80, 88, 88, 96, 88, 88, 96, 104,
]

export const DEFAULT_UNIFORM_BASE = 96

export interface OperatingPresetProfile {
  id: OperatingPreset
  label: string
  summary: string
  tokPerSec: number
  ssdMBs: number
  hitPct: number
  missPct: number
  bypassPct: number
  ramGb: number
  ramCeilingGb: number
  flowSpeed: number
  flowIntensity: number
  hotrodActive: boolean
  hotrodBudget: number | null
  hotrodGlow: number
  heatBias: number
  ramFill: number
  pressure: 'normal' | 'warning' | 'critical'
}

export const OPERATING_PRESETS: Record<OperatingPreset, OperatingPresetProfile> = {
  cache_hit: {
    id: 'cache_hit',
    label: 'Cache Hit',
    summary: 'Warm working set in RAM — cool cylinders, quiet SSD lines, peak GPU speed.',
    tokPerSec: 21.4,
    ssdMBs: 120,
    hitPct: 0.94,
    missPct: 0.06,
    bypassPct: 0.0,
    ramGb: 9.4,
    ramCeilingGb: 11.2,
    flowSpeed: 0.35,
    flowIntensity: 0.14,
    hotrodActive: false,
    hotrodBudget: null,
    hotrodGlow: 0.0,
    heatBias: 0.14,
    ramFill: 0.74,
    pressure: 'normal',
  },
  warm_miss: {
    id: 'warm_miss',
    label: 'Warm Miss',
    summary: 'Topic drift — moderate SSD fuel-line pulses and active Ghost-LFU evictions.',
    tokPerSec: 13.8,
    ssdMBs: 980,
    hitPct: 0.78,
    missPct: 0.22,
    bypassPct: 0.0,
    ramGb: 10.1,
    ramCeilingGb: 11.2,
    flowSpeed: 1.05,
    flowIntensity: 0.52,
    hotrodActive: false,
    hotrodBudget: null,
    hotrodGlow: 0.0,
    heatBias: 0.48,
    ramFill: 0.82,
    pressure: 'normal',
  },
  hotrod_bypass: {
    id: 'hotrod_bypass',
    label: 'HotRod Bypass',
    summary: 'Bypass manifold active — secondary misses answered from RAM under budget.',
    tokPerSec: 17.6,
    ssdMBs: 520,
    hitPct: 0.81,
    missPct: 0.08,
    bypassPct: 0.11,
    ramGb: 10.3,
    ramCeilingGb: 11.2,
    flowSpeed: 0.76,
    flowIntensity: 0.34,
    hotrodActive: true,
    hotrodBudget: 0.02,
    hotrodGlow: 0.88,
    heatBias: 0.36,
    ramFill: 0.84,
    pressure: 'normal',
  },
  ssd_stall: {
    id: 'ssd_stall',
    label: 'SSD Stall',
    summary: 'Cold/high-entropy burst — saturated fuel lines, hot cylinders, RAM near ceiling.',
    tokPerSec: 5.8,
    ssdMBs: 2240,
    hitPct: 0.44,
    missPct: 0.56,
    bypassPct: 0.0,
    ramGb: 11.1,
    ramCeilingGb: 11.2,
    flowSpeed: 2.35,
    flowIntensity: 0.96,
    hotrodActive: false,
    hotrodBudget: null,
    hotrodGlow: 0.0,
    heatBias: 0.88,
    ramFill: 0.96,
    pressure: 'warning',
  },
}

export const OPERATING_PRESET_ORDER: readonly OperatingPreset[] = [
  'cache_hit',
  'warm_miss',
  'hotrod_bypass',
  'ssd_stall',
]

export const CAMERA_PRESETS: readonly CameraPreset[] = [
  { id: 'three_quarter', label: '3/4', pos: [1.2, 8.6, 16.2], target: [0, 0.7, 0] },
  { id: 'front', label: 'Front', pos: [0, 3.2, 18.5], target: [0, 0.6, 0] },
  { id: 'rear', label: 'Rear', pos: [0, 3.4, -18.5], target: [0, 0.6, 0] },
  { id: 'top', label: 'Top', pos: [0, 21.5, 0.01], target: [0, 0.2, 0] },
  { id: 'left', label: 'Left', pos: [-20.5, 4.2, 0.6], target: [0, 0.6, 0] },
  { id: 'right', label: 'Right', pos: [20.5, 4.2, 0.6], target: [0, 0.6, 0] },
  { id: 'under', label: 'Under', pos: [2.2, -5.2, 14.5], target: [0, -0.4, 0] },
]

export const ENGINE_PARTS: readonly EnginePartDef[] = [
  { id: 'tank_vessel', name: 'SSD Fuel Tank Vessel', category: 'Storage', subsystem: 'fuel_tank' },
  { id: 'fuel_manifold', name: 'Fuel Lines & Injector Rail', category: 'Streaming', subsystem: 'fuel_lines' },
  { id: 'block_housing', name: 'Billet Crankcase & Valley Housing', category: 'Engine Block', subsystem: 'engine_block' },
  { id: 'bank_a', name: 'Cylinder Bank A (Layers 0–19)', category: 'Engine Block', subsystem: 'engine_block' },
  { id: 'bank_b', name: 'Cylinder Bank B (Layers 20–39)', category: 'Engine Block', subsystem: 'engine_block' },
  { id: 'turbo_housing', name: 'HotRod Volute & Bypass Manifold', category: 'HotRod', subsystem: 'hotrod_turbo' },
  { id: 'flywheel_assembly', name: 'Toothed Flywheel & Drive Shaft', category: 'Memory', subsystem: 'flywheel_cooling' },
  { id: 'coolant_reservoir', name: 'KV / RAM Ceiling Reservoir', category: 'Memory', subsystem: 'flywheel_cooling' },
]

export const PATH_MODES: readonly { id: PathMode; label: string }[] = [
  { id: 'explore', label: 'Explore' },
  { id: 'context', label: 'Context' },
  { id: 'experts', label: 'Experts' },
  { id: 'hotrod', label: 'HotRod' },
  { id: 'inside', label: 'Inside' },
]

export const PATH_STEPS: Record<GuidedPathId, readonly PathStep[]> = {
  context: [
    {
      step: 1,
      shortLabel: 'Prompt & KV Cache',
      anchor: [8.75, 1.9, 0.2],
      anchorAssembly: 'flywheel_cooling',
      cameraPos: [10.4, 4.6, 9.2],
      cameraTarget: [7.6, 0.5, 0],
      focusSubsystems: ['flywheel_cooling'],
      manual: {
        title: '1 · Prompt & KV Cache',
        subtitle: 'Context Path · Step 1 of 4 · Flywheel & Reservoir',
        whatItIs:
          'Every turn starts at the unified-memory reservoir. Stowaway checks the live prefix cache, RAM snapshots, and disk spill (`~/.tinytitan/prompt-cache`) so previously read tokens do not need to be prefilled again.',
        healthy: 'High cached-token hit rate and fluid safely below the crimson `--ram` ceiling ring.',
        bottleneck: 'Evicted prompt snapshots force full cold prefill, multiplying TTFT on long conversations.',
        tuning: [
          { flag: '--prompt-cache-ram 0', effect: 'Spills idle snapshots to SSD and returns ~512 MiB to expert slots.' },
          { flag: '--kv 8', effect: '8-bit quantized KV cache halves memory growth across long contexts.' },
        ],
      },
    },
    {
      step: 2,
      shortLabel: '3× Gated DeltaNet',
      anchor: [-2.1, 2.2, -1.0],
      anchorAssembly: 'engine_block',
      cameraPos: [-3.8, 6.2, 8.8],
      cameraTarget: [-1.4, 0.9, -0.4],
      focusSubsystems: ['engine_block'],
      focusLayerKind: 'deltanet',
      manual: {
        title: '2 · 3× Gated DeltaNet Layers',
        subtitle: 'Context Path · Step 2 of 4 · Running-Summary Recurrence',
        whatItIs:
          'Three out of every four layers in Qwen4 run Gated DeltaNet — a linear-attention recurrence that compresses conversation context into a fixed-size state matrix rather than attending over every past token.',
        healthy: 'Constant per-token GPU latency regardless of whether the prompt is 2k or 100k tokens.',
        bottleneck: 'DeltaNet layers still route through 8 of 256 MoE experts, so narrow cache slots here stall on SSD.',
        tuning: [
          { flag: '--slot-layout qwen4-sensitivity', effect: 'Gives high-churn early DeltaNet layers (L0, L2, L14, L18) extra bore.' },
        ],
      },
    },
    {
      step: 3,
      shortLabel: 'Layer 2 N-Gram Lookup',
      anchor: [-2.95, 2.55, -0.85],
      anchorAssembly: 'engine_block',
      cameraPos: [-5.2, 4.8, 6.8],
      cameraTarget: [-2.9, 1.0, -0.8],
      focusSubsystems: ['engine_block'],
      focusLayerKind: 'ngram',
      manual: {
        title: '3 · Layer 2 N-Gram Block',
        subtitle: 'Context Path · Step 3 of 4 · Hashed Token Recall',
        whatItIs:
          'Layer 2 injects hashed n-gram embedding rows fetched asynchronously during Layer 0, giving the model fast lexical pattern recall right before the first QSA layer.',
        healthy: 'Async pre-gather hides n-gram I/O wait down to ~0.01 ms per token.',
        bottleneck: 'Disabling async gather stalls Layer 2 waiting for host-side table rows.',
        tuning: [
          { flag: 'TINYTITAN_PLE_GATHER', effect: 'Kept async by default; only set `inline` for A/B diagnostics.' },
        ],
      },
    },
    {
      step: 4,
      shortLabel: '1× QSA Sparse Recall',
      anchor: [1.6, 2.25, 0.95],
      anchorAssembly: 'engine_block',
      cameraPos: [3.2, 6.0, 9.2],
      cameraTarget: [0.8, 0.9, 0.3],
      focusSubsystems: ['engine_block', 'flywheel_cooling'],
      focusLayerKind: 'qsa',
      manual: {
        title: '4 · 1× QSA Sparse Attention',
        subtitle: 'Context Path · Step 4 of 4 · Indexer & Exact Key Recall',
        whatItIs:
          'Every fourth layer (L3, L7, L11, …, L39) runs QSA sparse attention: a GPU indexer scores past keys and attends exactly to the highest-relevance tokens from the KV reservoir.',
        healthy: 'GPU key selection keeps exact needle-in-a-haystack recall sharp even at 32k–128k context.',
        bottleneck: 'Long contexts increase KV memory pressure in the reservoir and widen attention bandwidth.',
        tuning: [
          { flag: '--kv 8', effect: 'Keeps QSA KV footprint compact without hurting accuracy.' },
          { flag: '--context <n>', effect: 'Caps maximum KV allocation when targeting tighter `--ram` budgets.' },
        ],
      },
    },
  ],
  experts: [
    {
      step: 1,
      shortLabel: 'SSD Fuel Tank',
      anchor: [-8.6, 2.55, 0.2],
      anchorAssembly: 'fuel_tank',
      cameraPos: [-11.5, 5.2, 9.8],
      cameraTarget: [-8.4, 0.5, 0],
      focusSubsystems: ['fuel_tank'],
      manual: {
        title: '1 · SSD Fuel Tank',
        subtitle: 'Experts Path · Step 1 of 4 · Packed Disk Storage',
        whatItIs:
          'All 256 routed experts per layer live packed on the internal SSD (`packed_experts/layer_XX.bin`). Mixed-quant builds pack narrower experts in early/mid layers and wider (~2.31 MB) experts in late layers.',
        healthy: 'Most tokens hit RAM directly so random SSD bandwidth stays well below the ~2.2 GB/s M4 ceiling.',
        bottleneck: 'Heavy cold misses saturate random SSD reads and cap generation speed below 7 tok/s.',
        tuning: [
          { flag: '--ram <GB>', effect: 'Expands the resident slot pool so more active experts stay out of the tank.' },
          { flag: '--no-mmproj', effect: 'Frees ~0.84 GB of RAM for additional expert slots.' },
        ],
      },
    },
    {
      step: 2,
      shortLabel: 'SSD-to-RAM Fuel Lines',
      anchor: [-5.1, 2.05, 0.1],
      anchorAssembly: 'fuel_lines',
      cameraPos: [-6.4, 4.9, 8.6],
      cameraTarget: [-4.8, 0.9, 0],
      focusSubsystems: ['fuel_tank', 'fuel_lines'],
      manual: {
        title: '2 · SSD-to-RAM Fuel Lines',
        subtitle: 'Experts Path · Step 2 of 4 · pread & Speculative Prefetch',
        whatItIs:
          'Parallel `pread` workers stream missing experts from SSD into resident Metal buffers while a gated prefetch ring predicts and warms upcoming experts ahead of the next layer.',
        healthy: 'Thin cyan dashes flowing steadily; exposed I/O wait stays hidden behind GPU work.',
        bottleneck: 'Bright crimson surging lines signal demand misses hitting the critical path.',
        tuning: [
          { flag: '--slot-layout <name>', effect: 'Redistributes slots to flatten per-layer SSD demand spikes.' },
          { flag: 'stowaway-layouts fit', effect: 'Fits a custom per-layer slot map from your real telemetry.' },
        ],
      },
    },
    {
      step: 3,
      shortLabel: 'Layer Router (Top-8)',
      anchor: [-0.8, 2.55, 0.0],
      anchorAssembly: 'engine_block',
      cameraPos: [0.2, 6.8, 9.6],
      cameraTarget: [-0.4, 0.9, 0],
      focusSubsystems: ['fuel_lines', 'engine_block'],
      focusLayerKind: 'all',
      manual: {
        title: '3 · Layer Router (Top-8 of 256)',
        subtitle: 'Experts Path · Step 3 of 4 · Ranked Routing Selection',
        whatItIs:
          'At every layer, a Metal SIMD router scores all 256 experts and picks the top 8 ranked 0 (most critical) through 7. Router entropy (`usage_entropy_bits`) measures how wide a job’s active working set is (`2^entropy`).',
        healthy: 'Effective active experts (`2^entropy`) stay near or below each cylinder’s slot count.',
        bottleneck: 'High-entropy prompts outgrow squeezed cylinders and trigger repeated SSD fetches.',
        tuning: [
          { flag: 'Explore → Slot Layout Fit', effect: 'Compare each cylinder’s working-set pressure (`2^entropy ÷ slots`).' },
        ],
      },
    },
    {
      step: 4,
      shortLabel: 'RAM Slots & Ghost-LFU',
      anchor: [1.8, 2.35, -0.5],
      anchorAssembly: 'engine_block',
      cameraPos: [3.4, 5.8, 8.8],
      cameraTarget: [1.2, 0.8, 0],
      focusSubsystems: ['engine_block'],
      focusLayerKind: 'all',
      manual: {
        title: '4 · RAM Slots & Ghost-LFU Eviction',
        subtitle: 'Experts Path · Step 4 of 4 · Per-Layer Cache Policy',
        whatItIs:
          'Each cylinder holds a fixed count of resident expert slots managed by unpoisoned, rank-weighted Ghost-LFU with 256-step halving decay — keeping hot experts resident while rapidly adapting when your topic shifts.',
        healthy: 'Balanced blue/slate collars across all 40 cylinders and low cross-layer demand CV.',
        bottleneck: 'Starved cylinders thrash (evict then immediately reload the same experts).',
        tuning: [
          { flag: '--slot-layout <name>', effect: 'Matches cylinder sizes to your workload’s per-layer miss slope.' },
        ],
      },
    },
  ],
  hotrod: [
    {
      step: 1,
      shortLabel: 'Cache Miss Detection',
      anchor: [-4.6, 1.95, 0.45],
      anchorAssembly: 'fuel_lines',
      cameraPos: [-5.6, 5.2, 9.2],
      cameraTarget: [-3.2, 0.9, 0.4],
      focusSubsystems: ['fuel_lines', 'engine_block'],
      manual: {
        title: '1 · Cache Miss Detection',
        subtitle: 'HotRod Path · Step 1 of 4 · Resident Residency Check',
        whatItIs:
          'Right after the router chooses its top-8 experts, Stowaway checks which ones are resident in that layer’s RAM slots (or already landed from prefetch). Resident picks execute immediately on the GPU.',
        healthy: 'Most top-8 picks are exact hits; only occasional misses enter the HotRod planner.',
        bottleneck: 'High miss rates force HotRod to evaluate multiple substitutions per layer.',
        tuning: [
          { flag: '--ram <GB>', effect: 'More RAM slots reduce misses before HotRod ever has to intervene.' },
        ],
      },
    },
    {
      step: 2,
      shortLabel: 'Rank & Budget Gate',
      anchor: [0.0, 2.35, 1.15],
      anchorAssembly: 'engine_block',
      cameraPos: [1.6, 5.4, 8.8],
      cameraTarget: [0, 1.0, 1.0],
      focusSubsystems: ['engine_block', 'hotrod_turbo'],
      focusLayerKind: 'all',
      manual: {
        title: '2 · Rank & Budget Gate',
        subtitle: 'HotRod Path · Step 2 of 4 · `weight × gap ≤ budget`',
        whatItIs:
          'Rank 0 is kept exact by default (`--hotrod-min-rank 1`). For missing ranks 1–7, HotRod finds the highest-scoring resident stand-in and tests whether `routing_weight × logit_gap` fits within `--hotrod-budget`.',
        healthy: 'Cheap tail-rank misses pass the gate cleanly while high-impact misses still read from SSD.',
        bottleneck: 'Too-loose budgets or `--hotrod-min-rank 0` approve costly substitutions that increase drift.',
        tuning: [
          { flag: '--hotrod-budget 0.02', effect: 'Daily default on Qwen4: tight KLD for coding & tool use.' },
          { flag: '--hotrod-budget 0.03', effect: 'Faster option: slightly higher speed and KLD.' },
        ],
      },
    },
    {
      step: 3,
      shortLabel: 'Bypass Turbo vs. SSD',
      anchor: [0.0, 2.45, 3.35],
      anchorAssembly: 'hotrod_turbo',
      cameraPos: [2.4, 4.4, 10.6],
      cameraTarget: [0, 1.2, 2.8],
      focusSubsystems: ['hotrod_turbo', 'engine_block'],
      manual: {
        title: '3 · Bypass Manifold / Turbo',
        subtitle: 'HotRod Path · Step 3 of 4 · Two-Regime SSD Knapsack',
        whatItIs:
          'If skipping every miss avoids waking the SSD at all, the bypass manifold opens (up to 1.35× budget on ranks ≥ 2). If a rank-0 miss already wakes the SSD, secondary misses tighten to 0.5× budget so they piggyback on the disk read.',
        healthy: 'Warm amber wastegate glow with 2× faster decode and zero avoidable SSD wakeups.',
        bottleneck: 'Constant crimson glow means a layer is chronically relying on stand-ins instead of resident hits.',
        tuning: [
          { flag: 'Omit --hotrod', effect: 'Closes the bypass completely for 100% exact reproducible output.' },
          { flag: '--slot-layout <name>', effect: 'Gives high-stand-in cylinders more slots so exact hits replace bypasses.' },
        ],
      },
    },
    {
      step: 4,
      shortLabel: 'KLD & Regret Guard',
      anchor: [3.2, 2.15, 1.9],
      anchorAssembly: 'hotrod_turbo',
      cameraPos: [6.4, 5.2, 11.2],
      cameraTarget: [2.4, 0.9, 1.2],
      focusSubsystems: ['hotrod_turbo', 'engine_block', 'flywheel_cooling'],
      manual: {
        title: '4 · Output KLD & Regret Guard',
        subtitle: 'HotRod Path · Step 4 of 4 · Anti-Starvation & Quality Cap',
        whatItIs:
          'Per-layer regret is capped at 2.5× budget per token, and repeatedly substituted experts accumulate decayed ghost regret until Stowaway promotes them into RAM — preventing any layer from starving or drifting.',
        healthy: 'Added KL divergence stays tiny (~0.010 on code at budget 0.02, ~0.011 at 0.03).',
        bottleneck: 'High stand-in rates on sensitive early layers (L0, L2, L14, L18) raise KLD fastest.',
        tuning: [
          { flag: '--hotrod-budget 0.02', effect: 'Cuts added KLD ~55% on WikiText and ~46% on code vs. pre-overhaul.' },
          { flag: '--hotrod-min-rank 1', effect: 'Keeps rank-0 experts exact to prevent repetition loops.' },
        ],
      },
    },
  ],
}

const clamp = (value: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, value))

export function defaultLayerType(layer: number, numLayers: number): string {
  return numLayers === 40 ? (layer % 4 === 3 ? 'qsa' : 'deltanet') : 'moe'
}

/** Map a layer index onto Qwen4's repeating 4-stage cadence (`DeltaNet → DeltaNet → DeltaNet → QSA`). */
export function layerCycleStage(layer: number, numLayers = 40): LayerCycleInfo {
  const safeLayer = clamp(Math.floor(layer), 0, Math.max(0, numLayers - 1))
  const cycleIndex = Math.floor(safeLayer / 4)
  const stageIndex = safeLayer % 4
  const isQsa = stageIndex === 3
  const hasNgramLookup = safeLayer === 2
  const stageName: 'DeltaNet' | 'QSA' = isQsa ? 'QSA' : 'DeltaNet'
  const label = hasNgramLookup
    ? `L${safeLayer} · DeltaNet + N-Gram`
    : `L${safeLayer} · ${stageName}`
  const description = hasNgramLookup
    ? 'Linear-attention DeltaNet recurrence plus hashed n-gram embedding lookup.'
    : isQsa
      ? 'Sparse-indexed QSA attention: GPU indexer selects exact past keys from the KV cache.'
      : 'Gated DeltaNet running-summary recurrence (constant-memory linear attention).'
  return { layer: safeLayer, cycleIndex, stageIndex, stageName, hasNgramLookup, label, description }
}

/** Scale a cylinder's diameter and height proportionally to its slot count vs. the uniform base. */
export function cylinderGeometryScale(slots: number, uniformBase: number): { diameter: number; height: number } {
  const safeBase = Math.max(8, uniformBase)
  const ratio = clamp(slots / safeBase, 0.5, 1.8)
  const diameter = clamp(0.66 + (ratio - 0.5) * 0.52, 0.62, 1.38)
  const height = clamp(0.62 + (ratio - 0.5) * 0.66, 0.58, 1.48)
  return { diameter: Number(diameter.toFixed(3)), height: Number(height.toFixed(3)) }
}

/** Layer sensitivity weight (0.35 .. 1.0): early/mid sensitive layers carry higher KLD impact. */
export function layerSensitivityWeight(layer: number, numLayers: number): number {
  if (numLayers === DEFAULT_QWEN4_SLOTS.length) {
    const ref = DEFAULT_QWEN4_SLOTS[layer] ?? DEFAULT_UNIFORM_BASE
    return clamp(0.35 + ((ref - 64) / (152 - 64)) * 0.65, 0.35, 1.0)
  }
  const pos = numLayers > 1 ? layer / (numLayers - 1) : 0
  return clamp(0.95 - pos * 0.45, 0.45, 1.0)
}

/** Normalize per-layer heat into [0, 1] from real miss rate, demand share, and working-set pressure. */
export function normalizeLayerHeat(
  missRate: number | null,
  demandRatio: number | null,
  pressure: number | null,
  fallbackSensitivity: number,
): number {
  if (missRate === null && demandRatio === null && pressure === null) {
    return clamp(0.12 + fallbackSensitivity * 0.32, 0.1, 0.5)
  }
  const missScore = missRate !== null ? clamp(missRate / 0.14, 0, 1) : 0
  const demScore = demandRatio !== null ? clamp((demandRatio - 0.55) / 1.15, 0, 1) : 0
  const pressScore = pressure !== null ? clamp((pressure - 0.65) / 0.7, 0, 1) : 0
  const parts: number[] = []
  if (missRate !== null) parts.push(missScore * 0.45)
  if (demandRatio !== null) parts.push(demScore * 0.35)
  if (pressure !== null) parts.push(pressScore * 0.2)
  const weightSum = (missRate !== null ? 0.45 : 0) + (demandRatio !== null ? 0.35 : 0) + (pressure !== null ? 0.2 : 0)
  return clamp(weightSum > 0 ? parts.reduce((a, b) => a + b, 0) / weightSum : 0.2, 0, 1)
}

function buildFromLive(
  feed: Feed, mac: MacReadings | null, comparison: LayoutComparison, preset: OperatingPreset,
): EngineBayState | null {
  const init = feed.init
  if (!init || init.model.num_layers <= 0) return null
  const numLayers = init.model.num_layers
  const activeSlotsArr = init.config.slots_per_layer
  const uniformBase = activeSlotsArr.length > 0
    ? Math.max(8, Math.round(activeSlotsArr.reduce((a, b) => a + b, 0) / activeSlotsArr.length / 8) * 8)
    : DEFAULT_UNIFORM_BASE
  const lastTick = feed.ticks.at(-1)
  const totals = feed.reply?.layers ?? []

  let sumLookups = 0
  let sumHits = 0
  let sumMisses = 0
  let sumStandins = 0
  const cylinders: CylinderTelemetry[] = Array.from({ length: numLayers }, (_, layer) => {
    const activeSlots = lastTick?.layers.active_slots[layer] ?? activeSlotsArr[layer] ?? uniformBase
    const displaySlots = comparison === 'uniform' ? uniformBase : activeSlots
    const { diameter, height } = cylinderGeometryScale(displaySlots, uniformBase)
    const tot = totals[layer]
    const hits = tot?.exactHits ?? 0
    const standins = tot?.standIns ?? 0
    const misses = tot?.misses ?? 0
    const lookups = hits + standins + misses
    sumLookups += lookups
    sumHits += hits
    sumMisses += misses
    sumStandins += standins
    const hitRate = lookups > 0 ? hits / lookups : null
    const missRate = lookups > 0 ? misses / lookups : null
    const standinRate = lookups > 0 ? standins / lookups : null
    const sens = layerSensitivityWeight(layer, numLayers)
    const heat = normalizeLayerHeat(missRate, null, null, sens)
    const kldContribution = clamp(((standinRate ?? missRate ?? 0) * 4.5 + 0.08) * sens, 0, 1)
    const status: CylinderTelemetry['status'] =
      missRate !== null && missRate >= 0.09 ? 'tight' : missRate !== null && missRate <= 0.03 ? 'spare' : 'balanced'
    return {
      layer,
      layerType: init.model.layer_types[layer] ?? defaultLayerType(layer, numLayers),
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
      status,
    }
  })

  const overallHit = sumLookups > 0 ? sumHits / sumLookups : null
  const overallMiss = sumLookups > 0 ? sumMisses / sumLookups : null
  const overallStandin = sumLookups > 0 ? sumStandins / sumLookups : null
  const hotrodBudget = init.config.hotrod_budget
  const hotrodActive = hotrodBudget !== null || (overallStandin !== null && overallStandin > 0)
  const ramTargetGb = init.config.ram_cap_bytes ? Number((init.config.ram_cap_bytes / 1_073_741_824).toFixed(1)) : null
  const ramUsedGb = lastTick ? Number((lastTick.memory.footprint_bytes / 1_073_741_824).toFixed(2)) : null
  const fillRatio = ramTargetGb && ramUsedGb ? clamp(ramUsedGb / ramTargetGb, 0.12, 1) : 0.65
  const kvUsedMiB = lastTick ? Number((lastTick.memory.kv_cache_bytes / 1_048_576).toFixed(0)) : null
  const readMiB = lastTick ? Number(((lastTick.perf.ssd_demand_bytes_total + lastTick.perf.ssd_prefetch_bytes_total) / 1_048_576).toFixed(1)) : null
  const ssdMBs = lastTick
    ? Math.round((lastTick.perf.ssd_demand_bytes_per_sec + lastTick.perf.ssd_prefetch_bytes_per_sec) / 1_048_576)
    : null

  return {
    mode: 'telemetry',
    comparison,
    preset,
    sourceLabel: 'Live server',
    modelName: init.model.name,
    layoutName: new Set(activeSlotsArr).size > 1 ? 'active-uneven' : 'uniform',
    uniformBase,
    cylinders,
    hud: {
      tokPerSec: lastTick ? Number(lastTick.perf.tok_per_sec.toFixed(1)) : null,
      ssdMBs,
      hitPct: overallHit,
      bypassPct: overallStandin,
      ramGb: ramUsedGb,
      ramCeilingGb: ramTargetGb,
    },
    fuelTank: { label: 'Live SSD pool', totalReadMiB: readMiB, fillLevel: 0.78 },
    fuelLines: {
      flowSpeed: clamp(0.45 + (overallMiss ?? 0.05) * 9, 0.35, 2.3),
      intensity: clamp((overallMiss ?? 0.04) * 5.5, 0.15, 1),
      missRate: overallMiss,
      demandCV: null,
    },
    hotrod: {
      active: hotrodActive,
      budget: hotrodBudget,
      standinRate: overallStandin,
      glow: hotrodActive ? clamp(0.28 + (overallStandin ?? 0.05) * 4.5, 0.25, 1) : 0,
    },
    flywheel: {
      ramTargetGb,
      ramUsedGb,
      fillRatio,
      headroomGb: ramTargetGb !== null && ramUsedGb !== null ? Number(Math.max(0, ramTargetGb - ramUsedGb).toFixed(2)) : null,
      promptCacheRamMiB: null,
      kvUsedMiB,
      pressure: mac?.moments.at(-1)?.pressure ?? 'normal',
    },
  }
}

/** Build the complete 3D Engine Bay state from inspect preset, recorded telemetry, or live feed. */
export function buildEngineBayState(input: EngineBayInput): EngineBayState {
  const { mode, comparison } = input
  const preset: OperatingPreset = input.preset ?? 'hotrod_bypass'

  if (mode === 'telemetry') {
    const tel = input.telemetry
    if (tel?.scope && tel.scope.layers.length > 0) {
      const activeScope = tel.scope
      const useUniformData = comparison === 'uniform' && tel.uniformScope && tel.uniformScope.layers.length === activeScope.layers.length
      const shownScope = useUniformData ? tel.uniformScope! : activeScope
      const numLayers = shownScope.layers.length
      const slotMean = activeScope.layers.reduce((sum, r) => sum + (r.slots ?? DEFAULT_UNIFORM_BASE), 0) / numLayers
      const uniformBase = Math.max(8, Math.round(slotMean / 8) * 8)

      let missSum = 0
      let missCount = 0
      let standinSum = 0
      let standinCount = 0
      let hitSum = 0
      let hitCount = 0

      const cylinders: CylinderTelemetry[] = shownScope.layers.map((row, idx) => {
        const activeRow = activeScope.layers[idx] ?? row
        const activeSlots = activeRow.slots ?? uniformBase
        const uniformSlots = (useUniformData ? row.slots : null) ?? uniformBase
        const displaySlots = comparison === 'uniform' ? uniformSlots : activeSlots
        const { diameter, height } = cylinderGeometryScale(displaySlots, uniformBase)
        const missRate = row.miss_rate
        const standinRate = row.standin_rate
        const hitRate = missRate !== null && standinRate !== null
          ? clamp(1 - missRate - standinRate, 0, 1) : null
        if (missRate !== null) { missSum += missRate; missCount += 1 }
        if (standinRate !== null) { standinSum += standinRate; standinCount += 1 }
        if (hitRate !== null) { hitSum += hitRate; hitCount += 1 }

        const syntheticRatio = comparison === 'uniform' && !useUniformData && activeSlots > 0
          ? activeSlots / uniformSlots : 1
        const adjustedPressure = row.pressure !== null ? Number((row.pressure * syntheticRatio).toFixed(3)) : null
        const adjustedDemand = row.demand_ratio !== null ? Number((row.demand_ratio * Math.pow(syntheticRatio, 0.7)).toFixed(3)) : null
        const sens = layerSensitivityWeight(row.layer, numLayers)
        const heat = normalizeLayerHeat(missRate, adjustedDemand, adjustedPressure, sens)
        const kldContribution = clamp(((standinRate ?? missRate ?? 0) * 5.0 + 0.06) * sens, 0, 1)

        return {
          layer: row.layer,
          layerType: defaultLayerType(row.layer, numLayers),
          activeSlots,
          uniformSlots,
          displaySlots,
          diameterScale: diameter,
          heightScale: height,
          hitRate: hitRate !== null ? Number(hitRate.toFixed(4)) : null,
          missRate,
          standinRate,
          demandRatio: adjustedDemand,
          pressure: adjustedPressure,
          effectiveExperts: row.effective_experts,
          kldContribution: Number(kldContribution.toFixed(3)),
          heat: Number(heat.toFixed(3)),
          status: row.status,
        }
      })

      const avgMiss = missCount > 0 ? missSum / missCount : null
      const avgStandin = standinCount > 0 ? standinSum / standinCount : null
      const avgHit = hitCount > 0 ? hitSum / hitCount : null
      const launch = tel.run?.launch
      const hotrodBudget = launch?.hotrod_budget ?? tel.run?.hotrod_budget ?? null
      const hotrodActive = launch?.hotrod === 1 || tel.run?.hotrod === 1 || (avgStandin !== null && avgStandin > 0.005)
      const ramTargetGb = launch?.ram_gb ?? null
      const ramUsedGb = ramTargetGb !== null ? Number((ramTargetGb * 0.91).toFixed(1)) : null
      const demandCV = shownScope.demand_cv
      const cvBoost = demandCV !== null ? clamp(demandCV * 0.45, 0, 0.4) : 0
      const estSsdMBs = avgMiss !== null ? Math.round(clamp(avgMiss * 9500, 80, 2300)) : null
      const estTokS = avgMiss !== null ? Number(clamp(21.5 - avgMiss * 110, 4.5, 22).toFixed(1)) : null

      return {
        mode: 'telemetry',
        comparison,
        preset,
        sourceLabel: tel.run
          ? `Run ${tel.run.run_id.slice(0, 8)} (${shownScope.replies} replies)`
          : `${shownScope.replies} recorded replies`,
        modelName: tel.modelId,
        layoutName: comparison === 'uniform' ? 'uniform' : tel.layoutName,
        uniformBase,
        cylinders,
        hud: {
          tokPerSec: estTokS,
          ssdMBs: estSsdMBs,
          hitPct: avgHit,
          bypassPct: avgStandin,
          ramGb: ramUsedGb,
          ramCeilingGb: ramTargetGb,
        },
        fuelTank: { label: `${tel.modelId} on SSD`, totalReadMiB: null, fillLevel: 0.82 },
        fuelLines: {
          flowSpeed: clamp(0.45 + (avgMiss ?? 0.05) * 11 + cvBoost, 0.35, 2.4),
          intensity: clamp((avgMiss ?? 0.05) * 6.5 + cvBoost, 0.15, 1),
          missRate: avgMiss,
          demandCV,
        },
        hotrod: {
          active: hotrodActive,
          budget: hotrodBudget,
          standinRate: avgStandin,
          glow: hotrodActive ? clamp(0.25 + (avgStandin ?? 0.06) * 5.2, 0.25, 1) : 0,
        },
        flywheel: {
          ramTargetGb,
          ramUsedGb,
          fillRatio: ramTargetGb ? clamp((ramUsedGb ?? ramTargetGb * 0.9) / ramTargetGb, 0.15, 0.96) : 0.72,
          headroomGb: ramTargetGb !== null && ramUsedGb !== null ? Number(Math.max(0, ramTargetGb - ramUsedGb).toFixed(2)) : null,
          promptCacheRamMiB: launch?.prompt_cache_ram_mib ?? null,
          kvUsedMiB: null,
          pressure: 'normal',
        },
      }
    }

    if (input.live) {
      const liveState = buildFromLive(input.live.feed, input.live.mac, comparison, preset)
      if (liveState) return liveState
    }
  }

  // Inspect mode (driven by the active Operating-State Preset & selected layout).
  const profile = OPERATING_PRESETS[preset]
  const saved = input.savedLayout
  const useSaved = saved && saved.slots.length > 0
  const baseSlots = useSaved ? saved.reference_base : DEFAULT_UNIFORM_BASE
  const rawSlots = useSaved
    ? saved.slots
    : (input.inspectBuiltin === 'uniform'
      ? Array.from({ length: DEFAULT_QWEN4_SLOTS.length }, () => DEFAULT_UNIFORM_BASE)
      : [...DEFAULT_QWEN4_SLOTS])
  const numLayers = rawSlots.length
  const layoutName = comparison === 'uniform'
    ? 'uniform'
    : (useSaved ? saved.name : (input.inspectBuiltin === 'uniform' ? 'uniform' : 'qwen4-sensitivity'))

  const cylinders: CylinderTelemetry[] = rawSlots.map((slots, layer) => {
    const displaySlots = comparison === 'uniform' ? baseSlots : slots
    const { diameter, height } = cylinderGeometryScale(displaySlots, baseSlots)
    const sens = layerSensitivityWeight(layer, numLayers)
    const slotTightness = clamp(baseSlots / Math.max(24, displaySlots), 0.65, 1.5)
    // Combine operating preset load with per-layer tightness so presets visibly change cylinder heat.
    const simHeat = clamp(profile.heatBias * (0.65 + 0.35 * slotTightness) + sens * 0.08, 0.06, 0.98)
    const simMiss = clamp(profile.missPct * slotTightness, 0.01, 0.75)
    const simBypass = profile.hotrodActive ? clamp(profile.bypassPct * slotTightness, 0, 0.4) : 0
    const simHit = clamp(1 - simMiss - simBypass, 0, 1)
    const status: CylinderTelemetry['status'] =
      simHeat >= 0.68 ? 'tight' : simHeat <= 0.28 ? 'spare' : 'balanced'
    return {
      layer,
      layerType: defaultLayerType(layer, numLayers),
      activeSlots: slots,
      uniformSlots: baseSlots,
      displaySlots,
      diameterScale: diameter,
      heightScale: height,
      hitRate: Number(simHit.toFixed(3)),
      missRate: Number(simMiss.toFixed(3)),
      standinRate: Number(simBypass.toFixed(3)),
      demandRatio: Number((0.7 + slotTightness * 0.3).toFixed(2)),
      pressure: Number((0.65 + profile.heatBias * 0.55 * slotTightness).toFixed(2)),
      effectiveExperts: Number((displaySlots * (0.65 + profile.heatBias * 0.5 * slotTightness)).toFixed(1)),
      kldContribution: Number(clamp((simBypass * 3.8 + sens * 0.25) * sens, 0, 1).toFixed(3)),
      heat: Number(simHeat.toFixed(3)),
      status,
    }
  })

  return {
    mode: 'inspect',
    comparison,
    preset,
    sourceLabel: useSaved ? `Saved: ${saved.name} · ${profile.label}` : `${profile.label} simulation`,
    modelName: useSaved ? (saved.model_id ?? 'Custom MoE') : 'Qwen4-35B-A3B',
    layoutName,
    uniformBase: baseSlots,
    cylinders,
    hud: {
      tokPerSec: profile.tokPerSec,
      ssdMBs: profile.ssdMBs,
      hitPct: profile.hitPct,
      bypassPct: profile.bypassPct,
      ramGb: profile.ramGb,
      ramCeilingGb: profile.ramCeilingGb,
    },
    fuelTank: { label: 'SSD model weights (~20 GB)', totalReadMiB: null, fillLevel: 0.85 },
    fuelLines: {
      flowSpeed: profile.flowSpeed,
      intensity: profile.flowIntensity,
      missRate: profile.missPct,
      demandCV: comparison === 'uniform' ? 0.76 : 0.40,
    },
    hotrod: {
      active: profile.hotrodActive,
      budget: profile.hotrodBudget,
      standinRate: profile.bypassPct,
      glow: profile.hotrodGlow,
    },
    flywheel: {
      ramTargetGb: profile.ramCeilingGb,
      ramUsedGb: profile.ramGb,
      fillRatio: profile.ramFill,
      headroomGb: Number(Math.max(0, profile.ramCeilingGb - profile.ramGb).toFixed(2)),
      promptCacheRamMiB: 0,
      kvUsedMiB: 512,
      pressure: profile.pressure,
    },
  }
}

export const SUBSYSTEM_ORDER: readonly SubsystemId[] = [
  'fuel_tank',
  'fuel_lines',
  'engine_block',
  'hotrod_turbo',
  'flywheel_cooling',
]

export const SHOP_MANUAL: Record<SubsystemId, ShopManualCard> = {
  fuel_tank: {
    title: 'Fuel Tank',
    subtitle: 'SSD Storage · Full MoE Weights & Inactive Experts',
    whatItIs:
      'Holds every routed expert of the model packed into per-layer files on the Mac’s internal SSD (`packed_experts/layer_XX.bin`). Because a 35B MoE model is larger than a 16 GB Mac’s unified memory, only a hot subset of experts rides in RAM while the rest wait in the tank.',
    healthy:
      'Steady, predictable reads mostly during prompt reading (prefill) and topic switches, with low demand bytes per generated token.',
    bottleneck:
      'On a MacBook Air M4, random expert-sized SSD reads top out around 2.2–2.3 GB/s. If the cache misses constantly, the GPU stalls waiting on the SSD and decode speed drops to disk bandwidth.',
    tuning: [
      { flag: '--ram <GB>', effect: 'Gives the engine more RAM slots so fewer experts have to be pulled from the tank.' },
      { flag: '--no-mmproj', effect: 'Skips loading the ~0.84 GB vision tower and hands that RAM straight to the expert cache.' },
      { flag: 'Internal SSD', effect: 'Keep active daily models in ~/.tinytitan/models rather than slower external storage.' },
    ],
  },
  fuel_lines: {
    title: 'Fuel Lines & Injectors',
    subtitle: 'SSD-to-RAM Streaming · pread & Speculative Prefetch',
    whatItIs:
      'The high-pressure streaming pipeline (`PreadExpertStreamer` + prefetch ring) that pulls missing experts from disk into resident RAM slots via parallel `pread`. A per-layer Ghost-LFU cache with 256-step halving decay decides which experts stay resident and which get evicted.',
    healthy:
      'Calm, steady cyan pulses with low miss rate (<6% decode misses) and low SSD spread (CV) across layers. Prefetching hides reads behind GPU attention work.',
    bottleneck:
      'Fast amber/crimson surging lines mean frequent demand misses are waking the SSD on the critical path. A single rank-0 miss forces the GPU to stall until the injector delivers that expert.',
    tuning: [
      { flag: '--slot-layout <name>', effect: 'Moves RAM slots to the layers with the highest miss-per-MB slope to quiet the fuel lines.' },
      { flag: 'stowaway-layouts fit', effect: 'Fits a custom per-layer slot map from your real telemetry or route traces.' },
      { flag: '--hotrod-budget <x>', effect: 'Lets HotRod answer secondary-rank misses from RAM instead of opening the injectors.' },
    ],
  },
  engine_block: {
    title: 'Engine Block',
    subtitle: 'Layer Cylinders & Per-Layer Slot Layout',
    whatItIs:
      'Each cylinder is one transformer MoE layer (40 cylinders on Qwen4-35B-A3B). Its diameter and height reflect how many expert cache slots that layer holds under the active `--slot-layout`. Uneven layouts like `qwen4-sensitivity` give larger bore to sensitive, high-churn early/mid layers (L0, L2, L14, L18) and narrower bore to wide, low-damage late layers — inside the exact same total RAM byte budget.',
    healthy:
      'Uniform cool-to-slate thermal collars across the bank: SSD demand reads are spread evenly (low CV) and working-set pressure stays near or below 1.0× slots.',
    bottleneck:
      'Isolated glowing crimson collars indicate tight layers where the router’s effective working set (2^entropy) exceeds its slots while other cylinders sit with spare headroom.',
    tuning: [
      { flag: '--slot-layout <name>', effect: 'Selects `uniform`, `qwen4-sensitivity`, or a custom profile from ~/.tinytitan/slot-layouts/.' },
      { flag: 'Fit Layout (Explore)', effect: 'Rebalances tight and spare cylinders directly from your recorded telemetry.' },
      { flag: 'TINYTITAN_LAYER_SLOTS', effect: 'Explicit comma-separated slot counts per layer for controlled A/B tests.' },
    ],
  },
  hotrod_turbo: {
    title: 'Bypass Manifold / Turbo',
    subtitle: 'HotRod Approximate Routing & KLD Guard',
    whatItIs:
      'HotRod is an optional decode bypass. When a secondary-rank expert (rank ≥ 1) misses RAM, HotRod checks whether a resident stand-in is close enough in router logit space (`weight × gap ≤ budget`). A two-regime knapsack tightens substitutions when the SSD is already awake and caps per-layer regret to protect accuracy (KLD).',
    healthy:
      'Thin warm amber wastegate glow when active: cuts SSD waits 2–2.5× while keeping stand-in rate modest (7–12%) and KL divergence tight against exact 8-bit reference output.',
    bottleneck:
      'Over-aggressive budgets (or `--hotrod-min-rank 0`) light the manifold crimson and raise KLD, which can cause code drift or repetition loops. Turning HotRod off eliminates stand-ins completely at the cost of lower tok/s.',
    tuning: [
      { flag: '--hotrod-budget 0.02', effect: 'Daily default on Qwen4: tight KLD for coding and multi-step tool use.' },
      { flag: '--hotrod-budget 0.03', effect: 'Faster option: slightly higher speed and KLD.' },
      { flag: 'Omit --hotrod', effect: 'Precise mode: 100% exact bit-reproducible output with zero stand-ins.' },
      { flag: '--hotrod-min-rank <n>', effect: 'Default 1 keeps the #1 (rank-0) expert always exact.' },
    ],
  },
  flywheel_cooling: {
    title: 'Flywheel & Cooling Reservoir',
    subtitle: 'Unified Memory Ceiling (`--ram`) & KV / Prompt Cache',
    whatItIs:
      'The flywheel keeps conversation state spinning across turns (KV cache + live prompt continuation), while the smoked-glass cooling reservoir visualizes your unified memory ceiling (`--ram`). Resident weights, KV cache, prompt-cache RAM snapshots, and the expert slot cache all share this reservoir.',
    healthy:
      'Fluid stays comfortably below the crimson ceiling ring with normal macOS memory pressure and zero swap growth, leaving room for both long context and a large expert cache.',
    bottleneck:
      'Pushing the reservoir past the ceiling triggers macOS memory pressure, swapping, or thermal throttling — cutting throughput in half on a fanless MacBook Air.',
    tuning: [
      { flag: '--ram <GB>', effect: 'Sets the total unified-memory target (e.g. 11.2 or 11.3 on a 16 GB Mac).' },
      { flag: '--prompt-cache-ram 0', effect: 'Spills idle snapshots to ~/.tinytitan/prompt-cache on disk and gives ~512 MiB back to expert slots.' },
      { flag: '--kv <4|8|16>', effect: 'Lower KV precision (default 8-bit) shrinks context memory at long prompt lengths.' },
    ],
  },
}

/** Build a Shop Manual card for an individual clicked cylinder (layer). */
export function layerManualCard(cylinder: CylinderTelemetry, state: EngineBayState): ShopManualCard {
  const delta = cylinder.activeSlots - cylinder.uniformSlots
  const deltaText = delta === 0 ? 'equal to uniform' : `${delta > 0 ? '+' : ''}${delta} vs uniform (${cylinder.uniformSlots})`
  const cycle = layerCycleStage(cylinder.layer, state.cylinders.length)
  const statusSummary =
    cylinder.status === 'tight'
      ? 'This cylinder is currently running tight: its working set is pushing against its allocated slots and drawing extra SSD demand reads.'
      : cylinder.status === 'spare'
        ? 'This cylinder has comfortable headroom: its effective active experts fit easily inside its allocated slots.'
        : 'This cylinder is well balanced between slot allocation, working-set breadth, and SSD demand share.'

  return {
    title: `Cylinder L${cylinder.layer} (${cycle.stageName}${cycle.hasNgramLookup ? ' + N-Gram' : ''})`,
    subtitle: `${cylinder.displaySlots} slots · ${deltaText} · ${cylinder.status.toUpperCase()}`,
    whatItIs:
      `${cycle.description} Under \`${state.layoutName}\`, Layer ${cylinder.layer} holds ${cylinder.displaySlots} resident expert slots in RAM. Estimated relative KLD sensitivity impact: ${Math.round(cylinder.kldContribution * 100)}%.`,
    healthy:
      'Working-set pressure ≤ 1.0× slots, SSD demand share near 1.0× fair share, and low rank-0 miss rate.',
    bottleneck: statusSummary,
    tuning: [
      {
        flag: cylinder.status === 'tight' ? `Grow L${cylinder.layer} (+8 to +16 slots)` : cylinder.status === 'spare' ? `Borrow from L${cylinder.layer} (−8 to −16 slots)` : 'Keep current slot count',
        effect: cylinder.status === 'tight'
          ? 'Use Explore → Fit Layout (or `stowaway-layouts fit`) to shift slots from spare layers into this cylinder.'
          : cylinder.status === 'spare'
            ? 'Safe donor layer when rebalancing slots toward tighter cylinders within the same RAM budget.'
            : 'Already near equilibrium for this workload.',
      },
      { flag: '--slot-layout <name>', effect: 'Compare `uniform` vs. active layout directly using the toggle above the 3D bay.' },
    ],
  }
}
