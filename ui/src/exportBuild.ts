// Pure Export Build serializer: CLI command, YAML block, and JSON object
// for launching Stowaway with a saved `--slot-layout <name>`.

import type { LayoutFitRun, RunLaunchConfig } from './explore.ts'

export type ExportPreset = 'from-run' | 'agentic' | 'daily' | 'precise'
export type ExportFormat = 'cli' | 'yaml' | 'json'

export const DEFAULT_REASONING_BUDGET_MESSAGE = 'Okay, time to stop thinking and write the answer.'

export interface ExportBuildConfig {
  profileName: string
  layoutName: string
  modelId: string
  modelStem: string
  baseUrl: string
  contextWindow: number
  maxTokens: number
  trimTarget: number
  ramGb: number | null
  promptCacheRamMiB: number | null
  hotrod: boolean
  hotrodBudget: number | null
  hotrodMinRank: number | null
  reasoningBudget: number | null
  reasoningBudgetMessage: string
  noMmproj: boolean
  thinking: string
  concurrency: number
  client: string
  answers: string
}

export interface ExportedModelEntry {
  id: string
  command: string
  contextWindow: number
  maxTokens: number
  trimTarget: number
  reasoning: boolean
  input: string[]
  sampling: {
    thinking: {
      reasoningEffort: string
      temperature: number
      top_p: number
      top_k: number
      presence_penalty: number
    }
    instruct: {
      temperature: number
      top_p: number
      top_k: number
      presence_penalty: number
    }
  }
}

export interface ExportedProviderBlock {
  baseUrl: string
  auth: 'none'
  models: ExportedModelEntry[]
}

export type ExportedConfigDocument = Record<string, ExportedProviderBlock>

/** Strip telemetry `_4-Bit` width suffix so `--model` matches launcher stems cleanly. */
export function launcherModelStem(modelId: string): string {
  const leaf = modelId.split('/').at(-1) ?? modelId
  return leaf.replace(/_[0-9]+-Bit$/i, '')
}

/** Readable model display ID for the exported YAML/JSON `id` field. */
export function displayModelId(modelId: string): string {
  const stem = launcherModelStem(modelId)
  if (/^qwen4-35b-a3b/i.test(stem)) return 'Qwen4-35B-A3B'
  if (/^gemma-4-26b-a4b/i.test(stem)) return 'Gemma-4-26B-A4B'
  if (/inkling-2-mini/i.test(stem)) return 'Inkling-2-Mini'
  if (/^ornith-1\.5-35b-a3b/i.test(stem)) return 'Ornith-1.5-35B-A3B'
  if (/^qwen3\.6-35b-a3b/i.test(stem)) return 'Qwen3.6-35B-A3B'
  return stem
}

/** Build an initial export config pre-filled from a telemetry run and preset. */
export function configFromRun(
  modelId: string,
  layoutName: string,
  run: LayoutFitRun | null,
  preset: ExportPreset = 'from-run',
): ExportBuildConfig {
  const launch: Partial<RunLaunchConfig> = run?.launch ?? {}
  const port = launch.port ?? 8081
  const thinking = launch.thinking ?? 'high'
  const base: ExportBuildConfig = {
    profileName: layoutName,
    layoutName,
    modelId: displayModelId(modelId),
    modelStem: launcherModelStem(modelId),
    baseUrl: `http://localhost:${port}/v1`,
    contextWindow: 122880,
    maxTokens: 32768,
    trimTarget: 0.3,
    ramGb: launch.ram_gb ?? 11.2,
    promptCacheRamMiB: launch.prompt_cache_ram_mib ?? 0,
    hotrod: launch.hotrod === 1 || (launch.hotrod === undefined && run?.hotrod === 1),
    hotrodBudget: launch.hotrod_budget ?? run?.hotrod_budget ?? null,
    hotrodMinRank: launch.hotrod_min_rank ?? null,
    reasoningBudget: launch.reasoning_budget ?? 16384,
    reasoningBudgetMessage: launch.reasoning_budget_message || DEFAULT_REASONING_BUDGET_MESSAGE,
    noMmproj: launch.no_mmproj ?? true,
    thinking,
    concurrency: launch.concurrency ?? 1,
    client: 'server',
    answers: 'default',
  }
  return applyPreset(base, preset, run)
}

/** Apply a speed/accuracy preset without losing the user's edited non-HotRod fields. */
export function applyPreset(
  config: ExportBuildConfig,
  preset: ExportPreset,
  run: LayoutFitRun | null,
): ExportBuildConfig {
  if (preset === 'agentic') {
    return { ...config, hotrod: true, hotrodBudget: 0.02, hotrodMinRank: null }
  }
  if (preset === 'daily') {
    return { ...config, hotrod: true, hotrodBudget: 0.03, hotrodMinRank: null }
  }
  if (preset === 'precise') {
    return { ...config, hotrod: false, hotrodBudget: null, hotrodMinRank: null }
  }
  const launch = run?.launch
  return {
    ...config,
    hotrod: launch ? launch.hotrod === 1 : run?.hotrod === 1,
    hotrodBudget: launch?.hotrod_budget ?? run?.hotrod_budget ?? null,
    hotrodMinRank: launch?.hotrod_min_rank ?? null,
  }
}

const quoteDouble = (text: string) => `"${text.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`

const formatRam = (gb: number) => (Number.isInteger(gb) ? String(gb) : String(Number(gb.toFixed(1))))

/**
 * Single-line `stowaway ...` launch command.
 * Never emits `TINYTITAN_ELASTIC_SLOTS=1` when `--slot-layout` is set.
 */
export function buildCliCommand(config: ExportBuildConfig): string {
  const parts: string[] = ['stowaway']
  if (config.ramGb !== null && Number.isFinite(config.ramGb) && config.ramGb > 0) {
    parts.push('--ram', formatRam(config.ramGb))
  }
  if (config.promptCacheRamMiB !== null && Number.isFinite(config.promptCacheRamMiB) && config.promptCacheRamMiB >= 0) {
    parts.push('--prompt-cache-ram', String(Math.round(config.promptCacheRamMiB)))
  }
  if (config.hotrod) {
    if (config.hotrodBudget !== null && Number.isFinite(config.hotrodBudget)) {
      parts.push('--hotrod-budget', String(config.hotrodBudget))
    } else {
      parts.push('--hotrod')
    }
    if (config.hotrodMinRank !== null && Number.isFinite(config.hotrodMinRank) && config.hotrodMinRank !== 1) {
      parts.push('--hotrod-min-rank', String(Math.round(config.hotrodMinRank)))
    }
  }
  if (config.layoutName.trim()) {
    parts.push('--slot-layout', config.layoutName.trim())
  }
  if (config.reasoningBudget !== null && Number.isFinite(config.reasoningBudget) && config.reasoningBudget >= 0) {
    parts.push('--reasoning-budget', String(Math.round(config.reasoningBudget)))
    if (config.reasoningBudgetMessage.trim()) {
      parts.push('--reasoning-budget-message', quoteDouble(config.reasoningBudgetMessage.trim()))
    }
  }
  if (config.noMmproj) {
    parts.push('--no-mmproj')
  }
  if (config.client.trim()) {
    parts.push('--client', config.client.trim())
  }
  if (config.modelStem.trim()) {
    parts.push('--model', config.modelStem.trim())
  }
  if (config.answers.trim()) {
    parts.push('--answers', config.answers.trim())
  }
  if (config.thinking.trim()) {
    parts.push('--thinking', config.thinking.trim())
  }
  if (Number.isFinite(config.concurrency) && config.concurrency >= 1) {
    parts.push('--concurrency', String(Math.round(config.concurrency)))
  }
  return parts.join(' ')
}

function providerKey(profileName: string): string {
  const clean = profileName.trim().replace(/[^A-Za-z0-9._-]+/g, '-') || 'custom'
  return clean.startsWith('stowaway-') ? clean : `stowaway-${clean}`
}

function reasoningEffortOf(thinking: string): string {
  const lowered = thinking.trim().toLowerCase()
  if (lowered === 'off' || lowered === 'on' || lowered === '') return 'high'
  return lowered
}

/** Exact config object shared by the YAML and JSON export tabs. */
export function buildConfigObject(config: ExportBuildConfig): ExportedConfigDocument {
  const reasoning = config.thinking.trim().toLowerCase() !== 'off'
  const effort = reasoningEffortOf(config.thinking)
  return {
    [providerKey(config.profileName)]: {
      baseUrl: config.baseUrl.trim() || 'http://localhost:8081/v1',
      auth: 'none',
      models: [
        {
          id: config.modelId.trim() || 'Stowaway-Model',
          command: buildCliCommand(config),
          contextWindow: Math.round(config.contextWindow),
          maxTokens: Math.round(config.maxTokens),
          trimTarget: Number(config.trimTarget),
          reasoning,
          input: config.noMmproj ? ['text'] : ['text', 'image'],
          sampling: {
            thinking: {
              reasoningEffort: effort,
              temperature: 1.0,
              top_p: 0.95,
              top_k: 20,
              presence_penalty: 0,
            },
            instruct: {
              temperature: 0.7,
              top_p: 0.8,
              top_k: 20,
              presence_penalty: 1.5,
            },
          },
        },
      ],
    },
  }
}

const yamlSingleQuote = (text: string) => `'${text.replace(/'/g, "''")}'`

const yamlScalar = (text: string) =>
  /^[A-Za-z0-9._/:+-]+$/.test(text) && !['true', 'false', 'null', 'none'].includes(text.toLowerCase())
    ? text
    : yamlSingleQuote(text)

const formatFloat1 = (value: number) => (Number.isInteger(value) ? value.toFixed(1) : String(value))

/** Structured YAML matching Stowaway's client config schema. */
export function serializeYaml(config: ExportBuildConfig): string {
  const doc = buildConfigObject(config)
  const key = Object.keys(doc)[0]!
  const block = doc[key]!
  const model = block.models[0]!
  const t = model.sampling.thinking
  const ins = model.sampling.instruct
  const lines = [
    `${key}:`,
    `  baseUrl: ${block.baseUrl}`,
    `  auth: ${block.auth}`,
    `  models:`,
    `    - id: ${yamlScalar(model.id)}`,
    `      command: ${yamlSingleQuote(model.command)}`,
    `      contextWindow: ${model.contextWindow}`,
    `      maxTokens: ${model.maxTokens}`,
    `      trimTarget: ${model.trimTarget}`,
    `      reasoning: ${model.reasoning}`,
    `      input:`,
    ...model.input.map((item) => `        - ${item}`),
    `      sampling:`,
    `        thinking: { reasoningEffort: ${t.reasoningEffort}, temperature: ${formatFloat1(t.temperature)}, top_p: ${t.top_p}, top_k: ${t.top_k}, presence_penalty: ${t.presence_penalty} }`,
    `        instruct: { temperature: ${formatFloat1(ins.temperature)}, top_p: ${ins.top_p}, top_k: ${ins.top_k}, presence_penalty: ${ins.presence_penalty} }`,
  ]
  return `${lines.join('\n')}\n`
}

/** Pretty-printed JSON of the exact same config object. */
export function serializeJson(config: ExportBuildConfig): string {
  return `${JSON.stringify(buildConfigObject(config), null, 2)}\n`
}

export function exportFilename(config: ExportBuildConfig, format: ExportFormat): string {
  const key = providerKey(config.profileName)
  return format === 'cli' ? `${key}.sh` : format === 'yaml' ? `${key}.yaml` : `${key}.json`
}

export function exportMimeType(format: ExportFormat): string {
  return format === 'json' ? 'application/json' : format === 'yaml' ? 'text/yaml' : 'text/plain'
}
