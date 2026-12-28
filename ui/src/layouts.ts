// Bridge to `Stowaway.app`'s `/layouts/` endpoints (backed by `tools/slot_layout_tool.py`).

export type FitObjective = 'balanced' | 'rank0' | 'misses'

export interface SavedLayoutSummary {
  name: string
  model_id?: string | null
  num_layers: number
  reference_base: number
  floor_slots?: number | null
  slots: number[]
  source?: string | null
  created_at?: string | null
  notes?: string | null
}

export interface FitPreviewResult {
  model_id: string
  source_layout: string
  replies: number
  runs: number
  anchor_slots: number[]
  slots: number[]
  num_layers: number
  reference_base: number
  floor_slots: number
  used_bytes: number
  budget_bytes: number
  demand_cv: number | null
  stability_r: number | null
  tight_before: number[]
  spare_before: number[]
  layout: SavedLayoutSummary
  saved_path: string | null
}

const BUILTIN_NAMES = new Set(['uniform', 'early-heavy', 'qwen4-sensitivity', 'inkling2-sensitivity'])
const NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]*$/

/** Matches `NamedSlotLayout.isValidName` and refuses built-in profile names. */
export function layoutNameError(raw: string): string | null {
  const name = raw.trim()
  if (!name) return 'Enter a layout name (e.g. cpp-code).'
  if (name === '.' || name === '..' || name.includes('..') || !NAME_PATTERN.test(name)) {
    return 'Use letters, digits, ".", "-" or "_" (no spaces or slashes).'
  }
  if (BUILTIN_NAMES.has(name)) {
    return `'${name}' is a built-in layout name; choose another name.`
  }
  return null
}

export function isValidLayoutName(raw: string): boolean {
  return layoutNameError(raw) === null
}

async function askLayout<T>(action: string, params: Record<string, string>, signal?: AbortSignal): Promise<T> {
  const query = new URLSearchParams(params).toString()
  const response = await fetch(`/layouts/${action}${query ? `?${query}` : ''}`, { signal })
  const text = await response.text()
  let parsed: unknown = null
  try {
    parsed = JSON.parse(text)
  } catch {
    throw new Error(response.ok ? 'Layout tool returned invalid JSON.' : `Layout action failed (${response.status}).`)
  }
  if (!response.ok) {
    const message = (parsed as { error?: string } | null)?.error
    throw new Error(message || `Layout action failed (${response.status}).`)
  }
  return parsed as T
}

export const listSavedLayouts = (signal?: AbortSignal) =>
  askLayout<SavedLayoutSummary[]>('list', {}, signal)

export const showSavedLayout = (name: string, signal?: AbortSignal) =>
  askLayout<SavedLayoutSummary>('show', { name }, signal)

export const deleteSavedLayout = (name: string) =>
  askLayout<{ deleted: string; path: string }>('delete', { name })

export interface FitRequest {
  model: string
  day?: string
  runId?: string
  prompt?: string
  maxShift?: number
  objective?: FitObjective
  allReplies?: boolean
}

function fitParams(req: FitRequest): Record<string, string> {
  return {
    model: req.model,
    ...(req.day ? { day: req.day } : {}),
    ...(req.runId ? { run_id: req.runId } : {}),
    ...(req.prompt ? { prompt: req.prompt } : {}),
    ...(req.maxShift !== undefined ? { max_shift: String(req.maxShift) } : {}),
    ...(req.objective ? { objective: req.objective } : {}),
    ...(req.allReplies ? { all_replies: '1' } : {}),
  }
}

export const previewTelemetryFit = (req: FitRequest, signal?: AbortSignal) =>
  askLayout<FitPreviewResult>('preview', fitParams(req), signal)

export const saveTelemetryFit = (
  req: FitRequest & { name: string; notes?: string; force?: boolean },
) => askLayout<FitPreviewResult>('save', {
  ...fitParams(req),
  name: req.name.trim(),
  ...(req.notes?.trim() ? { notes: req.notes.trim() } : {}),
  ...(req.force ? { force: '1' } : {}),
})
