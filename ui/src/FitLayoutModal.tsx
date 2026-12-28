import { useEffect, useState } from 'react'
import { fixed, inMB } from './format.ts'
import {
  deleteSavedLayout, layoutNameError, previewTelemetryFit, saveTelemetryFit, showSavedLayout,
  type FitObjective, type FitPreviewResult, type SavedLayoutSummary,
} from './layouts.ts'
import type { PromptSize } from './trends.ts'

type ModalTab = 'fit' | 'saved'

export function FitLayoutModal({
  model, day, runId, prompt, allReplies, savedLayouts, onClose, onSaved, onDeleted, onExport,
}: {
  model: string
  day: string
  runId: string
  prompt: PromptSize
  allReplies: boolean
  savedLayouts: SavedLayoutSummary[]
  onClose: () => void
  onSaved: (name: string) => void
  onDeleted: () => void
  onExport: (name: string) => void
}) {
  const [tab, setTab] = useState<ModalTab>('fit')
  const [name, setName] = useState('')
  const [notes, setNotes] = useState('')
  const [maxShift, setMaxShift] = useState(24)
  const [objective, setObjective] = useState<FitObjective>('balanced')
  const [preview, setPreview] = useState<FitPreviewResult | null>(null)
  const [busy, setBusy] = useState<'preview' | 'save' | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [savedName, setSavedName] = useState<string | null>(null)

  const [inspected, setInspected] = useState<SavedLayoutSummary | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null)
  const [manageError, setManageError] = useState<string | null>(null)

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const fitReq = { model, day, runId, prompt, maxShift, objective, allReplies }
  const nameErr = name.trim() ? layoutNameError(name) : null
  const alreadyExists = savedLayouts.some((item) => item.name === name.trim())

  const runPreview = async () => {
    setBusy('preview')
    setError(null)
    setSavedName(null)
    try {
      const result = await previewTelemetryFit(fitReq)
      setPreview(result)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Preview failed.')
    } finally {
      setBusy(null)
    }
  }

  const runSave = async () => {
    const validation = layoutNameError(name)
    if (validation) {
      setError(validation)
      return
    }
    setBusy('save')
    setError(null)
    try {
      const result = await saveTelemetryFit({
        ...fitReq, name: name.trim(), notes, force: alreadyExists,
      })
      setPreview(result)
      setSavedName(result.layout.name)
      onSaved(result.layout.name)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Save failed.')
    } finally {
      setBusy(null)
    }
  }

  const inspect = async (layoutName: string) => {
    setManageError(null)
    if (inspected?.name === layoutName) {
      setInspected(null)
      return
    }
    try {
      setInspected(await showSavedLayout(layoutName))
    } catch (err) {
      setManageError(err instanceof Error ? err.message : 'Could not load layout.')
    }
  }

  const remove = async (layoutName: string) => {
    setManageError(null)
    try {
      await deleteSavedLayout(layoutName)
      if (inspected?.name === layoutName) setInspected(null)
      setConfirmDelete(null)
      onDeleted()
    } catch (err) {
      setManageError(err instanceof Error ? err.message : 'Delete failed.')
    }
  }

  const diffRows = preview
    ? preview.slots.map((next, layer) => ({ layer, old: preview.anchor_slots[layer] ?? 0, next }))
      .filter(({ old, next }) => old !== next)
    : []

  const sliceParts = [
    model,
    day ? `day ${day}` : 'all days',
    runId ? `run ${runId.slice(0, 8)}` : null,
    prompt ? `${prompt} prompts` : null,
    allReplies ? 'all replies' : 'decode-focused',
  ].filter(Boolean)

  return (
    <div className="modal-backdrop" role="presentation" onClick={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="modal card" role="dialog" aria-modal="true" aria-labelledby="fit-modal-title">
        <header className="modal-head">
          <div>
            <h2 id="fit-modal-title">Fit Slot Layout</h2>
            <p className="note">{sliceParts.join(' · ')}</p>
          </div>
          <div className="modal-head-actions">
            <div className="toggle" role="group" aria-label="Fit modal view">
              <button type="button" aria-pressed={tab === 'fit'} onClick={() => setTab('fit')}>Fit new</button>
              <button type="button" aria-pressed={tab === 'saved'} onClick={() => setTab('saved')}>
                Saved ({savedLayouts.length})
              </button>
            </div>
            <button type="button" className="plain" onClick={onClose} aria-label="Close">Close</button>
          </div>
        </header>

        {tab === 'fit' ? (
          <div className="modal-body">
            <div className="modal-form">
              <label>
                <span>Layout name</span>
                <input type="text" value={name} onChange={(e) => { setName(e.target.value); setSavedName(null) }}
                  placeholder="cpp-code" aria-invalid={nameErr !== null} />
                {nameErr && <small className="worse">{nameErr}</small>}
                {!nameErr && alreadyExists && <small className="note">Exists: saving will overwrite it.</small>}
              </label>
              <label>
                <span>Max shift (slots)</span>
                <select value={maxShift} onChange={(e) => setMaxShift(Number(e.target.value))}>
                  {[8, 16, 24, 32, 40].map((v) => <option key={v} value={v}>±{v} slots</option>)}
                </select>
              </label>
              <label>
                <span>Objective</span>
                <select value={objective} onChange={(e) => setObjective(e.target.value as FitObjective)}>
                  <option value="balanced">Balanced (HotRod quality + speed)</option>
                  <option value="rank0">Rank-0 (HotRod speed)</option>
                  <option value="misses">Misses (exact / HotRod off)</option>
                </select>
              </label>
              <label className="span-full">
                <span>Notes (optional)</span>
                <input type="text" value={notes} onChange={(e) => setNotes(e.target.value)}
                  placeholder="e.g. C++ sessions on Dec 27" />
              </label>
            </div>

            <div className="modal-actions">
              <button type="button" onClick={runPreview} disabled={busy !== null}>
                {busy === 'preview' ? 'Computing preview…' : 'Preview'}
              </button>
              <button type="button" className="primary" onClick={runSave}
                disabled={busy !== null || !name.trim() || nameErr !== null}>
                {busy === 'save' ? 'Saving…' : alreadyExists ? 'Overwrite Layout' : 'Save Layout'}
              </button>
              {savedName && (
                <button type="button" className="primary" onClick={() => onExport(savedName)}>
                  Export Build →
                </button>
              )}
            </div>

            {error && <p className="problem" role="alert">{error}</p>}
            {savedName && (
              <p className="notice-good">
                Saved <b>{savedName}</b> to <code>~/.tinytitan/slot-layouts/{savedName}.json</code>.
              </p>
            )}

            {preview && (
              <div className="fit-preview">
                <div className="fit-preview-meta">
                  <span><b>{preview.replies}</b> replies ({preview.runs} {preview.runs === 1 ? 'run' : 'runs'})</span>
                  <span>Base <b>{preview.reference_base}</b> · Floor <b>{preview.floor_slots}</b></span>
                  <span>
                    Budget: <b>{fixed(inMB(preview.used_bytes), 1)}</b> / {fixed(inMB(preview.budget_bytes), 1)} MiB
                    {preview.used_bytes <= preview.budget_bytes ? ' ✓' : ' (over)'}
                  </span>
                </div>
                {diffRows.length === 0 ? (
                  <p className="note">No layer changes — the current layout already matches this slice.</p>
                ) : (
                  <div className="diff-chips" aria-label="Per-layer slot changes">
                    {diffRows.map(({ layer, old, next }) => {
                      const delta = next - old
                      return (
                        <span key={layer} className={`diff-chip ${delta > 0 ? 'gain' : 'loss'}`}>
                          <b>L{layer}</b> {old}→{next} <em>{delta > 0 ? `+${delta}` : delta}</em>
                        </span>
                      )
                    })}
                  </div>
                )}
              </div>
            )}
          </div>
        ) : (
          <div className="modal-body">
            {manageError && <p className="problem" role="alert">{manageError}</p>}
            {savedLayouts.length === 0 ? (
              <p className="note">No saved layouts in <code>~/.tinytitan/slot-layouts/</code> yet. Fit one on the first tab.</p>
            ) : (
              <div className="saved-list">
                {savedLayouts.map((item) => (
                  <div key={item.name} className="saved-item">
                    <div className="saved-item-main">
                      <div>
                        <b>{item.name}</b>
                        <span className="note">
                          {' '}· {item.model_id ?? 'any model'} · {item.num_layers} layers · base {item.reference_base}
                          {item.slots.length > 0 && ` (${Math.min(...item.slots)}..${Math.max(...item.slots)})`}
                        </span>
                        {item.notes && <p className="note">{item.notes}</p>}
                      </div>
                      <div className="saved-item-actions">
                        <button type="button" onClick={() => inspect(item.name)}>
                          {inspected?.name === item.name ? 'Hide' : 'Show'}
                        </button>
                        <button type="button" className="primary" onClick={() => onExport(item.name)}>
                          Export Build
                        </button>
                        {confirmDelete === item.name ? (
                          <>
                            <button type="button" className="danger" onClick={() => remove(item.name)}>Confirm delete</button>
                            <button type="button" className="plain" onClick={() => setConfirmDelete(null)}>Cancel</button>
                          </>
                        ) : (
                          <button type="button" className="plain" onClick={() => setConfirmDelete(item.name)}>Delete</button>
                        )}
                      </div>
                    </div>
                    {inspected?.name === item.name && (
                      <div className="saved-slots-grid">
                        {inspected.slots.map((count, i) => (
                          <span key={i}><em>L{i}</em> {count}</span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
