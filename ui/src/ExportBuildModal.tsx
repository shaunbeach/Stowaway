import { useEffect, useState } from 'react'
import {
  applyPreset, buildCliCommand, configFromRun, exportFilename, exportMimeType, serializeJson, serializeYaml,
  type ExportBuildConfig, type ExportFormat, type ExportPreset,
} from './exportBuild.ts'
import type { LayoutFitRun } from './explore.ts'
import type { SavedLayoutSummary } from './layouts.ts'

const PRESETS: { id: ExportPreset; label: string }[] = [
  { id: 'from-run', label: 'From Run' },
  { id: 'agentic', label: 'Agentic (0.02)' },
  { id: 'daily', label: 'Daily (0.03)' },
  { id: 'precise', label: 'Precise (Off)' },
]

const FORMATS: { id: ExportFormat; label: string }[] = [
  { id: 'cli', label: 'CLI' },
  { id: 'yaml', label: 'YAML' },
  { id: 'json', label: 'JSON' },
]

function downloadFile(name: string, type: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}

async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch {
    // Fallback below when WKWebView denies clipboard API without focus.
  }
  const area = document.createElement('textarea')
  area.value = text
  area.style.position = 'fixed'
  area.style.opacity = '0'
  document.body.appendChild(area)
  area.select()
  const ok = document.execCommand('copy')
  area.remove()
  return ok
}

export function ExportBuildModal({
  model, initialLayout, savedLayouts, run, onClose,
}: {
  model: string
  initialLayout: string
  savedLayouts: SavedLayoutSummary[]
  run: LayoutFitRun | null
  onClose: () => void
}) {
  const [preset, setPreset] = useState<ExportPreset>('from-run')
  const [format, setFormat] = useState<ExportFormat>('yaml')
  const [config, setConfig] = useState<ExportBuildConfig>(() =>
    configFromRun(model, initialLayout, run, 'from-run'))
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const choosePreset = (next: ExportPreset) => {
    setPreset(next)
    setConfig((cur) => applyPreset(cur, next, run))
    setCopied(false)
  }

  const chooseLayout = (layoutName: string) => {
    setConfig((cur) => ({ ...cur, layoutName, profileName: layoutName }))
    setCopied(false)
  }

  const update = <K extends keyof ExportBuildConfig>(key: K, value: ExportBuildConfig[K]) => {
    setConfig((cur) => ({ ...cur, [key]: value }))
    setCopied(false)
  }

  const output = format === 'cli' ? buildCliCommand(config)
    : format === 'yaml' ? serializeYaml(config)
      : serializeJson(config)

  const handleCopy = async () => {
    if (await copyText(output)) {
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    }
  }

  const handleSave = () => {
    downloadFile(exportFilename(config, format), exportMimeType(format), output)
  }

  return (
    <div className="modal-backdrop" role="presentation" onClick={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="modal modal-wide card" role="dialog" aria-modal="true" aria-labelledby="export-modal-title">
        <header className="modal-head">
          <div>
            <h2 id="export-modal-title">Export Build</h2>
            <p className="note">
              Injects <code>--slot-layout {config.layoutName}</code>
              {run ? ` · pre-filled from run ${run.run_id.slice(0, 8)}` : ' · default run flags'}
            </p>
          </div>
          <button type="button" className="plain" onClick={onClose} aria-label="Close">Close</button>
        </header>

        <div className="modal-body">
          <div className="export-bar">
            {savedLayouts.length > 0 && (
              <label className="inline-field">
                <span>Layout</span>
                <select value={config.layoutName} onChange={(e) => chooseLayout(e.target.value)}>
                  {[...new Set([config.layoutName, ...savedLayouts.map((item) => item.name)])].map((name) => (
                    <option key={name} value={name}>{name}</option>
                  ))}
                </select>
              </label>
            )}
            <div className="toggle" role="group" aria-label="Preset">
              {PRESETS.map(({ id, label }) => (
                <button key={id} type="button" aria-pressed={preset === id} onClick={() => choosePreset(id)}>
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="modal-form export-fields">
            <label>
              <span>Profile name</span>
              <input type="text" value={config.profileName} onChange={(e) => update('profileName', e.target.value)} />
            </label>
            <label>
              <span>Model id</span>
              <input type="text" value={config.modelId} onChange={(e) => update('modelId', e.target.value)} />
            </label>
            <label>
              <span>baseUrl</span>
              <input type="text" value={config.baseUrl} onChange={(e) => update('baseUrl', e.target.value)} />
            </label>
            <label>
              <span>contextWindow</span>
              <input type="number" min={1024} step={1024} value={config.contextWindow}
                onChange={(e) => update('contextWindow', Number(e.target.value) || 0)} />
            </label>
            <label>
              <span>maxTokens</span>
              <input type="number" min={256} step={256} value={config.maxTokens}
                onChange={(e) => update('maxTokens', Number(e.target.value) || 0)} />
            </label>
            <label>
              <span>trimTarget</span>
              <input type="number" min={0} max={1} step={0.05} value={config.trimTarget}
                onChange={(e) => update('trimTarget', Number(e.target.value))} />
            </label>
          </div>

          <details className="layer-details">
            <summary>Launch flags (--ram, --thinking, --reasoning-budget…)</summary>
            <div className="modal-form export-fields" style={{ marginTop: 8 }}>
              <label>
                <span>--ram (GB)</span>
                <input type="number" min={1} step={0.1} value={config.ramGb ?? ''}
                  onChange={(e) => update('ramGb', e.target.value === '' ? null : Number(e.target.value))} />
              </label>
              <label>
                <span>--prompt-cache-ram (MiB)</span>
                <input type="number" min={0} step={64} value={config.promptCacheRamMiB ?? ''}
                  onChange={(e) => update('promptCacheRamMiB', e.target.value === '' ? null : Number(e.target.value))} />
              </label>
              <label>
                <span>--thinking</span>
                <select value={config.thinking} onChange={(e) => update('thinking', e.target.value)}>
                  {['high', 'medium', 'low', 'on', 'off'].map((v) => <option key={v} value={v}>{v}</option>)}
                </select>
              </label>
              <label>
                <span>--reasoning-budget</span>
                <input type="number" min={-1} step={1024} value={config.reasoningBudget ?? ''}
                  onChange={(e) => update('reasoningBudget', e.target.value === '' ? null : Number(e.target.value))} />
              </label>
              <label>
                <span>--concurrency</span>
                <input type="number" min={1} max={16} value={config.concurrency}
                  onChange={(e) => update('concurrency', Math.max(1, Number(e.target.value) || 1))} />
              </label>
              <label className="check-field">
                <input type="checkbox" checked={config.noMmproj}
                  onChange={(e) => update('noMmproj', e.target.checked)} />
                <span>--no-mmproj (text only)</span>
              </label>
            </div>
          </details>

          <div className="export-output-head">
            <div className="toggle" role="group" aria-label="Export format">
              {FORMATS.map(({ id, label }) => (
                <button key={id} type="button" aria-pressed={format === id} onClick={() => { setFormat(id); setCopied(false) }}>
                  {label}
                </button>
              ))}
            </div>
            <div className="modal-actions">
              <button type="button" onClick={handleCopy}>{copied ? 'Copied ✓' : 'Copy'}</button>
              <button type="button" className="primary" onClick={handleSave}>Save to File</button>
            </div>
          </div>

          <pre className="export-code"><code>{output}</code></pre>
        </div>
      </div>
    </div>
  )
}
