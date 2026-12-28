import { useRef, type ChangeEvent } from 'react'
import type { EngineHudMetrics } from './engineBay.ts'
import { layoutLabel, type LayoutFitRun } from './explore.ts'
import { fixed, percent, whole } from './format.ts'
import { shortModel } from './history.ts'
import { REPLAY_SPEEDS, type ReplaySpeed, type RunReplayFrame } from './runReplay.ts'

interface Props {
  models: string[]
  model: string
  onSelectModel: (model: string) => void
  runs: LayoutFitRun[]
  selectedRunId: string
  onSelectRun: (runId: string) => void
  liveConnected: boolean
  liveModelName?: string
  traceName: string | null
  onLoadTrace: (fileName: string, content: string) => void
  onClearTrace: () => void
  isTrace: boolean
  frameIndex: number
  totalFrames: number
  currentFrame: RunReplayFrame | null
  playing: boolean
  onTogglePlay: () => void
  onStep: (delta: number) => void
  onScrub: (index: number) => void
  speed: ReplaySpeed
  onSpeed: (speed: ReplaySpeed) => void
  hud: EngineHudMetrics
  layoutName: string
  loading: boolean
  error: string | null
}

function formatFrameTime(frame: RunReplayFrame | null, index: number, total: number, isTrace: boolean): string {
  if (!frame) return total > 0 ? `Step ${index + 1} / ${total}` : 'No frames'
  if (frame.label) return `${frame.label} (${index + 1}/${total})`
  if (isTrace) return `Token ${index + 1} / ${total}`
  const stamp = frame.time ? frame.time.replace('T', ' ').slice(0, 19) : null
  const toks = frame.completion_tokens !== null ? ` · ${whole(frame.completion_tokens)} tok` : ''
  return stamp ? `Req ${index + 1}/${total} · ${stamp}${toks}` : `Req ${index + 1}/${total}${toks}`
}

export function RunReplayTransport({
  models,
  model,
  onSelectModel,
  runs,
  selectedRunId,
  onSelectRun,
  liveConnected,
  liveModelName,
  traceName,
  onLoadTrace,
  onClearTrace,
  isTrace,
  frameIndex,
  totalFrames,
  currentFrame,
  playing,
  onTogglePlay,
  onStep,
  onScrub,
  speed,
  onSpeed,
  hud,
  layoutName,
  loading,
  error,
}: Props) {
  const fileRef = useRef<HTMLInputElement | null>(null)
  const canScrub = totalFrames > 0

  const handleFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    const content = await file.text()
    onLoadTrace(file.name, content)
  }

  return (
    <section className="card replay-transport" aria-label="Run Replay Transport">
      <div className="replay-row">
        <div className="replay-source">
          {models.length > 0 && !traceName && (
            <select value={model} onChange={(e) => onSelectModel(e.target.value)} aria-label="Replay model">
              {models.map((name) => <option key={name} value={name}>{shortModel(name)}</option>)}
            </select>
          )}
          {!traceName ? (
            <select value={selectedRunId} onChange={(e) => onSelectRun(e.target.value)} aria-label="Recorded run">
              {runs.length === 0 && <option value="__all__">No recorded runs</option>}
              {liveConnected && <option value="__live__">Live server ({liveModelName})</option>}
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.day ?? 'Run'} · {r.run_id.slice(0, 8)} · {layoutLabel(r.layout)} ({whole(r.replies)})
                </option>
              ))}
              {runs.length > 0 && <option value="__all__">Aggregate (all runs)</option>}
            </select>
          ) : (
            <span className="pill replay-trace-pill">Trace: {traceName}</span>
          )}
          <input
            ref={fileRef}
            type="file"
            accept=".txt,.trace,.log,text/plain"
            style={{ display: 'none' }}
            onChange={handleFile}
          />
          <button type="button" onClick={() => fileRef.current?.click()}
            title="Load a TINYTITAN_ROUTE_TRACE file for slow-motion token-by-token replay">
            Load Trace…
          </button>
          {traceName && (
            <button type="button" onClick={onClearTrace}>Clear</button>
          )}
        </div>

        <div className="replay-controls">
          <button
            type="button"
            disabled={!canScrub || frameIndex <= 0}
            onClick={() => onStep(-1)}
            aria-label={isTrace ? 'Previous token' : 'Previous request'}
            title={isTrace ? 'Step back one token' : 'Step back one request'}
          >
            ‹
          </button>
          <button
            type="button"
            className={playing ? 'primary' : undefined}
            disabled={!canScrub || totalFrames <= 1}
            onClick={onTogglePlay}
            aria-label={playing ? 'Pause replay' : 'Play replay'}
          >
            {playing ? '❚❚ Pause' : '▶ Play'}
          </button>
          <button
            type="button"
            disabled={!canScrub || frameIndex >= totalFrames - 1}
            onClick={() => onStep(1)}
            aria-label={isTrace ? 'Next token' : 'Next request'}
            title={isTrace ? 'Step forward one token' : 'Step forward one request'}
          >
            ›
          </button>
          <input
            type="range"
            className="replay-scrubber"
            min={0}
            max={Math.max(0, totalFrames - 1)}
            value={Math.min(frameIndex, Math.max(0, totalFrames - 1))}
            disabled={!canScrub || totalFrames <= 1}
            onChange={(e) => onScrub(Number(e.target.value))}
            aria-label="Replay timeline scrubber"
          />
          <div className="toggle replay-speed" role="group" aria-label="Replay speed">
            {REPLAY_SPEEDS.map((s) => (
              <button key={s} type="button" aria-pressed={speed === s} onClick={() => onSpeed(s)}>
                {s}×
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="replay-readout" aria-label="Current replay frame telemetry">
        <span className="replay-frame-stamp">
          {loading ? 'Loading run frames…'
            : error ? `Replay unavailable: ${error}`
              : formatFrameTime(currentFrame, frameIndex, totalFrames, isTrace)}
        </span>
        <dl className="replay-metrics">
          <div><dt>tok/s</dt><dd>{hud.tokPerSec === null ? '–' : fixed(hud.tokPerSec, 1)}</dd></div>
          <div><dt>SSD</dt><dd>{hud.ssdMBs === null ? '–' : `${whole(hud.ssdMBs)} MB/s`}</dd></div>
          <div><dt>Hit</dt><dd>{hud.hitPct === null ? '–' : percent(hud.hitPct)}</dd></div>
          <div><dt>Bypass</dt><dd>{hud.bypassPct === null ? '–' : percent(hud.bypassPct)}</dd></div>
          <div>
            <dt>RAM</dt>
            <dd>
              {hud.ramGb === null ? '–'
                : `${fixed(hud.ramGb, 1)}${hud.ramCeilingGb ? `/${fixed(hud.ramCeilingGb, 1)}` : ''} GB`}
            </dd>
          </div>
        </dl>
        <span className="pill replay-layout-pill" title="Active --slot-layout for this replay">
          --slot-layout {layoutLabel(layoutName)}
        </span>
      </div>
    </section>
  )
}
