import { lazy, Suspense, useEffect, useMemo, useReducer, useRef, useState, type ChangeEvent } from 'react'
import { fixed, percent, whole } from './format.ts'
import type { CameraGoal, EngineCanvasDiagnostics } from './EngineBayCanvas.tsx'
import {
  buildEngineBayState, CAMERA_PRESETS, DEFAULT_QWEN4_SLOTS, DEFAULT_UNIFORM_BASE,
  layerCycleStage, OPERATING_PRESET_ORDER, OPERATING_PRESETS, PATH_MODES, PATH_STEPS,
  SHOP_MANUAL,
  type CameraPresetId, type CutawayState, type EngineSelection,
  type GuidedPathId, type LayoutComparison, type OperatingPreset, type PartId, type PathMode,
} from './engineBay.ts'
import {
  attachVisibilityAutoKill, AUTO_OFF_OPTIONS, createInitialIgnitionState,
  engineIgnitionReducer, formatCountdown, parkedBannerMessage, shouldMountWebGL,
  type AutoOffPreset,
} from './engineBayLifecycle.ts'
import { buildLiveEngineBayState, extractLiveSnapshot } from './engineBayLive.ts'
import { engineContextGuard, type TeardownReport } from './engineBayTeardown.ts'
import { askLayoutFit, layoutLabel } from './explore.ts'
import { shortModel } from './history.ts'
import { listSavedLayouts } from './layouts.ts'
import type { MacReadings } from './mac.ts'
import { hasHistory } from './place.ts'
import {
  askRunReplay, parseRouteTraceToReplay, replayFrameToEngineBayState,
  type ReplaySpeed, type RunReplayResponse,
} from './runReplay.ts'
import { RunReplayTransport } from './RunReplayTransport.tsx'
import { ShopManualDrawer } from './ShopManualDrawer.tsx'
import { SyncedLayerMap } from './SyncedLayerMap.tsx'
import type { Feed } from './telemetry.ts'
import { askSetups, modelsOf } from './trends.ts'
import { useAnswer } from './useAnswer.ts'
import type { Connection } from './useTelemetry.ts'

const EngineBayCanvas = lazy(() =>
  import('./EngineBayCanvas.tsx').then((mod) => ({ default: mod.EngineBayCanvas })))

type EngineViewMode = '3d' | 'split' | 'map'

const isGuided = (mode: PathMode): mode is GuidedPathId =>
  mode === 'context' || mode === 'experts' || mode === 'hotrod'

const LIVE_STATE_LABEL: Record<string, string> = {
  decoding: 'Generating',
  prefill: 'Reading prompt',
  idle: 'Idle',
  unloaded: 'Model unloaded',
  offline: 'Offline',
}

export function EngineBayPage({
  shown, news, feed, connection, mac,
}: {
  shown: boolean
  news: number
  feed: Feed
  connection: Connection
  mac: MacReadings | null
}) {
  // Cold default: Engine Off (parked) — ZERO WebGL allocated until explicit ignition.
  const [ignition, dispatch] = useReducer(engineIgnitionReducer, undefined, () => createInitialIgnitionState())
  const { power, replayPickerOpen, autoOffSec, autoOffDeadlineMs, remainingMs, parkedReason } = ignition

  const [viewMode, setViewMode] = useState<EngineViewMode>('3d')
  const [showUniformDiff, setShowUniformDiff] = useState(true)
  const [pathMode, setPathMode] = useState<PathMode>('explore')
  const [pathStepIndex, setPathStepIndex] = useState(0)
  const [preset, setPreset] = useState<OperatingPreset>('hotrod_bypass')
  const [comparison, setComparison] = useState<LayoutComparison>('active')
  const [pullApart, setPullApart] = useState(0)
  const [speedScale, setSpeedScale] = useState(1.0)
  const [xray, setXray] = useState(false)
  const [cutaway, setCutaway] = useState<CutawayState>({ topOff: false, frontOff: false, sideOff: false, slice: 0 })
  const [scrubLayer, setScrubLayer] = useState(0)
  const [scrubPlaying, setScrubPlaying] = useState(false)
  const [hiddenParts, setHiddenParts] = useState<Partial<Record<PartId, boolean>>>({})
  const [cameraGoal, setCameraGoal] = useState<CameraGoal | null>(null)
  const [activeCamId, setActiveCamId] = useState<CameraPresetId>('three_quarter')
  const [selection, setSelection] = useState<EngineSelection | null>({ kind: 'subsystem', id: 'engine_block' })
  const [hovered, setHovered] = useState<EngineSelection | null>(null)
  const [inspectChoice, setInspectChoice] = useState<string>('qwen4-sensitivity')
  const [chosenModel, setChosenModel] = useState('')
  const [chosenRun, setChosenRun] = useState<string>('')

  // Run Replay transport state
  const [replayFrameIndex, setReplayFrameIndex] = useState(0)
  const [replayPlaying, setReplayPlaying] = useState(false)
  const [replaySpeed, setReplaySpeed] = useState<ReplaySpeed>(1)
  const [traceReplay, setTraceReplay] = useState<RunReplayResponse | null>(null)
  const [traceName, setTraceName] = useState<string | null>(null)
  const [traceError, setTraceError] = useState<string | null>(null)

  // Diagnostics state (collapsible, zero overhead when closed)
  const [diagOpen, setDiagOpen] = useState(false)
  const [canvasDiag, setCanvasDiag] = useState<EngineCanvasDiagnostics | null>(null)
  const [lastTeardown, setLastTeardown] = useState<TeardownReport | null>(null)

  const parkedTraceInputRef = useRef<HTMLInputElement | null>(null)
  const powerRef = useRef(power)
  powerRef.current = power

  // ------------------------------------------------------------------
  // Auto-kill #1: Tab switch (leaving Engine Bay tears down immediately)
  // ------------------------------------------------------------------
  useEffect(() => {
    if (!shown && powerRef.current !== 'off') {
      dispatch({ type: 'STOP_ENGINE', reason: 'tab_switch' })
      setReplayPlaying(false)
      setScrubPlaying(false)
      setCanvasDiag(null)
    }
  }, [shown])

  // ------------------------------------------------------------------
  // Auto-kill #2: Window hidden / minimized / occluded (browser + AppKit)
  // ------------------------------------------------------------------
  useEffect(() => {
    if (power === 'off') return
    return attachVisibilityAutoKill(document, window, () => {
      if (powerRef.current !== 'off') {
        dispatch({ type: 'STOP_ENGINE', reason: 'window_hidden' })
        setReplayPlaying(false)
        setScrubPlaying(false)
        setCanvasDiag(null)
      }
    })
  }, [power])

  // ------------------------------------------------------------------
  // Auto-kill #3: Live mode auto-off session countdown timer (default 3m)
  // ------------------------------------------------------------------
  useEffect(() => {
    if (power !== 'live' || autoOffDeadlineMs === null) return
    dispatch({ type: 'TICK_TIMER', nowMs: Date.now() })
    const timer = window.setInterval(() => {
      dispatch({ type: 'TICK_TIMER', nowMs: Date.now() })
    }, 250)
    return () => window.clearInterval(timer)
  }, [power, autoOffDeadlineMs])

  // Clear live diagnostics when returning to Engine Off.
  useEffect(() => {
    if (power === 'off') setCanvasDiag(null)
  }, [power])

  // Single latest SSE tick snapshot (zero growing history array).
  const latestTick = feed.ticks.at(-1) ?? null
  const liveSnapshot = useMemo(
    () => extractLiveSnapshot(feed.init, latestTick, connection, mac),
    [feed.init, latestTick, connection, mac],
  )

  const needHistoryRuns = shown && hasHistory && (power === 'replay' || replayPickerOpen)

  const { answer: savedList } = useAnswer(
    shown && hasHistory && (power === 'inspect' || power === 'off')
      ? (signal) => listSavedLayouts(signal)
      : null,
    String(news),
  )
  const savedLayouts = savedList ?? []

  const { answer: setupList } = useAnswer(
    needHistoryRuns ? askSetups : null,
    String(news),
  )
  const models = modelsOf(setupList?.setups.filter(({ kind }) => kind === 'set') ?? [])
  const model = models.includes(chosenModel) ? chosenModel : models[0] ?? ''

  const { answer: fitAnswer } = useAnswer(
    needHistoryRuns && model
      ? (signal) => askLayoutFit(model, '', '', chosenRun === '__all__' ? '' : chosenRun, signal)
      : null,
    JSON.stringify([model, chosenRun === '__all__' ? '' : chosenRun, news]),
  )

  const runs = fitAnswer?.runs ?? []
  const effectiveRunId = useMemo(() => {
    if (chosenRun === '__all__') return chosenRun
    if (chosenRun && runs.some((r) => r.run_id === chosenRun)) return chosenRun
    return runs[0]?.run_id ?? '__all__'
  }, [chosenRun, runs])

  const shouldLoadRunReplay = shown
    && hasHistory
    && power === 'replay'
    && !traceReplay
    && effectiveRunId !== ''
    && effectiveRunId !== '__all__'

  const {
    answer: runReplayData,
    error: replayProblem,
  } = useAnswer(
    shouldLoadRunReplay ? (signal) => askRunReplay(effectiveRunId, 200, signal) : null,
    JSON.stringify([effectiveRunId, news]),
  )
  const replayLoading = shouldLoadRunReplay && runReplayData === null && replayProblem === null

  const activeReplay: RunReplayResponse | null = power === 'replay'
    ? (traceReplay ?? (shouldLoadRunReplay ? runReplayData : null))
    : null

  const totalFrames = activeReplay?.frames.length ?? 0
  const clampedFrameIndex = totalFrames > 0
    ? Math.max(0, Math.min(replayFrameIndex, totalFrames - 1))
    : 0
  const currentFrame = activeReplay?.frames[clampedFrameIndex] ?? null

  // Reset playhead when switching runs or loading/clearing a route trace.
  useEffect(() => {
    setReplayFrameIndex(0)
    setReplayPlaying(false)
  }, [effectiveRunId, traceName, power])

  // Playback clock for Run Replay (pauses automatically when parked or hidden).
  useEffect(() => {
    if (!shown || power !== 'replay' || !replayPlaying || totalFrames <= 1) return
    const baseMs = activeReplay?.source === 'trace' ? 280 : 900
    const intervalMs = Math.max(70, Math.round(baseMs / replaySpeed))
    const timer = window.setInterval(() => {
      setReplayFrameIndex((cur) => (cur >= totalFrames - 1 ? 0 : cur + 1))
    }, intervalMs)
    return () => window.clearInterval(timer)
  }, [shown, power, replayPlaying, totalFrames, replaySpeed, activeReplay?.source])

  const activeEntry = fitAnswer?.layouts[0] ?? null
  const uniformEntry = fitAnswer?.layouts.find((item) => item.layout === 'uniform') ?? null
  const selectedRunObj = effectiveRunId !== '__all__'
    ? runs.find((r) => r.run_id === effectiveRunId) ?? null
    : runs[0] ?? null

  const inspectSaved = savedLayouts.find((item) => item.name === inspectChoice) ?? null

  const state = useMemo(() => {
    if (power === 'live') {
      return buildLiveEngineBayState(liveSnapshot, comparison)
    }
    if (power === 'replay') {
      if (activeReplay && activeReplay.frames.length > 0) {
        return replayFrameToEngineBayState(activeReplay, clampedFrameIndex, comparison)
      }
      return buildEngineBayState({
        mode: 'telemetry',
        comparison,
        preset,
        telemetry: model && activeEntry
          ? {
              modelId: model,
              layoutName: activeEntry.layout,
              scope: activeEntry.decode ?? activeEntry.all,
              uniformScope: uniformEntry ? (uniformEntry.decode ?? uniformEntry.all) : null,
              run: selectedRunObj,
            }
          : null,
      })
    }
    // Parked ('off') or Inspect: Shop Manual always gets accurate model/layout context.
    if (power === 'off' && liveSnapshot.connected) {
      return buildLiveEngineBayState(liveSnapshot, comparison)
    }
    return buildEngineBayState({
      mode: 'inspect',
      comparison,
      preset,
      savedLayout: inspectSaved,
      inspectBuiltin: inspectChoice === 'uniform' ? 'uniform' : 'qwen4-sensitivity',
    })
  }, [
    power, liveSnapshot, activeReplay, clampedFrameIndex, comparison, preset,
    inspectSaved, inspectChoice, model, activeEntry, uniformEntry, selectedRunObj,
  ])

  const numLayers = state.cylinders.length

  // Auto-advance Layer-Cycle Scrubber when playing in `Inside` mode.
  useEffect(() => {
    if (!shown || power === 'off' || viewMode === 'map' || pathMode !== 'inside' || !scrubPlaying) return
    const ms = Math.max(180, Math.round(550 / Math.max(0.25, speedScale)))
    const timer = window.setInterval(() => {
      setScrubLayer((cur) => (cur + 1) % Math.max(1, numLayers))
    }, ms)
    return () => window.clearInterval(timer)
  }, [shown, power, viewMode, pathMode, scrubPlaying, speedScale, numLayers])

  useEffect(() => {
    if (pathMode === 'inside') {
      setSelection({ kind: 'layer', layer: Math.min(scrubLayer, Math.max(0, numLayers - 1)) })
    }
  }, [pathMode, scrubLayer, numLayers])

  const flyCamera = (pos: [number, number, number], target: [number, number, number]) => {
    setCameraGoal((prev) => ({ pos, target, nonce: (prev?.nonce ?? 0) + 1 }))
  }

  const chooseCameraPreset = (id: CameraPresetId) => {
    const cam = CAMERA_PRESETS.find((c) => c.id === id)
    if (!cam) return
    setActiveCamId(id)
    flyCamera(cam.pos, cam.target)
  }

  const choosePathMode = (next: PathMode) => {
    setPathMode(next)
    setScrubPlaying(false)
    if (viewMode === 'map') setViewMode('split')
    if (isGuided(next)) {
      setPathStepIndex(0)
      const first = PATH_STEPS[next][0]
      if (first) flyCamera(first.cameraPos, first.cameraTarget)
    } else if (next === 'inside') {
      setCutaway((c) => ({ ...c, topOff: true }))
      flyCamera([0.8, 7.6, 11.4], [0, 0.8, 0])
      setSelection({ kind: 'layer', layer: scrubLayer })
    } else {
      chooseCameraPreset('three_quarter')
    }
  }

  const jumpToStep = (idx: number) => {
    if (!isGuided(pathMode)) return
    const steps = PATH_STEPS[pathMode]
    const clamped = ((idx % steps.length) + steps.length) % steps.length
    setPathStepIndex(clamped)
    const step = steps[clamped]
    if (step) flyCamera(step.cameraPos, step.cameraTarget)
  }

  const handleLoadTrace = (fileName: string, content: string, startReplay = false) => {
    const slots = state.cylinders.length > 0
      ? state.cylinders.map((c) => c.activeSlots)
      : [...DEFAULT_QWEN4_SLOTS]
    const parsed = parseRouteTraceToReplay(content, {
      fileName,
      layoutName: state.layoutName || 'qwen4-sensitivity',
      slotsPerLayer: slots,
      uniformBase: state.uniformBase || DEFAULT_UNIFORM_BASE,
      modelName: state.modelName,
      hotrodBudget: state.hotrod.budget ?? 0.02,
      ramTargetGb: state.flywheel.ramTargetGb ?? 11.2,
    })
    if (parsed.frames.length === 0) {
      setTraceError('No valid `<position> <layer> <e0> ...` rows found in trace file.')
      return
    }
    setTraceError(null)
    setTraceReplay(parsed)
    setTraceName(fileName)
    setReplayFrameIndex(0)
    setReplayPlaying(false)
    if (startReplay) {
      setViewMode('3d')
      dispatch({ type: 'START_REPLAY' })
    }
  }

  const handleParkedTraceFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    const content = await file.text()
    handleLoadTrace(file.name, content, true)
  }

  const handleClearTrace = () => {
    setTraceReplay(null)
    setTraceName(null)
    setTraceError(null)
    setReplayFrameIndex(0)
    setReplayPlaying(false)
  }

  const handleSelectLayer = (layer: number) => {
    if (isGuided(pathMode)) setPathMode('explore')
    setSelection({ kind: 'layer', layer })
    if (pathMode === 'inside') setScrubLayer(layer)
  }

  const startLive = () => {
    setViewMode((prev) => (prev === 'map' ? '3d' : prev))
    dispatch({ type: 'START_LIVE', nowMs: Date.now() })
  }

  const startReplayWithRun = (runId: string) => {
    setTraceReplay(null)
    setTraceName(null)
    setTraceError(null)
    setChosenRun(runId)
    setViewMode((prev) => (prev === 'map' ? '3d' : prev))
    dispatch({ type: 'START_REPLAY' })
  }

  const startInspect = () => {
    setViewMode((prev) => (prev === 'map' ? '3d' : prev))
    dispatch({ type: 'START_INSPECT' })
  }

  const stopEngine = () => {
    setReplayPlaying(false)
    setScrubPlaying(false)
    dispatch({ type: 'STOP_ENGINE', reason: 'manual_stop' })
  }

  const setAutoOff = (presetSec: AutoOffPreset) => {
    dispatch({ type: 'SET_AUTO_OFF', preset: presetSec, nowMs: Date.now() })
  }

  const extendAutoOff = () => {
    dispatch({ type: 'EXTEND_AUTO_OFF', nowMs: Date.now() })
  }

  const activeSteps = isGuided(pathMode) ? PATH_STEPS[pathMode] : null
  const activeStep = activeSteps ? (activeSteps[pathStepIndex] ?? activeSteps[0] ?? null) : null
  const activeCycle = layerCycleStage(scrubLayer, numLayers)
  const scrubCylinder = state.cylinders[activeCycle.layer] ?? null
  const selectedLayer = selection?.kind === 'layer' ? selection.layer : null
  const mountWebGL = shouldMountWebGL(shown, power, viewMode)
  const banner = parkedBannerMessage(parkedReason)

  const hoverSummary = useMemo(() => {
    if (!hovered) return null
    if (hovered.kind === 'subsystem') return `${SHOP_MANUAL[hovered.id].title} · ${SHOP_MANUAL[hovered.id].subtitle}`
    const cyl = state.cylinders[hovered.layer]
    if (!cyl) return null
    const miss = cyl.missRate === null ? '' : ` · ${percent(cyl.missRate)} miss`
    return `Cylinder L${cyl.layer} (${cyl.layerType}) · ${cyl.displaySlots} slots${miss}`
  }, [hovered, state.cylinders])

  if (!shown) return null

  // =========================================================================
  // COLD DEFAULT: ENGINE OFF (PARKED) — ZERO WebGL, ZERO <canvas>
  // =========================================================================
  if (power === 'off') {
    const connLabel = connection === 'connected'
      ? 'Connected'
      : connection === 'reconnecting'
        ? 'Looking for server…'
        : 'Disconnected'
    const stateLabel = LIVE_STATE_LABEL[liveSnapshot.engineState] ?? 'Idle'

    return (
      <div className="engine-bay-shell">
        <header className="page-head engine-bay-head">
          <div className="engine-title-row">
            <h1>Engine Bay</h1>
            <span className="pill engine-off-pill" role="status">Engine Off · 0 WebGL</span>
          </div>
          <div className="engine-toolbar">
            <span className="note">Auto-off (Live):</span>
            <div className="toggle" role="group" aria-label="Live auto-off timer">
              {AUTO_OFF_OPTIONS.map(({ label, seconds }) => (
                <button
                  key={label}
                  type="button"
                  aria-pressed={autoOffSec === seconds}
                  onClick={() => setAutoOff(seconds)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </header>

        {banner && (
          <div
            className={`engine-parked-banner ${parkedReason === 'auto_off_timer' ? 'notice' : 'card'}`}
            role="status"
          >
            <span>{banner}</span>
            <button type="button" className="plain" aria-label="Dismiss notice"
              onClick={() => dispatch({ type: 'DISMISS_BANNER' })}>
              Dismiss
            </button>
          </div>
        )}

        <div className="engine-bay-main">
          <section className="card engine-parked-deck" aria-label="Engine Bay Ignition Control Deck">
            <div className="parked-status-card">
              <div className="parked-status-head">
                <span className={`link ${connection}`} aria-hidden="true">
                  {connection === 'connected' ? '●' : connection === 'reconnecting' ? '◐' : '○'}
                </span>
                <b>{connLabel}</b>
                <span className={`state ${liveSnapshot.engineState === 'decoding' || liveSnapshot.engineState === 'prefill' ? liveSnapshot.engineState : ''}`}>
                  {stateLabel}
                </span>
                {liveSnapshot.hotrodBudget !== null && (
                  <span className="badge">HotRod {liveSnapshot.hotrodBudget}</span>
                )}
              </div>
              <dl className="parked-telemetry-grid">
                <div>
                  <dt>Loaded model</dt>
                  <dd title={liveSnapshot.modelName}>
                    {liveSnapshot.connected ? shortModel(liveSnapshot.modelName) : 'No server connected'}
                  </dd>
                </div>
                <div>
                  <dt>Speed</dt>
                  <dd>
                    {liveSnapshot.connected && liveSnapshot.engineState === 'decoding'
                      ? `${fixed(liveSnapshot.tokPerSec, 1)} tok/s`
                      : liveSnapshot.connected && liveSnapshot.engineState === 'prefill'
                        ? `${whole(liveSnapshot.promptTokPerSec)} prompt tok/s`
                        : 'Idle'}
                  </dd>
                </div>
                <div>
                  <dt>SSD read</dt>
                  <dd>{liveSnapshot.connected ? `${whole(liveSnapshot.ssdTotalMiBs)} MiB/s` : '–'}</dd>
                </div>
                <div>
                  <dt>Memory</dt>
                  <dd>
                    {liveSnapshot.footprintGb !== null
                      ? `${fixed(liveSnapshot.footprintGb, 1)}${liveSnapshot.ramCeilingGb ? ` / ${fixed(liveSnapshot.ramCeilingGb, 1)}` : ''} GB`
                      : '–'}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="parked-ignition-copy">
              <h2>Engine Parked</h2>
              <p className="note">
                3D WebGL stays completely unloaded until you ignite the engine — zero GPU or framebuffer memory is used while parked.
                Leaving this tab, minimizing or hiding the window, or letting the Live timer expire tears down WebGL automatically.
              </p>
            </div>

            <div className="parked-ignition-actions">
              <button type="button" className="primary ignition-btn" onClick={startLive}>
                Start Live Engine
              </button>
              <button
                type="button"
                className={`ignition-btn ${replayPickerOpen ? 'chosen' : ''}`}
                aria-expanded={replayPickerOpen}
                onClick={() => dispatch({ type: replayPickerOpen ? 'CLOSE_REPLAY_PICKER' : 'OPEN_REPLAY_PICKER' })}
              >
                Replay Run
              </button>
              <button type="button" className="ignition-btn" onClick={startInspect}>
                Inspect
              </button>
            </div>

            {replayPickerOpen && (
              <div className="parked-replay-picker" role="region" aria-label="Choose a run to replay">
                <div className="parked-replay-head">
                  <div>
                    <h3>Choose a recorded run or route trace</h3>
                    <p className="note">3D Replay starts only after you select a run or trace file.</p>
                  </div>
                  <div className="parked-replay-head-actions">
                    <input
                      ref={parkedTraceInputRef}
                      type="file"
                      accept=".txt,.trace,.log,text/plain"
                      style={{ display: 'none' }}
                      onChange={handleParkedTraceFile}
                    />
                    <button type="button" onClick={() => parkedTraceInputRef.current?.click()}>
                      Load Trace…
                    </button>
                    <button type="button" className="plain" onClick={() => dispatch({ type: 'CLOSE_REPLAY_PICKER' })}>
                      Cancel
                    </button>
                  </div>
                </div>

                {traceError && <p className="problem">{traceError}</p>}

                {!hasHistory ? (
                  <p className="note">Recorded run history is available inside Stowaway.app. You can still load a local route trace file above.</p>
                ) : (
                  <>
                    {models.length > 0 && (
                      <div className="parked-replay-filter">
                        <label>
                          <span>Model</span>
                          <select value={model} onChange={(e) => { setChosenModel(e.target.value); setChosenRun('') }}>
                            {models.map((name) => <option key={name} value={name}>{shortModel(name)}</option>)}
                          </select>
                        </label>
                      </div>
                    )}
                    {runs.length === 0 ? (
                      <p className="note">
                        {setupList === null || (model && fitAnswer === null)
                          ? 'Loading recorded runs…'
                          : 'No recorded runs found for this model yet.'}
                      </p>
                    ) : (
                      <ul className="parked-run-list">
                        {runs.slice(0, 12).map((r) => (
                          <li key={r.run_id}>
                            <button type="button" className="parked-run-row" onClick={() => startReplayWithRun(r.run_id)}>
                              <div>
                                <b>{r.day ?? 'Run'} · {r.run_id.slice(0, 8)}</b>
                                <span>{layoutLabel(r.layout)} · {whole(r.replies)} replies{r.hotrod ? ` · HotRod ${r.hotrod_budget ?? 'on'}` : ''}</span>
                              </div>
                              <span className="pill">Replay ›</span>
                            </button>
                          </li>
                        ))}
                      </ul>
                    )}
                  </>
                )}
              </div>
            )}

            <details className="engine-diag-details" open={diagOpen} onToggle={(e) => setDiagOpen(e.currentTarget.open)}>
              <summary>WebGL Diagnostics · {engineContextGuard.activeCount} active context</summary>
              <div className="engine-diag-body">
                <span>Active WebGL contexts: <b>{engineContextGuard.activeCount}</b></span>
                {lastTeardown ? (
                  <span>
                    Last teardown: <b>{lastTeardown.memoryAfterSceneDispose?.geometries ?? 0}</b> geom ·{' '}
                    <b>{lastTeardown.memoryAfterSceneDispose?.textures ?? 0}</b> tex remaining
                    {' '}(disposed {lastTeardown.disposedGeometries}g / {lastTeardown.disposedMaterials}m / {lastTeardown.disposedTextures}t,
                    contextLost: {String(lastTeardown.contextLossForced)})
                  </span>
                ) : (
                  <span>No WebGL context has been created in this session.</span>
                )}
              </div>
            </details>
          </section>

          <ShopManualDrawer
            state={state}
            selection={selection}
            activeStep={null}
            hiddenParts={hiddenParts}
            onSelect={setSelection}
            onClose={() => setSelection(null)}
            onTogglePart={(id) => setHiddenParts((prev) => ({ ...prev, [id]: !prev[id] }))}
            onShowAllParts={() => setHiddenParts({})}
          />
        </div>
      </div>
    )
  }

  // =========================================================================
  // RUNNING STATE: LIVE | REPLAY | INSPECT
  // =========================================================================
  const isLive = power === 'live'
  const isReplay = power === 'replay'
  const isInspect = power === 'inspect'

  return (
    <div className="engine-bay-shell">
      <header className="page-head engine-bay-head">
        <div className="engine-title-row">
          <h1>Engine Bay</h1>
          <div className="toggle path-tabs" role="tablist" aria-label="Cutaway path modes">
            {PATH_MODES.map(({ id, label }) => (
              <button key={id} type="button" role="tab" aria-selected={pathMode === id}
                aria-pressed={pathMode === id} onClick={() => choosePathMode(id)}>
                {label}
              </button>
            ))}
          </div>
        </div>
        <div className="engine-toolbar">
          {isLive && (
            <div className="engine-live-controls" aria-label="Live ignition timer">
              <span className="engine-live-pill" role="status">
                <i className="live-dot" aria-hidden="true" />
                {remainingMs !== null ? `LIVE · ${formatCountdown(remainingMs)}` : 'LIVE · Manual'}
              </span>
              {remainingMs !== null && (
                <button type="button" className="engine-extend-btn" onClick={extendAutoOff}
                  title="Extend auto-off timer by 2 minutes">
                  +2m
                </button>
              )}
            </div>
          )}

          <button type="button" className="danger engine-stop-btn" onClick={stopEngine}>
            Stop Engine
          </button>

          <div className="toggle" role="group" aria-label="Engine Bay view">
            <button type="button" aria-pressed={viewMode === '3d'} onClick={() => setViewMode('3d')}>3D</button>
            <button type="button" aria-pressed={viewMode === 'split'} onClick={() => setViewMode('split')}>Split</button>
            <button type="button" aria-pressed={viewMode === 'map'} onClick={() => setViewMode('map')}>Layer Map</button>
          </div>

          <div className="toggle" role="group" aria-label="Slot layout comparison">
            <button type="button" aria-pressed={comparison === 'active'} onClick={() => setComparison('active')}>
              Active layout
            </button>
            <button type="button" aria-pressed={comparison === 'uniform'} onClick={() => setComparison('uniform')}>
              Uniform
            </button>
          </div>

          {viewMode !== 'map' && (
            <button type="button" aria-pressed={xray} className={xray ? 'primary' : undefined}
              onClick={() => setXray((v) => !v)}>
              {xray ? 'Solid' : 'X-Ray'}
            </button>
          )}
        </div>
      </header>

      <div className="engine-controls-ribbon">
        {isLive ? (
          <div className="engine-control-group">
            <span className="note">
              {liveSnapshot.connected
                ? `${shortModel(liveSnapshot.modelName)} · ${LIVE_STATE_LABEL[liveSnapshot.engineState] ?? liveSnapshot.engineState} · 1× low-power (~15 fps)`
                : 'Server disconnected — idling smoothly until connected (1× low-power)'}
            </span>
            <div className="toggle" role="group" aria-label="Live auto-off timer">
              {AUTO_OFF_OPTIONS.map(({ label, seconds }) => (
                <button
                  key={label}
                  type="button"
                  aria-pressed={autoOffSec === seconds}
                  onClick={() => setAutoOff(seconds)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        ) : isInspect ? (
          <div className="engine-control-group">
            <select value={inspectChoice} onChange={(e) => setInspectChoice(e.target.value)} aria-label="Inspect layout">
              <option value="qwen4-sensitivity">Qwen4 (qwen4-sensitivity)</option>
              <option value="uniform">Qwen4 uniform (96)</option>
              {savedLayouts.map((item) => (
                <option key={item.name} value={item.name}>Saved: {item.name} ({item.num_layers}L)</option>
              ))}
            </select>
            <div className="toggle" role="group" aria-label="Operating-state preset">
              {OPERATING_PRESET_ORDER.map((id) => (
                <button key={id} type="button" aria-pressed={preset === id}
                  title={OPERATING_PRESETS[id].summary} onClick={() => setPreset(id)}>
                  {OPERATING_PRESETS[id].label}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="engine-control-group">
            <span className="note">
              {activeReplay
                ? `Synced replay locked across 3D cutaway & Layer Map (${whole(totalFrames)} ${activeReplay.source === 'trace' ? 'tokens' : 'requests'})`
                : 'Pick a recorded run or load a route trace in the replay bar below.'}
            </span>
          </div>
        )}

        {viewMode !== 'map' && (
          <>
            <div className="engine-control-group engine-sliders">
              <label className="slider-control">
                <span>Pull apart <b>{Math.round(pullApart * 100)}%</b></span>
                <input type="range" min={0} max={100} value={Math.round(pullApart * 100)}
                  onChange={(e) => setPullApart(Number(e.target.value) / 100)} />
              </label>
              <label className="slider-control">
                <span>Speed <b>{fixed(speedScale, 1)}×</b></span>
                <input type="range" min={20} max={250} step={10} value={Math.round(speedScale * 100)}
                  onChange={(e) => setSpeedScale(Number(e.target.value) / 100)} />
              </label>
            </div>

            <div className="toggle cam-presets" role="group" aria-label="Camera angles">
              {CAMERA_PRESETS.map(({ id, label }) => (
                <button key={id} type="button" aria-pressed={activeCamId === id}
                  onClick={() => chooseCameraPreset(id)}>
                  {label}
                </button>
              ))}
            </div>
          </>
        )}
      </div>

      {viewMode !== 'map' && pathMode === 'inside' && (
        <div className="engine-inside-bar">
          <div className="toggle" role="group" aria-label="Housing cutaways">
            <button type="button" aria-pressed={cutaway.topOff}
              onClick={() => setCutaway((c) => ({ ...c, topOff: !c.topOff }))}>Top off</button>
            <button type="button" aria-pressed={cutaway.frontOff}
              onClick={() => setCutaway((c) => ({ ...c, frontOff: !c.frontOff }))}>Front off</button>
            <button type="button" aria-pressed={cutaway.sideOff}
              onClick={() => setCutaway((c) => ({ ...c, sideOff: !c.sideOff }))}>Side off</button>
          </div>
          <label className="slider-control slice-slider">
            <span>Slice <b>{cutaway.slice === 0 ? 'Off' : `${cutaway.slice}%`}</b></span>
            <input type="range" min={0} max={100} value={cutaway.slice}
              onChange={(e) => setCutaway((c) => ({ ...c, slice: Number(e.target.value) }))} />
          </label>
          <span className="note">Section plane cuts cleanly across the {numLayers}-layer block to reveal internal slot bores.</span>
        </div>
      )}

      <div className={`engine-bay-main view-${viewMode}`}>
        {viewMode !== 'map' && (
          <div className="card engine-stage">
            {mountWebGL && (
              <Suspense fallback={<div className="engine-loading">Starting 3D Engine Bay…</div>}>
                <EngineBayCanvas
                  shown={mountWebGL}
                  state={state}
                  lowFootprint={isLive}
                  liveSnapshot={isLive ? liveSnapshot : null}
                  animationPaused={isReplay && !replayPlaying && Boolean(activeReplay)}
                  pathMode={pathMode}
                  pathStepIndex={pathStepIndex}
                  pullApart={pullApart}
                  speedScale={speedScale}
                  xray={xray}
                  cutaway={cutaway}
                  scrubLayer={scrubLayer}
                  hiddenParts={hiddenParts}
                  selection={selection}
                  cameraGoal={cameraGoal}
                  diagnosticsEnabled={diagOpen}
                  onDiagnostics={setCanvasDiag}
                  onTeardown={setLastTeardown}
                  onSelect={(sel) => {
                    setSelection(sel)
                    if (sel?.kind === 'layer' && pathMode === 'inside') setScrubLayer(sel.layer)
                  }}
                  onHover={setHovered}
                  onSelectStep={jumpToStep}
                />
              </Suspense>
            )}

            <div className="engine-hud-top">
              <div className="engine-hud-metrics" aria-label="Live engine metrics">
                <div><dt>tok/s</dt><dd>{state.hud.tokPerSec === null ? '–' : fixed(state.hud.tokPerSec, 1)}</dd></div>
                <div><dt>SSD</dt><dd>{state.hud.ssdMBs === null ? '–' : `${whole(state.hud.ssdMBs)} MiB/s`}</dd></div>
                <div><dt>Hit</dt><dd>{state.hud.hitPct === null ? '–' : percent(state.hud.hitPct)}</dd></div>
                <div>
                  <dt>{isLive ? 'Stand-ins/tok' : 'Bypass'}</dt>
                  <dd>
                    {isLive
                      ? (state.hotrod.standinsPerTok === null || state.hotrod.standinsPerTok === undefined
                          ? '–'
                          : fixed(state.hotrod.standinsPerTok, 1))
                      : (state.hud.bypassPct === null ? '–' : percent(state.hud.bypassPct))}
                  </dd>
                </div>
                <div>
                  <dt>RAM</dt>
                  <dd>
                    {state.hud.ramGb === null ? '–'
                      : `${fixed(state.hud.ramGb, 1)}${state.hud.ramCeilingGb ? `/${fixed(state.hud.ramCeilingGb, 1)}` : ''} GB`}
                  </dd>
                </div>
              </div>

              <div className="engine-hud-tags">
                <span className="pill">{layoutLabel(state.layoutName)}</span>
                <span className="pill">{state.sourceLabel}</span>
              </div>
            </div>

            {hoverSummary && <div className="engine-hover-tip">{hoverSummary}</div>}

            {activeSteps && activeStep && (
              <div className="engine-stepper" role="region" aria-label="Path step-through">
                <button type="button" onClick={() => jumpToStep(pathStepIndex - 1)} aria-label="Previous step">‹ Prev</button>
                <div className="stepper-center">
                  <span className="stepper-kicker">Follow the path in {activeSteps.length} steps</span>
                  <b>{activeStep.step} / {activeSteps.length} · {activeStep.shortLabel}</b>
                </div>
                <button type="button" className="primary" onClick={() => jumpToStep(pathStepIndex + 1)} aria-label="Next step">
                  Next ›
                </button>
              </div>
            )}

            {pathMode === 'inside' && (
              <div className="engine-scrubber" role="region" aria-label="Layer-cycle scrubber">
                <div className="scrubber-top">
                  <button type="button" className={scrubPlaying ? 'primary' : undefined}
                    onClick={() => setScrubPlaying((p) => !p)}>
                    {scrubPlaying ? '❚❚ Pause' : '▶ Play'}
                  </button>
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, numLayers - 1)}
                    value={activeCycle.layer}
                    onChange={(e) => { setScrubPlaying(false); setScrubLayer(Number(e.target.value)) }}
                    aria-label="Layer index"
                  />
                  <span className="scrubber-readout">
                    <b>{activeCycle.label}</b>
                    {scrubCylinder && ` · ${scrubCylinder.displaySlots} slots`}
                    {scrubCylinder?.missRate !== null && scrubCylinder ? ` · ${percent(scrubCylinder.missRate)} miss` : ''}
                  </span>
                </div>
                <div className="cycle-strip" aria-label="4-stage repeating layer cycle">
                  {[0, 1, 2, 3].map((stageIdx) => {
                    const stageLayer = activeCycle.cycleIndex * 4 + stageIdx
                    const isCurrent = activeCycle.stageIndex === stageIdx
                    const isNgram = stageLayer === 2
                    const label = stageIdx === 3 ? 'QSA' : isNgram ? 'DeltaNet · N-Gram' : 'DeltaNet'
                    return (
                      <button
                        key={stageIdx}
                        type="button"
                        className={`cycle-stage ${isCurrent ? 'active' : ''} ${stageIdx === 3 ? 'qsa' : ''} ${isNgram ? 'ngram' : ''}`}
                        onClick={() => {
                          setScrubPlaying(false)
                          if (stageLayer < numLayers) setScrubLayer(stageLayer)
                        }}
                      >
                        <em>L{stageLayer}</em>
                        <span>{label}</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            )}

            {pathMode === 'explore' && !diagOpen && (
              <p className="engine-hint">Drag to orbit · Scroll to zoom · Right-drag to pan · Click any part or cylinder</p>
            )}

            <details className="engine-stage-diag" open={diagOpen} onToggle={(e) => setDiagOpen(e.currentTarget.open)}>
              <summary>Diag</summary>
              <div className="engine-stage-diag-body">
                {canvasDiag ? (
                  <>
                    <span>geom <b>{canvasDiag.geometries}</b></span>
                    <span>tex <b>{canvasDiag.textures}</b></span>
                    <span>calls <b>{canvasDiag.drawCalls}</b></span>
                    <span>dpr <b>{canvasDiag.pixelRatio}×</b></span>
                    <span>cap <b>{canvasDiag.targetFps}fps</b></span>
                    <span>ctx <b>{canvasDiag.activeContexts}</b></span>
                    <span>skip <b>{canvasDiag.skippedFrames}</b></span>
                  </>
                ) : (
                  <span>Sampling renderer.info.memory…</span>
                )}
              </div>
            </details>
          </div>
        )}

        {(viewMode === 'split' || viewMode === 'map') && (
          <SyncedLayerMap
            state={state}
            selectedLayer={selectedLayer}
            showUniformDiff={showUniformDiff}
            onToggleUniformDiff={() => setShowUniformDiff((v) => !v)}
            onSelectLayer={handleSelectLayer}
            compact={viewMode === 'split'}
          />
        )}

        <ShopManualDrawer
          state={state}
          selection={selection}
          activeStep={activeStep}
          hiddenParts={hiddenParts}
          onSelect={(sel) => {
            if (isGuided(pathMode)) setPathMode('explore')
            setSelection(sel)
          }}
          onClose={() => setSelection(null)}
          onTogglePart={(id) => setHiddenParts((prev) => ({ ...prev, [id]: !prev[id] }))}
          onShowAllParts={() => setHiddenParts({})}
        />
      </div>

      {isReplay && (
        <RunReplayTransport
          models={models}
          model={model}
          onSelectModel={(next) => { setChosenModel(next); setChosenRun('') }}
          runs={runs}
          selectedRunId={effectiveRunId}
          onSelectRun={(next) => {
            if (next === '__live__') {
              startLive()
              return
            }
            setTraceReplay(null)
            setTraceName(null)
            setChosenRun(next)
          }}
          liveConnected={liveSnapshot.connected}
          liveModelName={feed.init?.model.name}
          traceName={traceName}
          onLoadTrace={(name, text) => handleLoadTrace(name, text, false)}
          onClearTrace={handleClearTrace}
          isTrace={activeReplay?.source === 'trace'}
          frameIndex={clampedFrameIndex}
          totalFrames={totalFrames}
          currentFrame={currentFrame}
          playing={replayPlaying}
          onTogglePlay={() => setReplayPlaying((p) => !p)}
          onStep={(delta) => {
            setReplayPlaying(false)
            setReplayFrameIndex((cur) => Math.max(0, Math.min(Math.max(0, totalFrames - 1), cur + delta)))
          }}
          onScrub={(idx) => {
            setReplayPlaying(false)
            setReplayFrameIndex(idx)
          }}
          speed={replaySpeed}
          onSpeed={setReplaySpeed}
          hud={state.hud}
          layoutName={state.layoutName}
          loading={replayLoading}
          error={traceError ?? replayProblem}
        />
      )}
    </div>
  )
}
