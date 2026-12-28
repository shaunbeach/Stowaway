import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { fixed, percent, whole } from './format.ts'
import type { CameraGoal } from './EngineBayCanvas.tsx'
import {
  buildEngineBayState, CAMERA_PRESETS, DEFAULT_QWEN4_SLOTS, DEFAULT_UNIFORM_BASE,
  layerCycleStage, OPERATING_PRESET_ORDER, OPERATING_PRESETS, PATH_MODES, PATH_STEPS,
  SHOP_MANUAL,
  type CameraPresetId, type CutawayState, type EngineBayMode, type EngineSelection,
  type GuidedPathId, type LayoutComparison, type OperatingPreset, type PartId, type PathMode,
} from './engineBay.ts'
import { askLayoutFit, layoutLabel } from './explore.ts'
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

const EngineBayCanvas = lazy(() =>
  import('./EngineBayCanvas.tsx').then((mod) => ({ default: mod.EngineBayCanvas })))

type EngineViewMode = '3d' | 'split' | 'map'

const isGuided = (mode: PathMode): mode is GuidedPathId =>
  mode === 'context' || mode === 'experts' || mode === 'hotrod'

export function EngineBayPage({
  shown, news, feed, mac,
}: {
  shown: boolean
  news: number
  feed: Feed
  mac: MacReadings | null
}) {
  const [viewMode, setViewMode] = useState<EngineViewMode>('3d')
  const [showUniformDiff, setShowUniformDiff] = useState(true)
  const [pathMode, setPathMode] = useState<PathMode>('explore')
  const [pathStepIndex, setPathStepIndex] = useState(0)
  const [mode, setMode] = useState<EngineBayMode>('inspect')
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

  const { answer: savedList } = useAnswer(
    shown && hasHistory ? (signal) => listSavedLayouts(signal) : null,
    String(news),
  )
  const savedLayouts = savedList ?? []

  const { answer: setupList } = useAnswer(
    shown && hasHistory && mode === 'telemetry' ? askSetups : null,
    String(news),
  )
  const models = modelsOf(setupList?.setups.filter(({ kind }) => kind === 'set') ?? [])
  const model = models.includes(chosenModel) ? chosenModel : models[0] ?? ''

  const { answer: fitAnswer } = useAnswer(
    shown && hasHistory && mode === 'telemetry' && model && chosenRun !== '__live__'
      ? (signal) => askLayoutFit(model, '', '', chosenRun === '__all__' ? '' : chosenRun, signal)
      : null,
    JSON.stringify([model, chosenRun === '__all__' ? '' : chosenRun, news]),
  )

  const runs = fitAnswer?.runs ?? []
  const effectiveRunId = useMemo(() => {
    if (chosenRun === '__live__' || chosenRun === '__all__') return chosenRun
    if (chosenRun && runs.some((r) => r.run_id === chosenRun)) return chosenRun
    return runs[0]?.run_id ?? '__all__'
  }, [chosenRun, runs])

  const shouldLoadRunReplay = shown
    && hasHistory
    && mode === 'telemetry'
    && !traceReplay
    && effectiveRunId !== ''
    && effectiveRunId !== '__all__'
    && effectiveRunId !== '__live__'

  const {
    answer: runReplayData,
    error: replayProblem,
  } = useAnswer(
    shouldLoadRunReplay ? (signal) => askRunReplay(effectiveRunId, 200, signal) : null,
    JSON.stringify([effectiveRunId, news]),
  )
  const replayLoading = shouldLoadRunReplay && runReplayData === null && replayProblem === null

  const activeReplay: RunReplayResponse | null = mode === 'telemetry'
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
  }, [effectiveRunId, traceName, mode])

  // Playback clock for Run Replay (pauses automatically when tab is hidden).
  useEffect(() => {
    if (!shown || mode !== 'telemetry' || !replayPlaying || totalFrames <= 1) return
    const baseMs = activeReplay?.source === 'trace' ? 280 : 900
    const intervalMs = Math.max(70, Math.round(baseMs / replaySpeed))
    const timer = window.setInterval(() => {
      setReplayFrameIndex((cur) => {
        if (cur >= totalFrames - 1) return 0
        return cur + 1
      })
    }, intervalMs)
    return () => window.clearInterval(timer)
  }, [shown, mode, replayPlaying, totalFrames, replaySpeed, activeReplay?.source])

  const activeEntry = fitAnswer?.layouts[0] ?? null
  const uniformEntry = fitAnswer?.layouts.find((item) => item.layout === 'uniform') ?? null
  const selectedRunObj = effectiveRunId !== '__all__' && effectiveRunId !== '__live__'
    ? runs.find((r) => r.run_id === effectiveRunId) ?? null
    : runs[0] ?? null

  const inspectSaved = savedLayouts.find((item) => item.name === inspectChoice) ?? null
  const liveConnected = Boolean(feed.init && feed.init.model.num_layers > 0)

  const state = useMemo(() => {
    if (mode === 'telemetry' && activeReplay && activeReplay.frames.length > 0) {
      return replayFrameToEngineBayState(activeReplay, clampedFrameIndex, comparison)
    }
    return buildEngineBayState({
      mode,
      comparison,
      preset,
      savedLayout: mode === 'inspect' ? inspectSaved : null,
      inspectBuiltin: inspectChoice === 'uniform' ? 'uniform' : 'qwen4-sensitivity',
      telemetry: mode === 'telemetry' && effectiveRunId !== '__live__' && model && activeEntry
        ? {
            modelId: model,
            layoutName: activeEntry.layout,
            scope: activeEntry.decode ?? activeEntry.all,
            uniformScope: uniformEntry ? (uniformEntry.decode ?? uniformEntry.all) : null,
            run: selectedRunObj,
          }
        : null,
      live: mode === 'telemetry' && (effectiveRunId === '__live__' || !activeEntry) && liveConnected
        ? { feed, mac }
        : null,
    })
  }, [
    mode, activeReplay, clampedFrameIndex, comparison, preset, inspectSaved, inspectChoice,
    effectiveRunId, model, activeEntry, uniformEntry, selectedRunObj, liveConnected, feed, mac,
  ])

  const numLayers = state.cylinders.length

  // Auto-advance Layer-Cycle Scrubber when playing in `Inside` mode (pauses when tab hidden or map-only).
  useEffect(() => {
    if (!shown || viewMode === 'map' || pathMode !== 'inside' || !scrubPlaying) return
    const ms = Math.max(180, Math.round(550 / Math.max(0.25, speedScale)))
    const timer = window.setInterval(() => {
      setScrubLayer((cur) => (cur + 1) % Math.max(1, numLayers))
    }, ms)
    return () => window.clearInterval(timer)
  }, [shown, viewMode, pathMode, scrubPlaying, speedScale, numLayers])

  // Sync Shop Manual to scrubbed cylinder while in Inside mode.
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

  const handleLoadTrace = (fileName: string, content: string) => {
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

  const activeSteps = isGuided(pathMode) ? PATH_STEPS[pathMode] : null
  const activeStep = activeSteps ? (activeSteps[pathStepIndex] ?? activeSteps[0] ?? null) : null
  const activeCycle = layerCycleStage(scrubLayer, numLayers)
  const scrubCylinder = state.cylinders[activeCycle.layer] ?? null
  const selectedLayer = selection?.kind === 'layer' ? selection.layer : null
  const webglActive = shown && viewMode !== 'map'

  const hoverSummary = useMemo(() => {
    if (!hovered) return null
    if (hovered.kind === 'subsystem') return `${SHOP_MANUAL[hovered.id].title} · ${SHOP_MANUAL[hovered.id].subtitle}`
    const cyl = state.cylinders[hovered.layer]
    if (!cyl) return null
    const miss = cyl.missRate === null ? '' : ` · ${percent(cyl.missRate)} miss`
    return `Cylinder L${cyl.layer} (${cyl.layerType}) · ${cyl.displaySlots} slots${miss}`
  }, [hovered, state.cylinders])

  if (!shown) return null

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
          <div className="toggle" role="group" aria-label="Engine Bay view">
            <button type="button" aria-pressed={viewMode === '3d'} onClick={() => setViewMode('3d')}>3D</button>
            <button type="button" aria-pressed={viewMode === 'split'} onClick={() => setViewMode('split')}>Split</button>
            <button type="button" aria-pressed={viewMode === 'map'} onClick={() => setViewMode('map')}>Layer Map</button>
          </div>
          <div className="toggle" role="group" aria-label="Engine Bay mode">
            <button type="button" aria-pressed={mode === 'inspect'} onClick={() => setMode('inspect')}>Inspect</button>
            <button type="button" aria-pressed={mode === 'telemetry'} onClick={() => setMode('telemetry')}>
              Replay / Telemetry
            </button>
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
        {mode === 'inspect' ? (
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
          <span className="note">Section plane cuts cleanly across the 40-layer block to reveal internal slot bores.</span>
        </div>
      )}

      <div className={`engine-bay-main view-${viewMode}`}>
        <div className="card engine-stage" style={viewMode === 'map' ? { display: 'none' } : undefined}>
          <Suspense fallback={<div className="engine-loading">Starting 3D Engine Bay…</div>}>
            <EngineBayCanvas
              shown={webglActive}
              state={state}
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
              onSelect={(sel) => {
                setSelection(sel)
                if (sel?.kind === 'layer' && pathMode === 'inside') setScrubLayer(sel.layer)
              }}
              onHover={setHovered}
              onSelectStep={jumpToStep}
            />
          </Suspense>

          <div className="engine-hud-metrics" aria-label="Live engine metrics">
            <div><dt>tok/s</dt><dd>{state.hud.tokPerSec === null ? '–' : fixed(state.hud.tokPerSec, 1)}</dd></div>
            <div><dt>SSD</dt><dd>{state.hud.ssdMBs === null ? '–' : `${whole(state.hud.ssdMBs)} MB/s`}</dd></div>
            <div><dt>Hit</dt><dd>{state.hud.hitPct === null ? '–' : percent(state.hud.hitPct)}</dd></div>
            <div><dt>Bypass</dt><dd>{state.hud.bypassPct === null ? '–' : percent(state.hud.bypassPct)}</dd></div>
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

          {pathMode === 'explore' && (
            <p className="engine-hint">Drag to orbit · Scroll to zoom · Right-drag to pan · Click any part or cylinder</p>
          )}
        </div>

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

      {mode === 'telemetry' && (
        <RunReplayTransport
          models={models}
          model={model}
          onSelectModel={(next) => { setChosenModel(next); setChosenRun('') }}
          runs={runs}
          selectedRunId={effectiveRunId}
          onSelectRun={(next) => { setTraceReplay(null); setTraceName(null); setChosenRun(next) }}
          liveConnected={liveConnected}
          liveModelName={feed.init?.model.name}
          traceName={traceName}
          onLoadTrace={handleLoadTrace}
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
