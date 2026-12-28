import { useEffect, useRef } from 'react'
import { layerCycleStage, type EngineBayState } from './engineBay.ts'
import { layoutLabel } from './explore.ts'
import { percent } from './format.ts'
import { layerSlotDiff } from './runReplay.ts'

interface Props {
  state: EngineBayState
  selectedLayer: number | null
  showUniformDiff: boolean
  onToggleUniformDiff: () => void
  onSelectLayer: (layer: number) => void
  compact?: boolean
}

export function SyncedLayerMap({
  state,
  selectedLayer,
  showUniformDiff,
  onToggleUniformDiff,
  onSelectLayer,
  compact = false,
}: Props) {
  const rowRefs = useRef<Record<number, HTMLButtonElement | null>>({})

  useEffect(() => {
    if (selectedLayer === null) return
    const el = rowRefs.current[selectedLayer]
    if (el) el.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [selectedLayer])

  const maxSlots = Math.max(
    state.uniformBase,
    ...state.cylinders.map((c) => Math.max(c.activeSlots, c.uniformSlots, c.displaySlots)),
    16,
  )
  const uniformMarkPct = Math.min(100, (state.uniformBase / maxSlots) * 100)

  return (
    <section className={`card layer-map-panel ${compact ? 'compact' : ''}`} aria-label="Synced Layer Map">
      <header className="layer-map-head">
        <div>
          <h2>Layer Map</h2>
          <span className="note">
            {state.cylinders.length} layers · {layoutLabel(state.layoutName)} · {state.sourceLabel}
          </span>
        </div>
        <div className="layer-map-actions">
          <button
            type="button"
            aria-pressed={showUniformDiff}
            className={showUniformDiff ? 'primary' : undefined}
            onClick={onToggleUniformDiff}
            title="Overlay the uniform baseline slot count and signed delta on every layer"
          >
            Uniform diff
          </button>
        </div>
      </header>

      <div className="layer-map-legend">
        <span><i className="lm-swatch lm-hit" />RAM Hit</span>
        <span><i className="lm-swatch lm-bypass" />HotRod Bypass</span>
        <span><i className="lm-swatch lm-miss" />SSD Miss</span>
        {showUniformDiff && <span className="lm-uniform-legend"><i className="lm-uniform-tick-key" />Uniform ({state.uniformBase})</span>}
      </div>

      <div className="layer-map-cols" aria-hidden="true">
        <span>Layer</span>
        <span>Slots{showUniformDiff ? ' (Δ uni)' : ''}</span>
        <span>RAM Hit / Bypass / SSD Miss</span>
      </div>

      <div className="layer-map-list" role="listbox" aria-label="Model layers">
        {state.cylinders.map((cyl) => {
          const cycle = layerCycleStage(cyl.layer, state.cylinders.length)
          const isSelected = selectedLayer === cyl.layer
          const diff = layerSlotDiff(cyl.activeSlots, cyl.uniformSlots)
          const slotPct = Math.min(100, (cyl.displaySlots / maxSlots) * 100)

          const hit = cyl.hitRate ?? 0
          const bypass = cyl.standinRate ?? 0
          const miss = cyl.missRate ?? 0
          const hasRates = cyl.hitRate !== null || cyl.missRate !== null || cyl.standinRate !== null
          const sum = hit + bypass + miss
          const normHit = sum > 0 ? (hit / sum) * 100 : 0
          const normBypass = sum > 0 ? (bypass / sum) * 100 : 0
          const normMiss = sum > 0 ? (miss / sum) * 100 : 0

          return (
            <button
              key={cyl.layer}
              ref={(el) => { rowRefs.current[cyl.layer] = el }}
              type="button"
              role="option"
              aria-selected={isSelected}
              className={`layer-map-row ${isSelected ? 'selected' : ''} status-row-${cyl.status}`}
              onClick={() => onSelectLayer(cyl.layer)}
            >
              <div className="lm-id">
                <b className="lm-num">L{cyl.layer}</b>
                <span className={`lm-badge ${cycle.stageName === 'QSA' ? 'qsa' : 'deltanet'}`}>
                  {cycle.stageName}
                </span>
                {cycle.hasNgramLookup && <span className="lm-badge ngram">N-Gram</span>}
              </div>

              <div className="lm-slots">
                <div className="lm-slot-track">
                  <div
                    className={`lm-slot-fill ${diff.delta > 0 ? 'gain' : diff.delta < 0 ? 'loss' : ''}`}
                    style={{ width: `${slotPct.toFixed(1)}%` }}
                  />
                  {showUniformDiff && (
                    <span
                      className="lm-uniform-tick"
                      style={{ left: `${uniformMarkPct.toFixed(1)}%` }}
                      title={`Uniform baseline: ${cyl.uniformSlots} slots`}
                    />
                  )}
                </div>
                <span className="lm-slot-num">
                  <b>{cyl.displaySlots}</b>
                  {showUniformDiff && (
                    <em className={diff.delta > 0 ? 'gain' : diff.delta < 0 ? 'loss' : ''}>
                      {diff.label}
                    </em>
                  )}
                </span>
              </div>

              <div className="lm-breakdown">
                <div className="lm-stack" title={hasRates
                  ? `Hit ${percent(hit)} · Bypass ${percent(bypass)} · Miss ${percent(miss)}`
                  : 'No lookups recorded on this step'}>
                  {hasRates ? (
                    <>
                      <span className="lm-seg lm-hit" style={{ width: `${normHit.toFixed(2)}%` }} />
                      <span className="lm-seg lm-bypass" style={{ width: `${normBypass.toFixed(2)}%` }} />
                      <span className="lm-seg lm-miss" style={{ width: `${normMiss.toFixed(2)}%` }} />
                    </>
                  ) : (
                    <span className="lm-seg lm-empty" style={{ width: '100%' }} />
                  )}
                </div>
                <span className="lm-rates">
                  {hasRates ? (
                    <>
                      <em className="r-hit">{Math.round(hit * 100)}%</em>
                      <em className="r-bypass">{Math.round(bypass * 100)}%</em>
                      <em className="r-miss">{Math.round(miss * 100)}%</em>
                    </>
                  ) : (
                    <em className="note">–</em>
                  )}
                </span>
              </div>
            </button>
          )
        })}
      </div>
    </section>
  )
}
