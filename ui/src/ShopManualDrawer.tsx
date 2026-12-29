import { useState } from 'react'
import { fixed, percent } from './format.ts'
import {
  ENGINE_PARTS, layerManualCard, SHOP_MANUAL, SUBSYSTEM_ORDER,
  type CylinderTelemetry, type EngineBayState, type EngineSelection,
  type PartId, type PathStep, type ShopManualCard,
} from './engineBay.ts'

type DrawerTab = 'manual' | 'parts'

const EyeIcon = ({ open }: { open: boolean }) => (
  <svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.7"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    {open ? (
      <>
        <path d="M2.5 10s2.8-5 7.5-5 7.5 5 7.5 5-2.8 5-7.5 5-7.5-5-7.5-5Z" />
        <circle cx="10" cy="10" r="2.2" />
      </>
    ) : (
      <>
        <path d="M3 3l14 14" />
        <path d="M6.2 6.3C4.1 7.6 2.5 10 2.5 10s2.8 5 7.5 5c1.5 0 2.9-.4 4-.9" />
        <path d="M9.4 5.1c.2 0 .4-.1.6-.1 4.7 0 7.5 5 7.5 5s-.9 1.6-2.4 3" />
      </>
    )}
  </svg>
)

export function ShopManualDrawer({
  state, selection, activeStep, hiddenParts, onSelect, onClose, onTogglePart, onShowAllParts,
}: {
  state: EngineBayState
  selection: EngineSelection | null
  activeStep: PathStep | null
  hiddenParts: Partial<Record<PartId, boolean>>
  onSelect: (sel: EngineSelection) => void
  onClose: () => void
  onTogglePart: (id: PartId) => void
  onShowAllParts: () => void
}) {
  const [drawerTab, setDrawerTab] = useState<DrawerTab>('manual')
  const [search, setSearch] = useState('')

  const hiddenCount = ENGINE_PARTS.filter((p) => hiddenParts[p.id]).length
  const query = search.trim().toLowerCase()
  const filteredParts = ENGINE_PARTS.filter((part) =>
    !query || part.name.toLowerCase().includes(query) || part.category.toLowerCase().includes(query))

  const cylinder: CylinderTelemetry | null = !activeStep && selection?.kind === 'layer'
    ? (state.cylinders[selection.layer] ?? null) : null
  const card: ShopManualCard | null = activeStep
    ? activeStep.manual
    : cylinder
      ? layerManualCard(cylinder, state)
      : selection?.kind === 'subsystem'
        ? SHOP_MANUAL[selection.id]
        : null

  return (
    <aside className="card manual-drawer" aria-label="Shop Manual and Parts">
      <div className="drawer-tabs">
        <div className="toggle" role="group" aria-label="Inspector panel">
          <button type="button" aria-pressed={drawerTab === 'manual'} onClick={() => setDrawerTab('manual')}>
            Shop Manual
          </button>
          <button type="button" aria-pressed={drawerTab === 'parts'} onClick={() => setDrawerTab('parts')}>
            Parts{hiddenCount > 0 ? ` (${hiddenCount} hidden)` : ''}
          </button>
        </div>
        {drawerTab === 'manual' && !activeStep && selection && (
          <button type="button" className="plain" onClick={onClose}>All parts</button>
        )}
        {drawerTab === 'parts' && hiddenCount > 0 && (
          <button type="button" className="plain" onClick={onShowAllParts}>Show all</button>
        )}
      </div>

      {drawerTab === 'parts' ? (
        <div className="parts-panel">
          <input
            type="search"
            className="search-box parts-search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter housings, manifolds, banks…"
            aria-label="Search 3D parts"
          />
          <ul className="parts-list">
            {filteredParts.map((part) => {
              const hidden = Boolean(hiddenParts[part.id])
              return (
                <li key={part.id} className={hidden ? 'part-hidden' : undefined}>
                  <button
                    type="button"
                    className="part-focus-btn"
                    onClick={() => {
                      onSelect({ kind: 'subsystem', id: part.subsystem })
                      setDrawerTab('manual')
                    }}
                  >
                    <b>{part.name}</b>
                    <span>{part.category}</span>
                  </button>
                  <button
                    type="button"
                    className={`part-eye-btn ${hidden ? 'off' : ''}`}
                    aria-pressed={!hidden}
                    aria-label={hidden ? `Show ${part.name}` : `Hide ${part.name}`}
                    title={hidden ? 'Show part' : 'Hide part'}
                    onClick={() => onTogglePart(part.id)}
                  >
                    <EyeIcon open={!hidden} />
                  </button>
                </li>
              )
            })}
            {filteredParts.length === 0 && (
              <li className="note">No parts match “{search}”.</li>
            )}
          </ul>
        </div>
      ) : !card ? (
        <>
          <header className="manual-head">
            <div>
              <h2>Shop Manual</h2>
              <p className="note">Click any 3D part or cylinder, or choose a path tab above to step through how a token runs.</p>
            </div>
          </header>
          <div className="manual-index">
            {SUBSYSTEM_ORDER.map((id) => (
              <button key={id} type="button" className="manual-index-btn"
                onClick={() => onSelect({ kind: 'subsystem', id })}>
                <b>{SHOP_MANUAL[id].title}</b>
                <span>{SHOP_MANUAL[id].subtitle}</span>
              </button>
            ))}
          </div>
        </>
      ) : (
        <>
          <header className="manual-head">
            <div>
              <p className="manual-kicker">{activeStep ? 'Guided Path' : 'Shop Manual'}</p>
              <h2>{card.title}</h2>
              <p className="note">{card.subtitle}</p>
            </div>
          </header>

          {cylinder && (
            <dl className="manual-stats">
              <div><dt>Slots</dt><dd>{cylinder.displaySlots}</dd></div>
              <div><dt>Uniform base</dt><dd>{cylinder.uniformSlots}</dd></div>
              <div><dt>Exact hit</dt><dd>{cylinder.hitRate === null ? '–' : percent(cylinder.hitRate)}</dd></div>
              <div><dt>SSD miss</dt><dd>{cylinder.missRate === null ? '–' : percent(cylinder.missRate)}</dd></div>
              <div><dt>HotRod stand-in</dt><dd>{cylinder.standinRate === null ? '–' : percent(cylinder.standinRate)}</dd></div>
              <div><dt>KLD impact</dt><dd>{Math.round(cylinder.kldContribution * 100)}%</dd></div>
              {cylinder.effectiveExperts !== null && (
                <div><dt>Eff. experts</dt><dd>{fixed(cylinder.effectiveExperts, 1)}</dd></div>
              )}
              {cylinder.pressure !== null && (
                <div><dt>Pressure</dt><dd>{fixed(cylinder.pressure, 2)}×</dd></div>
              )}
            </dl>
          )}

          {!activeStep && selection?.kind === 'subsystem' && (
            <SubsystemReadout id={selection.id} state={state} />
          )}

          <div className="manual-sections">
            <section>
              <h3>What it is</h3>
              <p>{card.whatItIs}</p>
            </section>
            <section>
              <h3>What healthy looks like</h3>
              <p>{card.healthy}</p>
            </section>
            <section>
              <h3>What a bottleneck looks like</h3>
              <p>{card.bottleneck}</p>
            </section>
            <section>
              <h3>How to tune it</h3>
              <ul className="manual-tuning">
                {card.tuning.map(({ flag, effect }) => (
                  <li key={flag}>
                    <code>{flag}</code>
                    <span>{effect}</span>
                  </li>
                ))}
              </ul>
            </section>
          </div>
        </>
      )}
    </aside>
  )
}

function SubsystemReadout({ id, state }: { id: 'fuel_tank' | 'fuel_lines' | 'engine_block' | 'hotrod_turbo' | 'flywheel_cooling'; state: EngineBayState }) {
  if (id === 'fuel_tank') {
    return (
      <dl className="manual-stats">
        <div><dt>Model</dt><dd>{state.modelName}</dd></div>
        <div><dt>Layers</dt><dd>{state.cylinders.length}</dd></div>
        {state.fuelTank.cacheResidency !== null && state.fuelTank.cacheResidency !== undefined && (
          <div><dt>Cache residency</dt><dd>{percent(state.fuelTank.cacheResidency)}</dd></div>
        )}
        {state.fuelTank.totalReadMiB !== null && (
          <div><dt>Session SSD read</dt><dd>{fixed(state.fuelTank.totalReadMiB, 1)} MiB</dd></div>
        )}
      </dl>
    )
  }
  if (id === 'fuel_lines') {
    return (
      <dl className="manual-stats">
        <div><dt>Avg miss rate</dt><dd>{state.fuelLines.missRate === null ? '–' : percent(state.fuelLines.missRate)}</dd></div>
        <div><dt>SSD spread (CV)</dt><dd>{state.fuelLines.demandCV === null ? '–' : fixed(state.fuelLines.demandCV, 2)}</dd></div>
        <div><dt>Flow pressure</dt><dd>{Math.round(state.fuelLines.intensity * 100)}%</dd></div>
      </dl>
    )
  }
  if (id === 'engine_block') {
    const slots = state.cylinders.map((c) => c.displaySlots)
    const tight = state.cylinders.filter((c) => c.status === 'tight').length
    return (
      <dl className="manual-stats">
        <div><dt>Layout</dt><dd>{state.layoutName}</dd></div>
        <div><dt>Slot range</dt><dd>{Math.min(...slots)}–{Math.max(...slots)}</dd></div>
        <div><dt>Uniform base</dt><dd>{state.uniformBase}</dd></div>
        <div><dt>Tight layers</dt><dd>{tight}</dd></div>
      </dl>
    )
  }
  if (id === 'hotrod_turbo') {
    return (
      <dl className="manual-stats">
        <div><dt>Status</dt><dd>{state.hotrod.active ? 'Active' : 'Off (Exact)'}</dd></div>
        <div><dt>Budget</dt><dd>{state.hotrod.budget === null ? (state.hotrod.active ? 'Unbounded' : 'Off') : String(state.hotrod.budget)}</dd></div>
        <div><dt>Stand-in rate</dt><dd>{state.hotrod.standinRate === null ? '–' : percent(state.hotrod.standinRate)}</dd></div>
        {state.hotrod.standinsPerTok !== null && state.hotrod.standinsPerTok !== undefined && (
          <div><dt>Stand-ins / tok</dt><dd>{fixed(state.hotrod.standinsPerTok, 1)}</dd></div>
        )}
      </dl>
    )
  }
  return (
    <dl className="manual-stats">
      <div><dt>RAM ceiling</dt><dd>{state.flywheel.ramTargetGb === null ? '–' : `${state.flywheel.ramTargetGb} GB`}</dd></div>
      <div><dt>Used</dt><dd>{state.flywheel.ramUsedGb === null ? '–' : `${state.flywheel.ramUsedGb} GB`}</dd></div>
      <div><dt>Headroom</dt><dd>{state.flywheel.headroomGb === null ? '–' : `${state.flywheel.headroomGb} GB`}</dd></div>
      <div><dt>Prompt cache RAM</dt><dd>{state.flywheel.promptCacheRamMiB === null ? '–' : `${state.flywheel.promptCacheRamMiB} MiB`}</dd></div>
    </dl>
  )
}
