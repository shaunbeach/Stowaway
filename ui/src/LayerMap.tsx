import { useState } from 'react'
import { whole } from './format.ts'
import { level, METRICS, slotsGivenUp, valueText, type Layer, type Metric } from './layers.ts'

/** The types that stand out; the common one of each architecture stays plain. */
export const TYPE_MARK: Record<string, string> = {
  qsa: 'mark-a', global: 'mark-a', looped: 'mark-a', mxfp8_tail: 'mark-b',
}

/** Every layer as a cell, coloured by one of its figures. The rest are in its tip. */
export function LayerMap({ layers, metric, most, compact = false }: {
  layers: Layer[]; metric: Metric; most: number; compact?: boolean
}) {
  const [hovered, setHovered] = useState<{ index: number; x: number; y: number; below: boolean } | null>(null)
  const tipped = hovered && layers[hovered.index]
  const show = (index: number, cell: HTMLElement) => {
    const box = cell.getBoundingClientRect()
    const below = box.top < 230
    const x = Math.min(Math.max(box.left + box.width / 2, 134), window.innerWidth - 134)
    setHovered({ index, x, y: below ? box.bottom + 8 : box.top - 8, below })
  }
  return (
    <>
      <div className={compact ? 'grid compact' : 'grid'} onPointerLeave={() => setHovered(null)}>
        {layers.map((layer) => (
          <div key={layer.index} tabIndex={0} role="img" aria-label={describe(layer)}
            className={`cell level-${level(layer, metric, most)} ${TYPE_MARK[layer.type] ?? ''}`}
            onPointerEnter={(event) => show(layer.index, event.currentTarget)}
            onFocus={(event) => show(layer.index, event.currentTarget)} onBlur={() => setHovered(null)}>
            <span className="name">{layer.index}{!compact && layer.type && <em> {layer.type}</em>}</span>
            {!compact && <span className="value">{valueText(layer, metric)}</span>}
            {!compact && slotsGivenUp(layer) > 0 && <span className="shrunk">▼{slotsGivenUp(layer)}</span>}
          </div>
        ))}
      </div>
      {tipped && (
        <div className={`tip ${hovered.below ? 'below' : ''}`} role="tooltip" style={{ left: hovered.x, top: hovered.y }}>
          <p>Layer {tipped.index} <span>{tipped.type}</span></p>
          <dl>
            {METRICS.map(({ id, label }) => (
              <div key={id}>
                <dt>{label}</dt>
                <dd>{valueText(tipped, id)}{id === 'active_slots' && tipped.fullSlots > 0 && ` of ${whole(tipped.fullSlots)}`}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
    </>
  )
}

const describe = (layer: Layer) =>
  `Layer ${layer.index}${layer.type && `, ${layer.type}`}: ` +
  METRICS.map(({ id, label }) => `${label} ${valueText(layer, id)}`).join(', ')

export function MetricChoice({ metric, onChoose }: { metric: Metric; onChoose: (metric: Metric) => void }) {
  return (
    <div className="toggle" role="group" aria-label="Show">
      {METRICS.map(({ id, label }) => (
        <button key={id} aria-pressed={metric === id} onClick={() => onChoose(id)}>{label}</button>
      ))}
    </div>
  )
}
