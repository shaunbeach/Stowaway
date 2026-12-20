import { useState } from 'react'
import { whole } from './format.ts'
import {
  highestCount, isShrunk, layersOf, level, METRICS, scaleOf, valueText,
  type Layer, type Metric,
} from './layers.ts'
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'

/** The types that stand out; the common one of each architecture stays plain. */
const TYPE_MARK: Record<string, string> = {
  qsa: 'mark-a', global: 'mark-a', looped: 'mark-a', mxfp8_tail: 'mark-b',
}

export function LayerHeatmap({ init, ticks }: { init: TelemetryInit; ticks: TelemetryTick[] }) {
  const [metric, setMetric] = useState<Metric>('hit_rate')
  const [hovered, setHovered] = useState<{ index: number; x: number; y: number } | null>(null)
  const layers = layersOf(init, ticks)
  const most = highestCount(ticks, metric)
  const types = [...new Set(layers.map((layer) => layer.type))]
  const shrunk = layers.filter(isShrunk).length
  const tipped = hovered && layers[hovered.index]

  const show = (index: number, cell: HTMLElement) => {
    const box = cell.getBoundingClientRect()
    const x = Math.min(Math.max(box.left + box.width / 2, 134), window.innerWidth - 134)
    setHovered({ index, x, y: box.top < 190 ? box.bottom + 8 : box.top - 8 })
  }

  if (layers.length === 0) {
    return <section className="panel empty"><p>No model is loaded yet.</p></section>
  }
  return (
    <section className="panel layers" aria-label="Layers">
      <div className="layers-head">
        <h2>{layers.length} layers</h2>
        <div className="toggle" role="group" aria-label="Show">
          {METRICS.map(({ id, label }) => (
            <button key={id} aria-pressed={metric === id} onClick={() => setMetric(id)}>{label}</button>
          ))}
        </div>
        <ul className="legend">
          {types.map((type) => (
            <li key={type}><i className={`stripe ${TYPE_MARK[type] ?? ''}`} />{type}</li>
          ))}
          {shrunk > 0 && <li className="alert">▼ {shrunk} {shrunk === 1 ? 'layer' : 'layers'} gave up slots</li>}
        </ul>
      </div>

      <div className="grid" onPointerLeave={() => setHovered(null)}>
        {layers.map((layer) => (
          <div key={layer.index} tabIndex={0} role="img" aria-label={describe(layer)}
            className={`cell level-${level(layer, metric, most)} ${TYPE_MARK[layer.type] ?? ''}`}
            onPointerEnter={(event) => show(layer.index, event.currentTarget)}
            onFocus={(event) => show(layer.index, event.currentTarget)}
            onBlur={() => setHovered(null)}>
            <span className="name">{layer.index} <em>{layer.type}</em></span>
            <span className="value">{valueText(layer, metric)}</span>
            {isShrunk(layer) && <span className="shrunk">▼{layer.fullSlots - layer.slots}</span>}
          </div>
        ))}
      </div>

      <Scale metric={metric} most={most} />

      {tipped && (
        <div className={`tip ${hovered.y < 190 ? 'below' : ''}`} role="tooltip"
          style={{ left: hovered.x, top: hovered.y }}>
          <p>Layer {tipped.index} <span className="muted">{tipped.type}</span></p>
          <dl>
            {METRICS.map(({ id, label }) => (
              <div key={id}>
                <dd>{valueText(tipped, id)}{id === 'active_slots' && ` / ${whole(tipped.fullSlots)}`}</dd>
                <dt>{label}</dt>
              </div>
            ))}
          </dl>
        </div>
      )}

      <details>
        <summary>All layers as a table</summary>
        <table>
          <thead>
            <tr><th>Layer</th><th>Type</th>{METRICS.map(({ id, label }) => <th key={id}>{label}</th>)}<th>Slots at start</th></tr>
          </thead>
          <tbody>
            {layers.map((layer) => (
              <tr key={layer.index}>
                <td>{layer.index}</td><td>{layer.type}</td>
                {METRICS.map(({ id }) => <td key={id}>{valueText(layer, id)}</td>)}
                <td>{layer.fullSlots}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  )
}

const describe = (layer: Layer) =>
  `Layer ${layer.index}, ${layer.type}: ` +
  METRICS.map(({ id, label }) => `${label} ${valueText(layer, id)}`).join(', ')

function Scale({ metric, most }: { metric: Metric; most: number }) {
  const note = {
    hit_rate: 'of expert lookups since the last reading, stand-ins counted as hits',
    ssd_misses: 'lookups that went to the SSD since the last reading',
    hotrod_standins: 'experts HotRod replaced since the last reading',
    active_slots: 'of the slots the layer started with',
  }[metric]
  return (
    <p className="scale">
      {scaleOf(metric, most).map(({ level, label }) => (
        <span key={level}><i className={`level-${level}`} />{label}</span>
      ))}
      <span className="muted">{note}</span>
    </p>
  )
}
