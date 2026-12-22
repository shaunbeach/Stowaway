import { highestCount, layersOf, scaleOf, slotsGivenUp, type Metric } from './layers.ts'
import { LayerMap, MetricChoice, TYPE_MARK } from './LayerMap.tsx'
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'
import type { Reply } from './totals.ts'

export function LayerHeatmap({ init, ticks, reply, metric, onMetric }: {
  init: TelemetryInit; ticks: TelemetryTick[]; reply: Reply | null; metric: Metric; onMetric: (metric: Metric) => void
}) {
  const layers = layersOf(init, ticks.at(-1), reply)
  const most = highestCount(ticks, reply, metric)
  const types = [...new Set(layers.map((layer) => layer.type))]
  const shrunk = layers.filter((layer) => slotsGivenUp(layer) > 0).length

  if (layers.length === 0) {
    return <section className="empty"><h2>No model is loaded yet</h2></section>
  }
  return (
    <section className="card layers" aria-label="Layers">
      <div className="layers-head">
        <MetricChoice metric={metric} onChoose={onMetric} />
        <ul className="legend">
          {types.map((type) => (
            <li key={type}><i className={`stripe ${TYPE_MARK[type] ?? ''}`} />{type}</li>
          ))}
          {shrunk > 0 && <li>▼ {shrunk} {shrunk === 1 ? 'layer has' : 'layers have'} given up slots</li>}
        </ul>
      </div>
      <LayerMap layers={layers} metric={metric} most={most} />
      <Scale metric={metric} most={most} reply={reply} />
    </section>
  )
}

function Scale({ metric, most, reply }: { metric: Metric; most: number; reply: Reply | null }) {
  const note = reply === null ? 'No reply yet: the next message fills the map' : reply.running ? {
    exact_hit_rate: 'Live: lookups since the last reading that found the expert the router chose',
    misses: 'Live: lookups that went to the SSD since the last reading',
    hotrod_standins: 'Live: experts HotRod replaced since the last reading',
    active_slots: 'Live: of the slots the layer started with',
  }[metric] : {
    exact_hit_rate: 'Whole reply: lookups that found the expert the router chose',
    misses: 'Whole reply: lookups that went to the SSD',
    hotrod_standins: 'Whole reply: experts HotRod replaced',
    active_slots: 'The fewest during the reply, of the slots the layer started with',
  }[metric]
  return (
    <div className="scale">
      {scaleOf(metric, most).map(({ level, label }) => (
        <span key={level}><i className={`level-${level}`} />{label}</span>
      ))}
      <p>{note}</p>
    </div>
  )
}
