import { useState } from 'react'
import { percent, whole } from './format.ts'
import type { TelemetryInit } from './telemetry.ts'
import { allLayers, exactHitRate, lookupsOf, type LayerTotal } from './totals.ts'

const COLUMNS = [
  { id: 'layer', label: 'Layer' },
  { id: 'type', label: 'Type' },
  { id: 'rate', label: 'Exact Hit Rate' },
  { id: 'misses', label: 'SSD Misses' },
  { id: 'standIns', label: 'HotRod Stand-ins' },
  { id: 'lookups', label: 'Lookups' },
  { id: 'fewest', label: 'Fewest slots' },
  { id: 'start', label: 'Slots at start' },
] as const

type Column = (typeof COLUMNS)[number]['id']

const rateText = (rate: number | null) => (rate === null ? '–' : percent(rate))

/** Each layer's totals. A click on a heading sorts by it, a second turns it round. */
export function TotalsTable({ init, totals }: { init: TelemetryInit; totals: LayerTotal[] }) {
  const [sort, setSort] = useState<{ by: Column; down: boolean }>({ by: 'layer', down: false })
  const rows = totals.map((total, layer) => ({
    layer,
    type: init.model.layer_types[layer] ?? 'moe',
    rate: exactHitRate(total),
    misses: total.misses,
    standIns: total.standIns,
    lookups: lookupsOf(total),
    fewest: total.fewestSlots,
    start: init.config.slots_per_layer[layer] ?? 0,
  }))
  rows.sort((a, b) => {
    const [x, y] = [a[sort.by], b[sort.by]]
    const order = typeof x === 'string' && typeof y === 'string'
      ? x.localeCompare(y) : Number(x ?? -1) - Number(y ?? -1)
    return (sort.down ? -order : order) || a.layer - b.layer
  })
  const all = allLayers(totals)
  // Numbers are first wanted highest first, except the order of the layers
  // and the exact hit rate, whose lowest is the layer to look at.
  const choose = (by: Column) => setSort((now) => now.by === by
    ? { by, down: !now.down }
    : { by, down: !['layer', 'type', 'rate', 'fewest'].includes(by) })

  return (
    <div className="table-box" tabIndex={0} role="region" aria-label="Totals of each layer">
      <table>
        <thead>
          <tr>
            {COLUMNS.map(({ id, label }) => (
              <th key={id} aria-sort={sort.by === id ? (sort.down ? 'descending' : 'ascending') : undefined}>
                <button onClick={() => choose(id)}>{label}{sort.by === id && (sort.down ? ' ▼' : ' ▲')}</button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.layer}>
              <td>{row.layer}</td><td>{row.type}</td><td>{rateText(row.rate)}</td>
              <td>{whole(row.misses)}</td><td>{whole(row.standIns)}</td><td>{whole(row.lookups)}</td>
              <td>{row.fewest ?? '–'}</td><td>{row.start}</td>
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <td>All</td><td /><td>{rateText(exactHitRate(all))}</td>
            <td>{whole(all.misses)}</td><td>{whole(all.standIns)}</td><td>{whole(lookupsOf(all))}</td><td /><td />
          </tr>
        </tfoot>
      </table>
    </div>
  )
}
