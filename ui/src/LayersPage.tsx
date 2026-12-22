import { memo, useEffect, useRef, useState } from 'react'
import { LayerHeatmap } from './LayerHeatmap.tsx'
import { NoServer } from './NoServer.tsx'
import { TotalsTable } from './TotalsTable.tsx'
import type { Metric } from './layers.ts'
import type { Feed, TelemetryInit } from './telemetry.ts'
import type { Reply } from './totals.ts'
import type { Connection } from './useTelemetry.ts'

const TABLE_MS = 2_000

export function LayersPage({ shown, feed, connection, onHistory }: {
  shown: boolean; feed: Feed; connection: Connection; onHistory: (() => void) | null
}) {
  const { init, ticks, reply } = feed
  const [metric, setMetric] = useState<Metric>('exact_hit_rate')
  if (!shown) return null
  return (
    <>
      <header className="page-head">
        <h1>Layers</h1>
        <p className="lead">How each layer of the model finds its experts: in memory, with a HotRod stand-in, or on the SSD.</p>
      </header>
      {init && ticks.length > 0 ? (
        <div className="readings">
          <LayerHeatmap init={init} ticks={ticks} reply={reply} metric={metric} onMetric={setMetric} />
          {reply && init.model.num_layers > 0 && <ReplyTable init={init} reply={reply} />}
        </div>
      ) : <NoServer feed={feed} connection={connection} onHistory={onHistory} />}
    </>
  )
}

/** Three hundred cells: during a reply they follow it every other second. */
function ReplyTable({ init, reply }: { init: TelemetryInit; reply: Reply }) {
  const [shown, setShown] = useState(reply)
  const latest = useRef(reply)
  useEffect(() => { latest.current = reply }, [reply])
  useEffect(() => {
    setShown(latest.current)
    if (!reply.running) return
    const timer = setInterval(() => setShown(latest.current), TABLE_MS)
    return () => clearInterval(timer)
  }, [reply.running])
  return <Table init={init} reply={reply.running ? shown : reply} />
}

const Table = memo(function Table({ init, reply }: { init: TelemetryInit; reply: Reply }) {
  return (
    <section className="card">
      <h2>{reply.running ? 'This reply, layer by layer' : 'The last reply, layer by layer'}</h2>
      {reply.partial && <p className="note">Part of it was not seen, so the totals are too low.</p>}
      <TotalsTable init={init} totals={reply.layers} />
    </section>
  )
})
