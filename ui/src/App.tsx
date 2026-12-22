import { useRef, useState } from 'react'
import { LayerHeatmap } from './LayerHeatmap.tsx'
import { MemoryPanel } from './MemoryPanel.tsx'
import { PromptPanel } from './PromptPanel.tsx'
import { RecordButton, RecordingPanel } from './Recorder.tsx'
import { Sparkline } from './Sparkline.tsx'
import { StatusBar } from './StatusBar.tsx'
import { fixed, gb, mb } from './format.ts'
import { ssdBytesPerSecond, telemetryURL } from './telemetry.ts'
import { useTelemetry } from './useTelemetry.ts'

const SERVER_KEY = 'stowaway.server'

export function App() {
  const [server, setServer] = useState(() => localStorage.getItem(SERVER_KEY) ?? '')
  const streamURL = telemetryURL(server) ?? '/v1/telemetry'
  const { feed, connection, startRecording, stopRecording, discardRecording, reset } =
    useTelemetry(streamURL)
  const { init, ticks, firstSwap, recording, reply } = feed
  const tick = ticks.at(-1)
  const [resets, setResets] = useState(0)
  const writing = useRef(false)
  const resetAll = () => {
    reset(writing.current)
    setResets((count) => count + 1)
  }

  const changeServer = (typed: string) => {
    if (typed === '') localStorage.removeItem(SERVER_KEY)
    else localStorage.setItem(SERVER_KEY, typed)
    setServer(typed)
  }

  return (
    <main className={connection === 'connected' ? undefined : 'stale'}>
      <StatusBar feed={feed} connection={connection} server={server}
        onServerChange={changeServer}>
        <RecordButton recording={recording} ready={init !== null && connection === 'connected'}
          onStart={startRecording} onStop={stopRecording} />
        <button onClick={resetAll} disabled={!tick}
          title="Clears the graphs, the layer map and the prompt box, and stops a reply to it. A recording is kept.">
          Reset
        </button>
      </StatusBar>
      {recording && !recording.running && (
        <RecordingPanel key={recording.ticks[0]?.ts_ms} recording={recording} onDiscard={discardRecording} />
      )}
      {init && tick ? (
        <>
          <MemoryPanel init={init} tick={tick} firstSwap={firstSwap ?? 0} />
          <LayerHeatmap init={init} ticks={ticks} reply={reply} />
        </>
      ) : (
        <section className="panel empty">
          <p>{feed.otherVersion !== null
            ? `This server sends its live readings in version ${feed.otherVersion}, which this page cannot show. Open the dashboard that server has itself.`
            : connection === 'offline' ? 'No Stowaway server answers here.' : 'Waiting for the first reading…'}</p>
          <p className="muted">
            Start one with <code>stowaway</code>, or <code>TinyTitanServer --mock-telemetry</code> for
            a simulated run. This page keeps trying.
          </p>
        </section>
      )}
      {init && tick && (
        <section className="sparklines" aria-label="Last 60 readings">
          <Sparkline title="Writing speed" ticks={ticks}
            value={(t) => t.perf.tok_per_sec} format={(v) => `${fixed(v, 1)} tok/s`} />
          <Sparkline title="SSD read" ticks={ticks}
            value={ssdBytesPerSecond} format={(v) => `${mb(v)}/s`} />
          <Sparkline title="Process memory" ticks={ticks} leastSpan={536_870_912}
            value={(t) => t.memory.footprint_bytes} format={gb} />
        </section>
      )}
      {/* Last: the readings are what the page is for, and a growing reply moves none of them. */}
      <PromptPanel model={init?.model.name ?? ''} resets={resets} writing={writing}
        elsewhere={new URL(streamURL, location.href).origin !== location.origin} />
    </main>
  )
}
