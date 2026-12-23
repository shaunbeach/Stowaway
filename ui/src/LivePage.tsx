import { useState, type ReactNode, type RefObject } from 'react'
import { MacCards } from './MacCards.tsx'
import { MemoryPanel } from './MemoryPanel.tsx'
import { NoServer } from './NoServer.tsx'
import { PromptPanel } from './PromptPanel.tsx'
import { RecordButton, RecordingPanel } from './Recorder.tsx'
import { ShareBar } from './ShareBar.tsx'
import { Sparkline } from './Sparkline.tsx'
import { fixed, inGB, inMB, percent, whole } from './format.ts'
import { shortModel } from './history.ts'
import { localPort, type MacReadings } from './mac.ts'
import { ssdBytesPerSecond, ssdBytesTotal, type Feed, type TelemetryInit, type TelemetryTick } from './telemetry.ts'
import { allLayers, lookupsOf, writingSpeed } from './totals.ts'
import type { Connection } from './useTelemetry.ts'

export function LivePage({ shown, streamURL, feed, connection, mac, writing, recording: actions, onReset, prompt, onHistory }: {
  shown: boolean
  streamURL: string
  feed: Feed
  connection: Connection
  mac: MacReadings | null
  /** Set while a reply to the prompt box is being written. */
  writing: RefObject<boolean>
  recording: { start: () => void; stop: () => void; discard: () => void }
  onReset: (stopping: boolean) => void
  /** Null where there is no prompt box: the app shows a server and talks to none. */
  prompt: { elsewhere: boolean } | null
  onHistory: (() => void) | null
}) {
  const { init, ticks, firstSwap, recording } = feed
  const tick = ticks.at(-1)
  const port = localPort(streamURL)
  const server = mac?.servers.find((server) => server.port === port) ?? null
  const [resets, setResets] = useState(0)
  const reset = () => {
    onReset(writing.current)
    setResets((count) => count + 1)
  }
  return (
    <>
      <header className="page-head">
        <h1>Live</h1>
        {init && (
          <div className="identity">
            <p className="model" title={init.model.name}>{init.model.name ? shortModel(init.model.name) : 'No model loaded'}</p>
            {tick && <State init={init} tick={tick} />}
            <span className="badge">HotRod {init.config.hotrod_budget ?? 'off'}</span>
            {init.config.elastic_slots && <span className="badge">Elastic slots</span>}
            <div className="actions">
              <RecordButton recording={recording} ready={connection === 'connected'}
                onStart={actions.start} onStop={actions.stop} />
              <button onClick={reset} disabled={!tick}
                title="Clears the graphs, the layer map and the averages. A recording is kept.">Reset</button>
            </div>
          </div>
        )}
      </header>
      {recording && !recording.running && (
        <RecordingPanel key={recording.ticks[0]?.ts_ms} recording={recording} onDiscard={actions.discard} />
      )}
      {!shown ? null : init && tick ? (
        <div className="readings">
          <Graphs feed={feed} />
          <Figures feed={feed} init={init} tick={tick} />
          <MemoryPanel init={init} tick={tick} firstSwap={firstSwap ?? 0}
            server={server} />
        </div>
      ) : <NoServer feed={feed} connection={connection} onHistory={onHistory} tooOld={server !== null} />}
      {shown && mac && <MacCards mac={mac} withSwap={!tick} />}
      {/* Last: the readings are what the page is for, and a growing reply moves none of them. */}
      {prompt && (
        <PromptPanel model={init?.model.name ?? ''} resets={resets} writing={writing} elsewhere={prompt.elsewhere} />
      )}
    </>
  )
}

function State({ init, tick }: { init: TelemetryInit; tick: TelemetryTick }) {
  // An idle server frees the model, and then has no layers to read.
  const unloaded = tick.state === 'idle' && init.model.num_layers > 0 && tick.layers.active_slots.length === 0
  const label = unloaded ? 'Unloaded' : { idle: 'Idle', prefill: 'Reading the prompt', decoding: 'Writing' }[tick.state]
  return (
    <span className={`state ${tick.state}`}
      title={unloaded ? 'The model was unloaded to free its memory. The next message loads it again.' : undefined}>
      {label}
    </span>
  )
}

function Graphs({ feed: { ticks, reply } }: { feed: Feed }) {
  const idle = ticks.at(-1)?.state === 'idle'
  const average = idle && reply ? writingSpeed(reply) : null
  return (
    <section className="cards" aria-label="Last 60 readings">
      <Sparkline title="Writing speed" unit="tok/s" ticks={ticks} value={(tick) => tick.perf.tok_per_sec}
        format={(speed) => fixed(speed, 1)}
        headline={average === null ? undefined : { value: average, note: 'average of the last reply' }} />
      <Sparkline title="SSD reads" unit="MB/s" ticks={ticks} value={ssdBytesPerSecond}
        format={(bytes) => whole(inMB(bytes))} />
      <Sparkline title="Memory in use" unit="GB" ticks={ticks} leastSpan={536_870_912}
        value={(tick) => tick.memory.footprint_bytes} format={(bytes) => fixed(inGB(bytes), 2)} />
    </section>
  )
}

function Figures({ feed, init, tick }: { feed: Feed; init: TelemetryInit; tick: TelemetryTick }) {
  const { reply, contextCleared, ssdFrom } = feed
  const { perf, state } = tick
  // Like the layer map: live during a reply, and its averages after it.
  const reading = state === 'idle' ? reply?.promptPerSecond ?? null : perf.prompt_tok_per_sec || null
  const context = init.config.max_context > 0 && !contextCleared ? perf.context_used / init.config.max_context : 0
  const read = ssdBytesTotal(tick) - (ssdFrom ?? 0)
  const lookups = reply && allLayers(reply.layers)
  const all = lookups ? lookupsOf(lookups) : 0
  return (
    <section className="cards" aria-label="This conversation">
      <Card title="Context">
        <p className="figure">
          {contextCleared ? '–' : whole(perf.context_used)} <small>of {whole(init.config.max_context)} tokens</small>
        </p>
        <div className="meter" aria-hidden="true"><span style={{ width: `${Math.min(1, context) * 100}%` }} /></div>
        <p className="note">
          {reading === null ? 'No prompt read yet' : `Prompt read at ${fixed(reading, 0)} tok/s`}
          {state === 'idle' && reading !== null && ', on average'}
        </p>
      </Card>
      <Card title={`Where ${reply?.running ? 'this' : 'the last'} reply's experts were`}>
        {lookups && all > 0 ? (
          <ShareBar label="Expert lookups" format={percent} parts={[
            { name: 'In memory', value: lookups.exactHits / all, tone: 'one' },
            { name: 'HotRod stand-in', value: lookups.standIns / all, tone: 'two' },
            { name: 'Read from the SSD', value: lookups.misses / all, tone: 'three' },
          ]} />
        ) : <p className="note">Send a message and this fills in.</p>}
      </Card>
      <Card title={`Read from the SSD since ${ssdFrom === null ? 'the model loaded' : 'the reset'}`}>
        <p className="figure">{fixed(inGB(read), 1)} <small>GB</small></p>
        <p className="note">
          Now {whole(inMB(perf.ssd_demand_bytes_per_sec))} MB/s on demand
          and {whole(inMB(perf.ssd_prefetch_bytes_per_sec))} MB/s read ahead
        </p>
      </Card>
    </section>
  )
}

export function Card({ title, children, className = '' }: { title: string; children: ReactNode; className?: string }) {
  return <section className={`card ${className}`}><h2>{title}</h2>{children}</section>
}
