import { useState, type FormEvent, type ReactNode } from 'react'
import { fixed, inMB, whole } from './format.ts'
import { ssdBytesTotal, telemetryURL, type Feed, type TelemetryInit, type TelemetryTick } from './telemetry.ts'
import { writingSpeed } from './totals.ts'
import type { Connection } from './useTelemetry.ts'

const CONNECTION = {
  connected: { icon: '●', label: 'Connected' },
  reconnecting: { icon: '◐', label: 'Reconnecting' },
  offline: { icon: '○', label: 'Offline' },
}

interface Props {
  feed: Feed
  connection: Connection
  server: string
  onServerChange: (typed: string) => void
  /** The record and reset buttons. */
  children: ReactNode
}

export function StatusBar({ feed, connection, server, onServerChange, children }: Props) {
  const { init } = feed
  const tick = feed.ticks.at(-1)
  const budget = init?.config.hotrod_budget ?? null
  const { icon, label } = CONNECTION[connection]
  return (
    <header>
      <div className="identity">
        <h1>{init ? init.model.name || 'No model loaded' : 'Stowaway'}</h1>
        {init && (
          <>
            <span className="badge">{init.model.architecture}</span>
            <span className="badge">HotRod {budget ?? 'off'}</span>
            <span className="badge">Elastic slots {init.config.elastic_slots ? 'on' : 'off'}</span>
          </>
        )}
        <div className="connection">
          {children}
          <ServerField server={server} onChange={onServerChange} />
          <span className={`link ${connection}`} role="status">
            <span aria-hidden="true">{icon}</span> {label}
          </span>
        </div>
      </div>
      {init && tick && <Readings feed={feed} init={init} tick={tick} />}
    </header>
  )
}

function Readings({ feed, init, tick }: { feed: Feed; init: TelemetryInit; tick: TelemetryTick }) {
  const { reply, contextCleared, ssdFrom } = feed
  const { perf, state } = tick
  // An idle server frees the model, and then has no layers to read.
  const unloaded = state === 'idle' && init.model.num_layers > 0 && tick.layers.active_slots.length === 0
  // Like the layer map: live during a reply, and its averages after it.
  const writing = state === 'decoding' ? perf.tok_per_sec
    : state === 'idle' && reply ? writingSpeed(reply) : null
  const reading = state === 'idle' ? reply?.promptPerSecond ?? null : perf.prompt_tok_per_sec || null
  const ssdTotal = ssdBytesTotal(tick) - (ssdFrom ?? 0)
  const average = state === 'idle' && reply ? ', average' : ''
  const context = init.config.max_context > 0 && !contextCleared ? perf.context_used / init.config.max_context : 0
  return (
    <dl className="readings">
      <div className="state-cell">
        <dt>State</dt>
        <dd>
          <span className={`state ${state}`}
            title={unloaded ? 'The model was unloaded to free its memory. The next message loads it again.' : undefined}>
            {unloaded ? 'unloaded' : state}
          </span>
        </dd>
      </div>
      <Reading label={`tok/s${average}`} value={writing === null ? '–' : fixed(writing, 1)} quiet={!writing} />
      <Reading label={`Prompt tok/s${average}`} value={reading === null ? '–' : fixed(reading, 1)}
        quiet={reading === null || state === 'decoding'} />
      <div className="context">
        <dt>Context</dt>
        <dd className={contextCleared ? 'quiet' : undefined}>
          {contextCleared ? '–' : whole(perf.context_used)} <small>/ {whole(init.config.max_context)}</small>
          <span className="meter" aria-hidden="true">
            <span style={{ width: `${Math.min(1, context) * 100}%` }} />
          </span>
        </dd>
      </div>
      <Reading label="SSD on demand" value={whole(inMB(perf.ssd_demand_bytes_per_sec))} unit="MB/s"
        quiet={perf.ssd_demand_bytes_per_sec === 0} />
      <Reading label="SSD read ahead" value={whole(inMB(perf.ssd_prefetch_bytes_per_sec))} unit="MB/s"
        quiet={perf.ssd_prefetch_bytes_per_sec === 0} />
      <Reading label={`SSD total since ${ssdFrom === null ? 'load' : 'reset'}`} value={whole(inMB(ssdTotal))}
        unit="MB" quiet={ssdTotal === 0} />
    </dl>
  )
}

function Reading({ label, value, unit, quiet }: {
  label: string; value: string; unit?: string; quiet?: boolean
}) {
  return (
    <div>
      <dt>{label}</dt>
      <dd className={quiet ? 'quiet' : undefined}>{value}{unit && <small> {unit}</small>}</dd>
    </div>
  )
}

function ServerField({ server, onChange }: { server: string; onChange: (typed: string) => void }) {
  const [typed, setTyped] = useState(server)
  const valid = telemetryURL(typed) !== null
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (valid) onChange(typed.trim())
  }
  return (
    <form onSubmit={submit}>
      <input value={typed} onChange={(event) => setTyped(event.target.value)}
        placeholder="this server" aria-label="Server address" aria-invalid={!valid}
        title="Another Stowaway's address, such as 127.0.0.1:8082. Empty: the server this page came from."
        spellCheck={false} autoCapitalize="off" autoCorrect="off" />
      {typed.trim() !== server && <button disabled={!valid}>{valid ? 'Connect' : 'Not a URL'}</button>}
    </form>
  )
}
