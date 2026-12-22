import { gb, mb } from './format.ts'
import { extraParts, type ServerReading } from './mac.ts'
import type { TelemetryInit, TelemetryTick } from './telemetry.ts'

const PRESSURE = {
  green: { icon: '✓', label: 'Normal' },
  yellow: { icon: '▲', label: 'Warning' },
  red: { icon: '✕', label: 'Critical' },
}

export function MemoryPanel({ init, tick, firstSwap, server }: {
  init: TelemetryInit; tick: TelemetryTick; firstSwap: number
  /** What only the app knows of: null in a browser. */
  server: ServerReading | null
}) {
  const { memory } = tick
  const { total_ram_bytes: ram, wired_limit_bytes: ceiling } = init.hardware
  const parts = [
    { id: 'pinned', name: 'Always loaded', size: memory.pinned_non_experts_bytes },
    { id: 'experts', name: 'Expert cache', size: memory.expert_cache_bytes },
    { id: 'kv', name: 'Conversation', size: memory.kv_cache_bytes },
    ...(server ? extraParts(server) : []),
  ]
  const sum = parts.reduce((total, part) => total + part.size, 0)
  // The parts leave out scratch memory and the prompt cache, which the
  // process's own figure has: the larger of the two is what must fit.
  const inUse = Math.max(sum, memory.footprint_bytes)
  const scale = Math.max(ram, inUse, ceiling) || 1
  const at = (size: number) => `${(size / scale) * 100}%`
  const room = ceiling - inUse
  const swapping = memory.swap_used_bytes > 0
  const addedSwap = memory.swap_used_bytes - firstSwap
  const pressure = PRESSURE[memory.pressure]

  return (
    <section className="card memory" aria-label="Memory and swap">
      <div className="memory-bar">
        <h2>Memory</h2>
        <div className="plot" role="img"
          aria-label={`${parts.map((p) => `${p.name} ${gb(p.size)}`).join(', ')}. Process total ${gb(memory.footprint_bytes)}. Safe ceiling ${gb(ceiling)} of ${gb(ram)}.`}>
          <div className="ceiling-label" style={{ right: `calc(100% - ${at(ceiling)})` }}>
            Safe ceiling {gb(ceiling)}
          </div>
          <div className="ram-label">{gb(ram)} RAM</div>
          <div className="track">
            <div className="beyond" style={{ left: at(ceiling) }} />
            <div className="parts">
              {parts.map((part) => part.size > 0 && (
                <div key={part.id} className={`part ${part.id}`} style={{ width: at(part.size) }}
                  title={`${part.name}: ${gb(part.size)}`} />
              ))}
            </div>
            <div className="ceiling" style={{ left: at(ceiling) }} />
          </div>
          <div className="process" style={{ left: at(memory.footprint_bytes) }} aria-hidden="true">▲</div>
        </div>
        <ul className="legend">
          {parts.map((part) => (
            <li key={part.id}><i className={part.id} />{part.name} <b>{gb(part.size)}</b></li>
          ))}
          <li><span aria-hidden="true">▲</span> Process total <b>{gb(memory.footprint_bytes)}</b></li>
          {!!server?.target_bytes && <li>Memory target <b>{gb(server.target_bytes)}</b></li>}
          <li className={room < 0 ? 'alert' : undefined}>
            {room < 0 ? '✕ Over the ceiling by' : 'Room to the ceiling'} <b>{gb(Math.abs(room))}</b>
          </li>
        </ul>
      </div>
      <div className={`swap ${swapping ? (memory.pressure === 'red' ? 'critical' : 'warning') : ''}`}>
        <h3>{swapping ? '▲ Swap in use' : 'Swap used'}</h3>
        <p className="figure">{mb(memory.swap_used_bytes)}</p>
        <p className="note">
          Whole Mac{Math.abs(addedSwap) >= 1_048_576 && `, ${addedSwap > 0 ? '+' : '−'}${mb(Math.abs(addedSwap))} since opened or reset`}
        </p>
      </div>
      <div className={`pressure ${memory.pressure}`}>
        <h3>Memory pressure</h3>
        <p className="figure"><span aria-hidden="true">{pressure.icon}</span> {pressure.label}</p>
        <p className="note">Whole Mac</p>
      </div>
    </section>
  )
}
