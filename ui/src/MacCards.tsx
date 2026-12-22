import { useEffect, useState } from 'react'
import { Card } from './LivePage.tsx'
import { LineChart } from './LineChart.tsx'
import { celsius, fixed, gb, mb } from './format.ts'
import { askMac, HEAT, MAC_EVERY_MS, RECORDING, type MacMoment, type MacReadings } from './mac.ts'
import { inApp } from './place.ts'

/** Asks the app while the page is in view; null in a browser. */
export function useMac(shown: boolean, port: number | null): MacReadings | null {
  const [mac, setMac] = useState<MacReadings | null>(null)
  useEffect(() => {
    if (!shown || !inApp) return
    const abort = new AbortController()
    const look = () => askMac(port, abort.signal).then(setMac, () => { if (!abort.signal.aborted) setMac(null) })
    look()
    const timer = setInterval(look, MAC_EVERY_MS)
    return () => { clearInterval(timer); abort.abort() }
  }, [shown, port])
  return mac
}

const clock = (ts: number) => new Date(ts).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit', second: '2-digit' })

export function MacCards({ mac, withSwap }: {
  mac: MacReadings
  /** Not when the server's own readings, above, have it. */
  withSwap: boolean
}) {
  const now = mac.moments.at(-1)
  if (!now) return null
  const heat = now.thermal_level === undefined ? undefined : HEAT[now.thermal_level]
  // Without macmon there are no temperatures, and so no card for them.
  const measured = mac.moments.some((moment) => moment.gpu_temp_c !== undefined || moment.cpu_temp_c !== undefined)
  return (
    <section aria-label="This Mac">
      <div className="section-head"><h2>This Mac</h2><span className="note">{RECORDING[mac.recording]}</span></div>
      <div className="cards fit">
        {measured && <Temperature moments={mac.moments} now={now} />}
        {heat && (
          <Card title="Heat">
            <p className={`figure heat ${heat.tone}`}><span aria-hidden="true">{heat.tone === 'good' ? '✓' : '▲'}</span> {heat.label}</p>
            <p className="note">{heat.meaning}</p>
            {now.gpu_power_w !== undefined && now.cpu_power_w !== undefined && (
              <dl className="facts">
                <div><dt>GPU power</dt><dd>{fixed(now.gpu_power_w, 1)} W</dd></div>
                <div><dt>CPU power</dt><dd>{fixed(now.cpu_power_w, 1)} W</dd></div>
              </dl>
            )}
          </Card>
        )}
        {now.mac_used_bytes !== undefined && <Memory mac={mac} now={now} withSwap={withSwap} />}
      </div>
    </section>
  )
}

function Temperature({ moments, now }: { moments: MacMoment[]; now: MacMoment }) {
  return (
    <Card title="Temperature">
      <div className="pair">
        {now.gpu_temp_c !== undefined && <p className="figure"><i className="tone-two" />{celsius(now.gpu_temp_c)} <small>GPU</small></p>}
        {now.cpu_temp_c !== undefined && <p className="figure"><i className="tone-one" />{celsius(now.cpu_temp_c)} <small>CPU</small></p>}
      </div>
      <LineChart label="Temperature, last ten minutes" height={74} compact leastSpan={12}
        points={moments.map((moment) => ({ at: moment.ts_ms, label: clock(moment.ts_ms), values: [moment.gpu_temp_c ?? null, moment.cpu_temp_c ?? null] }))}
        series={[{ name: 'GPU', tone: 'two', format: celsius }, { name: 'CPU', tone: 'one', format: celsius }]} />
    </Card>
  )
}

function Memory({ mac, now, withSwap }: { mac: MacReadings; now: MacMoment; withSwap: boolean }) {
  const used = now.mac_used_bytes ?? 0
  const busiest = Math.max(...mac.moments.map((moment) => moment.pressure_percent ?? 0))
  return (
    <Card title="Memory of all programs">
      <p className="figure">{fixed(used / 2 ** 30, 1)} <small>of {fixed(mac.ram_bytes / 2 ** 30, 0)} GB</small></p>
      <div className="meter" aria-hidden="true"><span style={{ width: `${(used / mac.ram_bytes) * 100}%` }} /></div>
      <dl className="facts">
        {now.mac_available_bytes !== undefined && <div><dt>Free to use</dt><dd>{gb(now.mac_available_bytes)}</dd></div>}
        {now.pressure_percent !== undefined && (
          <div><dt>Pressure</dt><dd>{Math.round(now.pressure_percent)}% <span className="note">highest {Math.round(busiest)}%</span></dd></div>
        )}
        {withSwap && now.swap_used_bytes !== undefined && <div><dt>Swap</dt><dd>{mb(now.swap_used_bytes)}</dd></div>}
      </dl>
    </Card>
  )
}
