// The Mac's own readings, which only the app has: `/mac` is answered by the
// window the page is in (sources/StowawayApp/Core/MacWatch.swift). A field that
// is missing was not measured.

export interface MacMoment {
  ts_ms: number
  mac_used_bytes?: number
  mac_available_bytes?: number
  swap_used_bytes?: number
  pressure?: 'normal' | 'warning' | 'critical'
  pressure_percent?: number
  thermal_level?: string
  cpu_temp_c?: number
  gpu_temp_c?: number
  cpu_power_w?: number
  gpu_power_w?: number
}

export interface ServerReading {
  port: number
  model_id?: string
  target_bytes?: number
  prompt_cache_bytes?: number
  vision_bytes?: number
  other_bytes?: number
}

export interface MacReadings {
  ram_bytes: number
  /** `elsewhere`: another program, such as Stowaway Monitor, records already. */
  recording: 'on' | 'off' | 'elsewhere' | 'failed'
  /** The last ten minutes, oldest first. */
  moments: MacMoment[]
  servers: ServerReading[]
}

export const MAC_EVERY_MS = 5_000

/** The port of a server on this Mac; null for one elsewhere. */
export function localPort(streamURL: string): number | null {
  try {
    const { hostname, port, protocol } = new URL(streamURL)
    if (!['127.0.0.1', 'localhost', '[::1]'].includes(hostname)) return null
    return Number(port) || (protocol === 'https:' ? 443 : 80)
  } catch {
    return null
  }
}

export async function askMac(port: number | null, signal: AbortSignal): Promise<MacReadings | null> {
  const response = await fetch(port === null ? '/mac' : `/mac?port=${port}`, { signal })
  return response.ok ? await response.json() as MacReadings : null
}

/** 0.01 GB, the least the bar's figures can say. */
const SMALLEST_PART = 10_737_419

/** Memory the stream does not break down, for the bar. */
export const extraParts = ({ prompt_cache_bytes = 0, vision_bytes = 0, other_bytes = 0 }: ServerReading) => [
  { id: 'prompt-cache', name: 'Prompt cache', size: prompt_cache_bytes },
  { id: 'other', name: 'Everything else', size: Math.max(0, vision_bytes + other_bytes) },
].filter((part) => part.size >= SMALLEST_PART)

export const HEAT: Record<string, { label: string; tone: 'good' | 'warning' | 'critical'; meaning: string }> = {
  nominal: { label: 'Normal', tone: 'good', meaning: 'Running at full speed' },
  moderate: { label: 'Warm', tone: 'warning', meaning: 'macOS may slow the chip a little' },
  heavy: { label: 'Hot', tone: 'critical', meaning: 'macOS is slowing the chip' },
  trapping: { label: 'Very hot', tone: 'critical', meaning: 'macOS is slowing the chip a lot' },
  sleeping: { label: 'Too hot', tone: 'critical', meaning: 'macOS is about to put the Mac to sleep' },
}

export const RECORDING: Record<MacReadings['recording'], string> = {
  on: 'Recorded while a model server runs',
  off: 'Not recorded',
  elsewhere: 'Another program is recording these',
  failed: 'Recording failed; trying again',
}
