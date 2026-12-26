import { useEffect, useMemo, useState } from 'react'
import type { MacMoment } from './mac.ts'
import { recordMac as addMac, startRecording, stopRecording } from './recording.ts'
import { emptyFeed, withGap, withInit, withReset, withTick, type Feed } from './telemetry.ts'

export type Connection = 'connected' | 'reconnecting' | 'offline'

/** A tick comes at least every 2 s, so this much silence is a dead link. */
const SILENCE_MS = 10_000
const RETRY_MS = [500, 1_000, 2_000, 4_000]
const RETRY_MAX_MS = 5_000

/**
 * Follows the stream at `url`. The reconnecting is done here and not left to
 * EventSource, which gives up for good on an error status (a server still
 * starting behind a proxy) and never notices a link that went quiet (a Mac
 * that slept, a dropped tunnel).
 */
export function useTelemetry(url: string): {
  feed: Feed
  connection: Connection
  startRecording: (mac?: readonly MacMoment[]) => void
  stopRecording: () => void
  discardRecording: () => void
  recordMac: (moments: readonly MacMoment[]) => void
  reset: (stopping: boolean) => void
} {
  const [feed, setFeed] = useState<Feed>(emptyFeed)
  const [connection, setConnection] = useState<Connection>('reconnecting')

  useEffect(() => {
    let source: EventSource | undefined
    let retry: ReturnType<typeof setTimeout> | undefined
    let silence: ReturnType<typeof setTimeout> | undefined
    let failures = 0

    const heard = () => {
      clearTimeout(silence)
      silence = setTimeout(lost, SILENCE_MS)
    }
    const lost = () => {
      source?.close()
      clearTimeout(silence)
      clearTimeout(retry)
      setFeed(withGap)
      const wait = RETRY_MS[failures] ?? RETRY_MAX_MS
      failures += 1
      setConnection(failures > RETRY_MS.length ? 'offline' : 'reconnecting')
      retry = setTimeout(open, wait)
    }
    const open = () => {
      heard()
      source = new EventSource(url)
      source.onerror = lost
      source.addEventListener('init', (event: MessageEvent<string>) => {
        heard()
        let parsed: Parameters<typeof withInit>[1]
        try { parsed = JSON.parse(event.data) } catch { return }
        failures = 0
        setConnection('connected')
        setFeed((feed) => withInit(feed, parsed))
      })
      source.addEventListener('tick', (event: MessageEvent<string>) => {
        heard()
        let parsed: Parameters<typeof withTick>[1]
        try { parsed = JSON.parse(event.data) } catch { return }
        setFeed((feed) => withTick(feed, parsed))
      })
    }
    const retryNow = () => {
      if (source?.readyState === EventSource.OPEN) return
      source?.close()
      clearTimeout(retry)
      open()
    }

    setFeed(({ recording }) => ({
      ...emptyFeed,
      recording: recording && stopRecording(recording, 'the server address changed'),
    }))
    setConnection('reconnecting')
    open()
    window.addEventListener('online', retryNow)
    return () => {
      window.removeEventListener('online', retryNow)
      source?.close()
      clearTimeout(retry)
      clearTimeout(silence)
    }
  }, [url])

  const actions = useMemo(() => ({
    startRecording: (mac?: readonly MacMoment[]) =>
      setFeed((feed) => ({ ...feed, recording: feed.init && startRecording(feed.init, mac) })),
    stopRecording: () =>
      setFeed((feed) => ({ ...feed, recording: feed.recording && stopRecording(feed.recording) })),
    discardRecording: () => setFeed((feed) => ({ ...feed, recording: null })),
    recordMac: (moments: readonly MacMoment[]) =>
      setFeed((feed) => {
        if (!feed.recording?.running) return feed
        const next = addMac(feed.recording, moments)
        return next === feed.recording ? feed : { ...feed, recording: next }
      }),
    reset: (stopping: boolean) => setFeed((feed) => withReset(feed, stopping)),
  }), [])

  return { feed, connection, ...actions }
}
