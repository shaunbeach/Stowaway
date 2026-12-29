import { Component, useEffect, useRef, useState, type ReactNode } from 'react'
import { ComparePage } from './ComparePage.tsx'
import { EngineBayPage } from './EngineBayPage.tsx'
import { ExplorePage } from './ExplorePage.tsx'
import { LayersPage } from './LayersPage.tsx'
import { LivePage } from './LivePage.tsx'
import { useMac } from './MacCards.tsx'
import { RequestsPage } from './RequestsPage.tsx'
import { TrendsPage } from './TrendsPage.tsx'
import { Sidebar, type PageName } from './Sidebar.tsx'
import { localPort } from './mac.ts'
import { DEFAULT_SERVER, hasHistory, inApp } from './place.ts'
import type { SetupFacts } from './trends.ts'
import { telemetryURL } from './telemetry.ts'
import { useTelemetry } from './useTelemetry.ts'

const SERVER_KEY = 'stowaway.server'
const PAGE_KEY = 'stowaway.page'
/** The pages of live readings. The others show records, which need no server. */
const LIVE_PAGES: PageName[] = ['live', 'layers']
const PAGES: PageName[] = hasHistory ? [...LIVE_PAGES, 'requests', 'trends', 'compare', 'explore', 'engine'] : [...LIVE_PAGES, 'engine']

const known = (name: string | null) => PAGES.find((page) => page === name) ?? 'live'

class ErrorBoundary extends Component<{ children: ReactNode }, { error: string | null }> {
  state: { error: string | null } = { error: null }
  static getDerivedStateFromError(error: Error) { return { error: error.message || 'Unexpected UI error.' } }
  render() {
    if (this.state.error) {
      return (
        <section className="card empty" role="alert">
          <h2>Something went wrong</h2>
          <p className="note">{this.state.error}</p>
          <button onClick={() => this.setState({ error: null })}>Try again</button>
        </section>
      )
    }
    return this.props.children
  }
}

export function App() {
  const [server, setServer] = useState(() => localStorage.getItem(SERVER_KEY) ?? '')
  const [page, setPage] = useState<PageName>(() => known(localStorage.getItem(PAGE_KEY)))
  const [engineLoaded, setEngineLoaded] = useState(() => page === 'engine')
  const streamURL = telemetryURL(server || DEFAULT_SERVER) ?? '/v1/telemetry'
  const { feed, connection, startRecording, stopRecording, discardRecording, recordMac, reset } = useTelemetry(streamURL)
  const mac = useMac(page === 'live' || (feed.recording?.running ?? false), localPort(streamURL))
  useEffect(() => {
    if (mac && feed.recording?.running) recordMac(mac.moments)
  }, [mac, feed.recording?.running, recordMac])
  const writing = useRef(false)
  // The history has something new once a reply has ended.
  const running = feed.reply?.running ?? false
  const [replies, setReplies] = useState(0)
  useEffect(() => { if (!running) setReplies((count) => count + 1) }, [running])

  // Each time Explore sends someone to a setup's requests, that page starts afresh.
  const [sent, setSent] = useState<{ to: SetupFacts | null; times: number }>({ to: null, times: 0 })

  const show = (name: PageName) => {
    localStorage.setItem(PAGE_KEY, name)
    if (name === 'engine') setEngineLoaded(true)
    setPage(name)
  }
  // The app's View menu.
  useEffect(() => {
    const asked = (event: Event) => show(known((event as CustomEvent<string>).detail))
    window.addEventListener('stowaway:show', asked)
    return () => window.removeEventListener('stowaway:show', asked)
  }, [])

  const changeServer = (typed: string) => {
    if (typed === '') localStorage.removeItem(SERVER_KEY)
    else localStorage.setItem(SERVER_KEY, typed)
    setServer(typed)
  }

  // A page out of sight keeps its prompt and its choices, but draws no readings:
  // the model needs this Mac's processor more.
  return (
    <div className="shell">
      <Sidebar pages={PAGES} page={page} onShow={show} feed={feed} connection={connection}
        server={server} onServerChange={changeServer} />
      <main className={connection === 'connected' || !LIVE_PAGES.includes(page) ? undefined : 'stale'}>
        <ErrorBoundary>
        <div className="page" hidden={page !== 'live'}>
          <LivePage shown={page === 'live'} streamURL={streamURL} feed={feed} connection={connection} mac={mac} writing={writing}
            recording={{ start: () => startRecording(mac?.moments), stop: stopRecording, discard: discardRecording }} onReset={reset}
            prompt={inApp ? null : { elsewhere: new URL(streamURL, location.href).origin !== location.origin }}
            onHistory={hasHistory ? () => show('requests') : null} />
        </div>
        <div className="page" hidden={page !== 'layers'}>
          <LayersPage shown={page === 'layers'} feed={feed} connection={connection} onHistory={hasHistory ? () => show('requests') : null} />
        </div>
        {hasHistory && (
          <div className="page" hidden={page !== 'requests'}>
            <RequestsPage key={sent.times} of={sent.to} news={replies} shown={page === 'requests'} />
          </div>
        )}
        {hasHistory && (
          <div className="page" hidden={page !== 'trends'}><TrendsPage news={replies} shown={page === 'trends'} /></div>
        )}
        {hasHistory && (
          <div className="page" hidden={page !== 'compare'}><ComparePage news={replies} shown={page === 'compare'} /></div>
        )}
        {hasHistory && (
          <div className="page" hidden={page !== 'explore'}>
            <ExplorePage news={replies} shown={page === 'explore'}
              onSetup={(to) => { setSent(({ times }) => ({ to, times: times + 1 })); show('requests') }} />
          </div>
        )}
        {engineLoaded && (
          <div className="page" hidden={page !== 'engine'}>
            <EngineBayPage shown={page === 'engine'} news={replies} feed={feed} connection={connection} mac={mac} />
          </div>
        )}
        </ErrorBoundary>
      </main>
    </div>
  )
}
