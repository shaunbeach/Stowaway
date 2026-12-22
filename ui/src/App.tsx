import { useEffect, useRef, useState } from 'react'
import { ComparePage } from './ComparePage.tsx'
import { LayersPage } from './LayersPage.tsx'
import { LivePage } from './LivePage.tsx'
import { RequestsPage } from './RequestsPage.tsx'
import { TrendsPage } from './TrendsPage.tsx'
import { Sidebar, type PageName } from './Sidebar.tsx'
import { DEFAULT_SERVER, hasHistory, inApp } from './place.ts'
import { telemetryURL } from './telemetry.ts'
import { useTelemetry } from './useTelemetry.ts'

const SERVER_KEY = 'stowaway.server'
const PAGE_KEY = 'stowaway.page'
const PAGES: PageName[] = hasHistory ? ['live', 'layers', 'requests', 'trends', 'compare'] : ['live', 'layers']

const known = (name: string | null) => PAGES.find((page) => page === name) ?? 'live'

export function App() {
  const [server, setServer] = useState(() => localStorage.getItem(SERVER_KEY) ?? '')
  const [page, setPage] = useState<PageName>(() => known(localStorage.getItem(PAGE_KEY)))
  const streamURL = telemetryURL(server || DEFAULT_SERVER) ?? '/v1/telemetry'
  const { feed, connection, startRecording, stopRecording, discardRecording, reset } = useTelemetry(streamURL)
  const writing = useRef(false)
  // The history has something new once a reply has ended.
  const running = feed.reply?.running ?? false
  const [replies, setReplies] = useState(0)
  useEffect(() => { if (!running) setReplies((count) => count + 1) }, [running])

  const show = (name: PageName) => {
    localStorage.setItem(PAGE_KEY, name)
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
      <main className={connection === 'connected' ? undefined : 'stale'}>
        <div className="page" hidden={page !== 'live'}>
          <LivePage shown={page === 'live'} streamURL={streamURL} feed={feed} connection={connection} writing={writing}
            recording={{ start: startRecording, stop: stopRecording, discard: discardRecording }} onReset={reset}
            prompt={inApp ? null : { elsewhere: new URL(streamURL, location.href).origin !== location.origin }}
            onHistory={hasHistory ? () => show('requests') : null} />
        </div>
        <div className="page" hidden={page !== 'layers'}>
          <LayersPage shown={page === 'layers'} feed={feed} connection={connection} onHistory={hasHistory ? () => show('requests') : null} />
        </div>
        {hasHistory && (
          <div className="page" hidden={page !== 'requests'}>
            <RequestsPage news={replies} shown={page === 'requests'} />
          </div>
        )}
        {hasHistory && (
          <div className="page" hidden={page !== 'trends'}><TrendsPage news={replies} shown={page === 'trends'} /></div>
        )}
        {hasHistory && (
          <div className="page" hidden={page !== 'compare'}><ComparePage news={replies} shown={page === 'compare'} /></div>
        )}
      </main>
    </div>
  )
}
