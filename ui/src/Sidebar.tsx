import { useState, type FormEvent, type ReactNode } from 'react'
import { inApp } from './place.ts'
import { telemetryURL, type Feed } from './telemetry.ts'
import type { Connection } from './useTelemetry.ts'

export type PageName = 'live' | 'layers' | 'requests'

const icon = (path: ReactNode) => (
  <svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.6"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{path}</svg>
)

const ENTRIES: Record<PageName, { label: string; icon: ReactNode }> = {
  live: { label: 'Live', icon: icon(<path d="M2.5 10.5h3l2.2-6 4 11 2.3-5h3.5" />) },
  layers: {
    label: 'Layers',
    icon: icon(<><path d="m10 3 7 3.6-7 3.6-7-3.6z" /><path d="m3 10.2 7 3.6 7-3.6" /><path d="m3 13.6 7 3.4 7-3.4" /></>),
  },
  requests: {
    label: 'Requests',
    icon: icon(<><path d="M7.5 5h9.5M7.5 10h9.5M7.5 15h9.5" /><path d="M3.2 5h.01M3.2 10h.01M3.2 15h.01" strokeWidth="2.4" /></>),
  },
}

const CONNECTION = {
  connected: { icon: '●', label: 'Connected' },
  reconnecting: { icon: '◐', label: 'Looking for a server' },
  offline: { icon: '○', label: 'No server running' },
}

export function Sidebar({ pages, page, onShow, feed, connection, server, onServerChange }: {
  pages: PageName[]
  page: PageName
  onShow: (page: PageName) => void
  feed: Feed
  connection: Connection
  server: string
  onServerChange: (typed: string) => void
}) {
  const [editing, setEditing] = useState(false)
  const state = feed.ticks.at(-1)?.state
  const status = CONNECTION[connection]
  return (
    <aside className="sidebar">
      <p className="brand">
        <svg viewBox="0 0 16 16" width="20" height="20" aria-hidden="true">
          <rect width="16" height="16" rx="3.6" className="brand-back" />
          <path d="M3.5 4.2h9v1.9h-9zM3.5 7.1h6.4V9H3.5zM3.5 10h3.8v1.9H3.5z" fill="#fff" />
        </svg>
        Stowaway
      </p>
      <nav aria-label="Pages">
        {pages.map((name, index) => (
          <button key={name} aria-current={page === name ? 'page' : undefined} onClick={() => onShow(name)}
            title={inApp ? `⌘${index + 1}` : undefined}>
            {ENTRIES[name].icon}
            {ENTRIES[name].label}
            {name === 'live' && connection === 'connected' && state !== undefined && state !== 'idle' && (
              <span className="pulse" role="img" aria-label="working" />
            )}
          </button>
        ))}
      </nav>
      <div className="server">
        {editing && <ServerField server={server} onChange={(typed) => { onServerChange(typed); setEditing(false) }} />}
        <button className="server-status" aria-expanded={editing} onClick={() => setEditing(!editing)}
          title="Change which server is shown">
          <span className={`link ${connection}`} aria-hidden="true">{status.icon}</span>
          <span role="status">
            {status.label}
            <small>{server || (inApp ? '127.0.0.1:8081' : 'this server')}</small>
          </span>
        </button>
      </div>
    </aside>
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
      <label htmlFor="server-address">Server address</label>
      <input id="server-address" autoFocus value={typed} onChange={(event) => setTyped(event.target.value)}
        placeholder={inApp ? '127.0.0.1:8081' : 'this server'} aria-invalid={!valid}
        title={inApp ? 'A Stowaway\'s address. Empty: port 8081 of this Mac.'
          : 'Another Stowaway\'s address, such as 127.0.0.1:8082. Empty: the server this page came from.'}
        spellCheck={false} autoCapitalize="off" autoCorrect="off" />
      <button className="go" disabled={!valid}>{valid ? 'Connect' : 'Not an address'}</button>
    </form>
  )
}
