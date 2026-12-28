import { useState, type FormEvent, type ReactNode } from 'react'
import { inApp } from './place.ts'
import { applyTheme, savedTheme, THEMES, type Theme } from './theme.ts'
import { telemetryURL, type Feed } from './telemetry.ts'
import type { Connection } from './useTelemetry.ts'

export type PageName = 'live' | 'layers' | 'requests' | 'trends' | 'compare' | 'explore' | 'engine'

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
  trends: { label: 'Trends', icon: icon(<><path d="M3 3.5v13h14" /><path d="m6 12.5 3.2-3.6 2.6 2.2L16.5 6" /></>) },
  compare: { label: 'Compare', icon: icon(<path d="M4.5 16.5v-6M8 16.5V7M12 16.5v-4M15.5 16.5v-13" />) },
  explore: { label: 'Explore', icon: icon(<><circle cx="10" cy="10" r="7" /><path d="m13 7-1.8 4.2L7 13l1.8-4.2z" /></>) },
  engine: {
    label: 'Engine Bay',
    icon: icon(<><path d="M10 2.5 16.5 6.2v7.6L10 17.5 3.5 13.8V6.2z" /><path d="M10 17.5V10m0 0 6.5-3.8M10 10 3.5 6.2" /></>),
  },
}

const CONNECTION = {
  connected: { icon: '●', label: 'Connected' },
  reconnecting: { icon: '◐', label: 'Looking for a server' },
  offline: { icon: '○', label: 'Not connected' },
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
      <ThemeSwitch />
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

const THEME_LOOKS: Record<Theme, { label: string; icon: ReactNode }> = {
  auto: { label: 'Like the Mac', icon: icon(<><circle cx="10" cy="10" r="6.5" /><path d="M10 3.5a6.5 6.5 0 0 1 0 13z" fill="currentColor" /></>) },
  light: {
    label: 'Light',
    icon: icon(<><circle cx="10" cy="10" r="3.2" /><path d="M10 2.8v1.4M10 15.8v1.4M2.8 10h1.4M15.8 10h1.4M4.9 4.9l1 1M14.1 14.1l1 1M4.9 15.1l1-1M14.1 5.9l1-1" /></>),
  },
  dark: { label: 'Dark', icon: icon(<path d="M16.4 11.9A6.8 6.8 0 0 1 8.1 3.6a6.8 6.8 0 1 0 8.3 8.3z" />) },
}

function ThemeSwitch() {
  const [theme, setTheme] = useState(savedTheme)
  const choose = (chosen: Theme) => {
    applyTheme(chosen)
    setTheme(chosen)
  }
  return (
    <div className="toggle themes" role="group" aria-label="Appearance">
      {THEMES.map((name) => (
        <button key={name} aria-pressed={theme === name} aria-label={THEME_LOOKS[name].label}
          title={THEME_LOOKS[name].label} onClick={() => choose(name)}>
          {THEME_LOOKS[name].icon}
        </button>
      ))}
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
