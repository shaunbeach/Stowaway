import type { Feed } from './telemetry.ts'
import type { Connection } from './useTelemetry.ts'

/** Stands where the readings go until there are some. */
export function NoServer({ feed, connection, onHistory }: {
  feed: Feed; connection: Connection; onHistory: (() => void) | null
}) {
  const [title, text] = feed.otherVersion !== null
    ? ['Another version', `This server sends its live readings in version ${feed.otherVersion}, which this page cannot show. Install the app and the server from the same version.`]
    : connection === 'connected'
      ? ['Waiting for the first reading…', 'The server has answered. This takes a moment.']
      : connection === 'offline'
        ? ['No model is running', 'Start one and this page comes alive by itself.']
        : ['Looking for a server…', 'This page keeps trying.']
  return (
    <section className="empty">
      <h2>{title}</h2>
      <p>{text}</p>
      {connection === 'offline' && feed.otherVersion === null && <p><code>stowaway</code></p>}
      {connection !== 'connected' && onHistory && <button onClick={onHistory}>See past requests</button>}
    </section>
  )
}
