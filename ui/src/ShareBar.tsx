import type { Part } from './history.ts'

/** One whole, split into its parts, each named with its value underneath. */
export function ShareBar({ parts, format, label }: {
  parts: Part[]; format: (value: number) => string; label: string
}) {
  const sum = parts.reduce((total, part) => total + part.value, 0)
  const text = parts.map((part) => `${part.name} ${format(part.value)}`).join(', ')
  return (
    <div className="share">
      <div className="share-bar" role="img" aria-label={`${label}: ${text || 'nothing yet'}`}>
        {parts.map((part) => part.value > 0 && (
          <span key={part.name} className={`tone-${part.tone}`} style={{ flexGrow: part.value / sum }}
            title={`${part.name}: ${format(part.value)}`} />
        ))}
      </div>
      <ul>
        {parts.map((part) => (
          <li key={part.name}><i className={`tone-${part.tone}`} />{part.name}<b>{format(part.value)}</b></li>
        ))}
      </ul>
    </div>
  )
}
