import { useEffect, useState } from 'react'
import { whole } from './format.ts'
import { fileStem, layersCSV, readingsCSV, recordingJSON, seconds, type Recording } from './recording.ts'

const clock = (total: number) =>
  `${Math.floor(total / 60)}:${String(Math.floor(total % 60)).padStart(2, '0')}`

export function RecordButton({ recording, ready, onStart, onStop }: {
  recording: Recording | null; ready: boolean; onStart: () => void; onStop: () => void
}) {
  return recording?.running ? (
    <button className="record on" onClick={onStop}>
      <span aria-hidden="true">■</span> Stop {clock(seconds(recording))}
    </button>
  ) : (
    <button className="record" onClick={onStart} disabled={!ready || recording !== null}
      title={recording ? 'Save or discard the last recording first' : 'Keeps every reading until you stop, to save as a file'}>
      <span aria-hidden="true">●</span> Record
    </button>
  )
}

function save(name: string, type: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  // The browser reads the blob after the click has returned.
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}

/** A finished recording: what it holds, and the files it can be saved as. */
export function RecordingPanel({ recording, onDiscard }: { recording: Recording; onDiscard: () => void }) {
  const [saved, setSaved] = useState(false)
  const { ticks, init, ended } = recording
  useEffect(() => {
    if (saved || ticks.length === 0) return
    const warn = (event: BeforeUnloadEvent) => event.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [saved, ticks.length])

  const stem = fileStem(recording)
  const file = (suffix: string, type: string, text: () => string) => () => {
    save(`${stem}${suffix}`, type, text())
    setSaved(true)
  }
  return (
    <section className="panel recording" aria-label="Recording">
      <p>
        <b>{whole(ticks.length)} readings</b> over {clock(seconds(recording))}
        <span className="muted"> of {init.model.name || 'no model'}{ended && `. Stopped because ${ended}`}</span>
      </p>
      {ticks.length > 0 && (
        <>
          <button onClick={file('.csv', 'text/csv', () => readingsCSV(recording))}
            title="One row per reading, layers added up, with the model and its settings">Save CSV</button>
          <button onClick={file('-layers.csv', 'text/csv', () => layersCSV(recording))}
            title="One row per layer for every reading">Save layers CSV</button>
          <button onClick={file('.json', 'application/json', () => recordingJSON(recording))}
            title="Everything, as the server sent it">Save JSON</button>
        </>
      )}
      <button className="plain" onClick={onDiscard}>{saved || ticks.length === 0 ? 'Close' : 'Discard'}</button>
    </section>
  )
}
