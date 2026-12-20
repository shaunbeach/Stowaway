import { memo, useEffect, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { ask, emptyReply, type ChatReply } from './chat.ts'
import { fixed, whole } from './format.ts'

/**
 * Sends one prompt to the server this page came from and shows the reply as it
 * is written. Memoized, as the page around it changes several times a second.
 */
export const PromptPanel = memo(function PromptPanel({ model, elsewhere }: {
  model: string
  /** The page shows another server, which only takes prompts from its own page. */
  elsewhere: boolean
}) {
  const [prompt, setPrompt] = useState('')
  const [thinking, setThinking] = useState(true)
  const [reply, setReply] = useState<ChatReply | null>(null)
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [])

  const running = reply !== null && reply.ended === null
  const ready = !elsewhere && model !== '' && prompt.trim() !== ''
  const send = () => {
    if (running || !ready) return
    const abort = new AbortController()
    request.current = abort
    setReply(emptyReply)
    void ask({ model, prompt, thinking, signal: abort.signal }, setReply)
  }
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (running) request.current?.abort()
    else send()
  }
  const keyDown = (event: KeyboardEvent) => {
    if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    send()
  }

  return (
    <section className="panel prompt" aria-label="Prompt">
      <form onSubmit={submit}>
        <textarea rows={1} value={prompt} onChange={(event) => setPrompt(event.target.value)} onKeyDown={keyDown}
          disabled={elsewhere} aria-label="Prompt"
          placeholder={elsewhere
            ? 'Prompts go to the server this page came from. Clear the address above, or open the other server\'s own page.'
            : 'Type a prompt. Enter sends it, Shift+Enter starts a new line.'} />
        <div className="send">
          <label title="Off: the model answers at once, without thinking first.">
            <input type="checkbox" checked={thinking} onChange={(event) => setThinking(event.target.checked)} /> Thinking
          </label>
          <button className="go" disabled={!running && !ready}>{running ? '■ Stop' : 'Send'}</button>
        </div>
      </form>
      {reply && <Reply reply={reply} onClose={running ? undefined : () => setReply(null)} />}
    </section>
  )
})

const LEAST_PX = 100
const MOST_PX = 360
/** The line under the reply, and the paddings. */
const BELOW_PX = 52

function Reply({ reply, onClose }: { reply: ChatReply; onClose?: () => void }) {
  const box = useRef<HTMLDivElement>(null)
  const height = useRef(0)
  const { thinking, text, ended, error, timings } = reply
  // As tall as the window has room for under the map, within reason.
  const [room, setRoom] = useState(LEAST_PX)
  useLayoutEffect(() => {
    const measure = () => {
      const top = (box.current?.getBoundingClientRect().top ?? 0) + window.scrollY
      setRoom(Math.min(MOST_PX, Math.max(LEAST_PX, window.innerHeight - top - BELOW_PX)))
    }
    measure()
    window.addEventListener('resize', measure)
    return () => window.removeEventListener('resize', measure)
  }, [])
  // Follows the writing, unless the reader has scrolled up from the end.
  useEffect(() => {
    const { current } = box
    if (!current) return
    if (current.scrollTop + current.clientHeight >= height.current - 4) current.scrollTop = current.scrollHeight
    height.current = current.scrollHeight
  }, [thinking, text])

  const status = ended === null
    ? (text ? 'Writing…' : thinking ? 'Thinking…' : 'Reading the prompt…')
    : { done: 'Done', length: 'Stopped at the length limit', stopped: 'Stopped', failed: 'Failed' }[ended]
  return (
    <>
      <div className="answer" ref={box} style={{ maxHeight: room }} tabIndex={0} role="region" aria-label="Reply">
        {thinking && <p className="thinking">{thinking}</p>}
        {text && <p>{text}</p>}
        {error && <p className="alert">{error}</p>}
        {!thinking && !text && !error && <p className="muted">{status}</p>}
      </div>
      <div className="answer-foot">
        <span className="muted" role="status">
          {status}
          {timings && `. ${whole(timings.predicted_n)} tokens at ${fixed(timings.predicted_per_second, 1)} tok/s, the first after ${fixed(timings.ttft_ms / 1000, 1)} s`}
        </span>
        {onClose && <button className="plain" onClick={onClose}>Close</button>}
      </div>
    </>
  )
}
