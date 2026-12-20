// One prompt, one streamed reply, over the server's Chat Completions API.

export interface ChatReply {
  thinking: string
  text: string
  /** Null while it is being written. */
  ended: 'done' | 'length' | 'stopped' | 'failed' | null
  error: string | null
  timings: { predicted_n: number; predicted_per_second: number; ttft_ms: number } | null
}

export const emptyReply: ChatReply = { thinking: '', text: '', ended: null, error: null, timings: null }

/** Splits what has arrived into whole `data:` payloads and the unfinished rest. */
export function takeFrames(buffer: string): { frames: string[]; rest: string } {
  const parts = buffer.split('\n\n')
  const rest = parts.pop() ?? ''
  return { frames: parts.filter((part) => part.startsWith('data: ')).map((part) => part.slice(6)), rest }
}

export function withFrame(reply: ChatReply, frame: string): ChatReply {
  if (frame === '[DONE]') return reply
  const { choices, error, timings } = JSON.parse(frame)
  if (error) return { ...reply, ended: 'failed', error: error.message ?? 'The server reported an error.' }
  const choice = choices?.[0]
  if (!choice) return reply
  return {
    ...reply,
    thinking: reply.thinking + (choice.delta?.reasoning_content ?? ''),
    text: reply.text + (choice.delta?.content ?? ''),
    ended: choice.finish_reason ? (choice.finish_reason === 'length' ? 'length' : 'done') : reply.ended,
    timings: timings ?? reply.timings,
  }
}

/** Sends `prompt` to the server this page came from. Never throws. */
export async function ask(
  { model, prompt, thinking, signal }: { model: string; prompt: string; thinking: boolean; signal: AbortSignal },
  show: (reply: ChatReply) => void,
): Promise<void> {
  let reply = emptyReply
  const end = (ended: 'stopped' | 'failed', error: string | null = null) => show({ ...reply, ended, error })
  try {
    const response = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        model,
        stream: true,
        messages: [{ role: 'user', content: prompt }],
        // Left out, the server's own thinking level applies.
        ...(thinking ? {} : { chat_template_kwargs: { enable_thinking: false } }),
      }),
      signal,
    })
    if (!response.ok || !response.body) {
      const said = await response.json().catch(() => null)
      return end('failed', said?.error?.message ?? `The server answered ${response.status}.`)
    }
    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      const { frames, rest } = takeFrames(buffer + decoder.decode(value, { stream: true }))
      buffer = rest
      reply = frames.reduce(withFrame, reply)
      show(reply)
    }
    if (reply.ended === null) end('failed', 'The server closed the connection before the reply was finished.')
  } catch (error) {
    if (signal.aborted) end('stopped')
    else end('failed', error instanceof TypeError ? 'The connection to the server was lost.' : String(error))
  }
}
