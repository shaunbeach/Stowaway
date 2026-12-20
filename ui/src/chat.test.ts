import assert from 'node:assert/strict'
import { test } from 'node:test'
import { ask, emptyReply, takeFrames, withFrame, type ChatReply } from './chat.ts'

const chunk = (delta: object, finish: string | null = null, more: object = {}) =>
  `data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }], ...more })}\n\n`

/** Runs `ask` against a server that sends these pieces, however they are cut. */
async function run(pieces: (string | Uint8Array)[], init: ResponseInit = {}, signal = new AbortController().signal) {
  const seen: ChatReply[] = []
  let body = ''
  const encoder = new TextEncoder()
  globalThis.fetch = async (_url, options) => {
    body = String(options!.body)
    return new Response(new ReadableStream({
      start(controller) {
        for (const piece of pieces) controller.enqueue(typeof piece === 'string' ? encoder.encode(piece) : piece)
        controller.close()
      },
    }), init)
  }
  await ask({ model: 'm', prompt: 'hi', thinking: false, signal }, (reply) => seen.push(reply))
  return { last: seen.at(-1)!, sent: JSON.parse(body) }
}

test('frames are taken whole, however the stream was cut', () => {
  assert.deepEqual(takeFrames('data: a\n\ndata: b\n\ndata: c'), { frames: ['a', 'b'], rest: 'data: c' })
  assert.deepEqual(takeFrames(''), { frames: [], rest: '' })
})

test('thinking and answer are kept apart, and the timings come with the end', async () => {
  const timings = { predicted_n: 3, predicted_per_second: 17, ttft_ms: 900 }
  const all = new TextEncoder().encode(
    chunk({ role: 'assistant' }) + chunk({ reasoning_content: 'hm' }) + chunk({ content: 'Zoë ' })
    + chunk({ content: '✓' }) + chunk({}, 'stop', { timings }) + 'data: [DONE]\n\n')
  // One byte at a time also cuts through the accented letters.
  const { last, sent } = await run([...all].map((byte) => new Uint8Array([byte])))
  assert.deepEqual(last, { thinking: 'hm', text: 'Zoë ✓', ended: 'done', error: null, timings })
  assert.deepEqual(sent, {
    model: 'm', stream: true, messages: [{ role: 'user', content: 'hi' }],
    chat_template_kwargs: { enable_thinking: false },
  })
})

test('a reply that did not finish never looks finished', async () => {
  const cut = (await run([chunk({ content: 'half' })])).last
  assert.deepEqual([cut.ended, cut.text], ['failed', 'half'])
  const refused = (await run([JSON.stringify({ error: { message: 'queue is full' } })], { status: 429 })).last
  assert.deepEqual([refused.ended, refused.error], ['failed', 'queue is full'])
  const broken = (await run([chunk({ content: 'x' }), 'data: {"error":{"message":"out of memory"}}\n\n'])).last
  assert.deepEqual([broken.ended, broken.error, broken.text], ['failed', 'out of memory', 'x'])
  assert.equal(withFrame(emptyReply, '{"choices":[{"delta":{},"finish_reason":"length"}]}').ended, 'length')

  const abort = new AbortController()
  abort.abort()
  globalThis.fetch = async () => { throw new DOMException('aborted', 'AbortError') }
  const seen: ChatReply[] = []
  await ask({ model: 'm', prompt: 'hi', thinking: true, signal: abort.signal }, (reply) => seen.push(reply))
  assert.deepEqual(seen.map((reply) => [reply.ended, reply.error]), [['stopped', null]])
})
