import assert from 'node:assert/strict'
import { test } from 'node:test'
import { daysApart, firstPair, headline, promptsDiffer, settingText, setupName, slowerText, verdict, type Measure, type Setup } from './trends.ts'

const setup = (fields: Partial<Setup>): Setup => ({
  id: 'x', kind: 'set', model_id: 'qwen4_4-Bit', replies: 100, decode_tok_s: 14, first_ms: 0, last_ms: 0, ...fields,
})
const speed = (a: number | null, b: number | null, clear: boolean | null = true): Measure =>
  ({ name: 'decode_tok_s', better: 'higher', a, b, clear })
const side = { replies: 50, first_ms: 0, last_ms: 0, speeds: null }

test('a setup is named by what sets it apart', () => {
  assert.equal(setupName(setup({ hotrod: 1, hotrod_budget: 0.04, expert_slots: 88 })), 'HotRod 0.04, 88 slots')
  assert.equal(setupName(setup({ hotrod: 0, hotrod_budget: null, expert_slots: 88 })), 'HotRod off, 88 slots')
  assert.equal(setupName(setup({ hotrod: null, hotrod_budget: null, expert_slots: null })), 'Settings not recorded')
  assert.equal(setupName(setup({ kind: 'build', git_sha: '1a2b3c4d5e6f' })), 'Build 1a2b3c4d')
})

test('the first comparison is of one model, the newest setup second', () => {
  const setups = [setup({ id: 'new' }), setup({ id: 'other', model_id: 'gemma', replies: 900 }),
    setup({ id: 'few', replies: 20 }), setup({ id: 'many', replies: 800 })]
  assert.deepEqual(firstPair(setups), { a: 'many', b: 'new' })
  assert.equal(firstPair([setup({})]), null)
})

test('a verdict knows which way is better, and what may be chance', () => {
  assert.deepEqual(verdict(speed(10, 15)), { text: '+50%', tone: 'better' })
  assert.deepEqual(verdict({ name: 'ttft_ms', better: 'lower', a: 1000, b: 1500, clear: true }), { text: '+50%', tone: 'worse' })
  assert.deepEqual(verdict(speed(10, 10.2, false)), { text: '+2%, may be chance', tone: 'same' })
  // Shares differ by points: from 2% to 4% is not "100% more".
  assert.deepEqual(verdict({ name: 'miss_rate', better: 'lower', a: 0.04, b: 0.02, clear: true }), { text: '−2.0 points', tone: 'better' })
  // Fewer experts in memory is how HotRod works, not a fault.
  assert.equal(verdict({ name: 'exact_hit_rate', better: 'higher', a: 0.9, b: 0.8, clear: true })?.tone, 'same')
  assert.equal(verdict(speed(null, 15)), null)
})

test('the headline claims no more than was measured', () => {
  assert.equal(headline([speed(10, 15)], side, side), 'B writes 50% faster than A.')
  assert.equal(headline([speed(10, 10.2, false)], side, side), 'B writes about as fast as A.')
  assert.equal(headline([speed(10, 15, null)], side, side), 'Too few replies on one side to tell a difference from chance.')
  assert.equal(headline([], side, { ...side, replies: 0 }), 'One side has no replies with prompts of this size.')
})

test('a difference between other days is not put down to the settings', () => {
  assert.equal(daysApart({ days: 3, a: 0.98, b: 0.7 }), null)
  assert.equal(daysApart(null), null)
  assert.match(daysApart({ days: 0, a: 0, b: 0 }) ?? '', /^A and B never ran on the same day\. Stowaway itself/)
  assert.match(daysApart({ days: 1, a: 0.79, b: 0.025 }) ?? '', /^A and B ran on the same day only once: 3% of B's replies are from that day\./)
  assert.match(daysApart({ days: 2, a: 0.2, b: 0.9 }) ?? '', /only 2 times: 20% of A's replies are from those days\./)
  assert.equal(headline([speed(10, 15)], side, side, { days: 0, a: 0, b: 0 }), 'B wrote 50% faster than A, on other days.')
  assert.equal(headline([speed(10, 15)], side, side, { days: 1, a: 0.2, b: 1 }), 'B writes 50% faster than A.')
})

test('prompts of other sizes are pointed out', () => {
  const prompts = (a: number, b: number): Measure => ({ name: 'prompt_tokens', better: '', a, b, clear: true })
  assert.equal(promptsDiffer([prompts(10_000, 12_000)]), false)
  assert.equal(promptsDiffer([prompts(10_000, 14_000)]), true)
})

test('settings and findings in words', () => {
  assert.equal(settingText('hotrod', '0'), 'off')
  assert.equal(settingText('ram_target_bytes', '10737418240, -'), '10.00 GB, not recorded')
  assert.deepEqual(slowerText({ hotrod: 0.04, slots: 88, prompt: '>32k', measure: 'decode_tok_s', before: 15, after: 13, change: '-13.3%' }),
    { what: 'Writing speed', change: '−13.3%', detail: '15.0 tok/s before, 13.0 tok/s now · prompts over 32k · HotRod 0.04 · 88 slots' })
})
