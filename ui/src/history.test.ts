import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  againstUsual, byDay, byRun, cachedShare, dateRange, dayName, defaultFilter, duration,
  itlBuckets, outcome, requestQueryParams, shortModel, stageGroups, thermalTone, timeParts,
  type FullRequest, type RequestRow,
} from './history.ts'

const at = (day: number, hour: number) => new Date(2026, 11, day, hour).getTime()
const row = (ts_ms: number) => ({ request_id: String(ts_ms), ts_ms }) as RequestRow

test('rows are grouped by the day they fell on', () => {
  const now = new Date(2026, 11, 21, 9)
  const days = byDay([row(at(21, 8)), row(at(21, 0)), row(at(20, 23)), row(at(4, 12))], now)
  assert.deepEqual(days.map(({ day, rows }) => [day, rows.length]),
    [['Today', 2], ['Yesterday', 1], ['Friday, December 4', 1]])
  assert.equal(dayName(new Date(2025, 11, 31), now), 'Wednesday, December 31, 2025')
})

test('durations are worded for their size', () => {
  assert.deepEqual([null, 0, 850, 12_580, 59_940, 59_960, 185_000, 3_840_000].map(duration),
    ['–', '0 ms', '850 ms', '12.6 s', '59.9 s', '1 min 0 s', '3 min 5 s', '1 h 4 min'])
})

test('a request ends as one of five outcomes', () => {
  const label = (status: RequestRow['status'], finish_reason: string | null) => outcome({ status, finish_reason }).label
  assert.deepEqual(
    [label('completed', 'stop'), label('completed', 'tool_calls'), label('completed', 'length'),
      label('cancelled', null), label('failed', null)],
    ['Answered', 'Tool call', 'Cut off', 'Stopped', 'Failed'])
})

test('the time is split into what was measured, and the rest', () => {
  const request = {
    queue_ms: 0, load_ms: 1500, vision_ms: null, prefill_ms: 2500, decode_ms: 5000, total_ms: 10_000,
  } as FullRequest
  assert.deepEqual(timeParts(request).map(({ name, value }) => [name, value]),
    [['Loading the model', 1500], ['Reading the prompt', 2500], ['Writing', 5000], ['Everything else', 1000]])
  assert.deepEqual(timeParts({ ...request, prefill_ms: null, decode_ms: null }), [])
  // Measured stages may add up to a little more than the total.
  assert.equal(timeParts({ ...request, total_ms: 8000 }).at(-1)?.name, 'Writing')
})

test('a speed is only called unusual when it is', () => {
  assert.deepEqual(againstUsual(12, 15), { text: '20% slower than usual', slower: true })
  assert.deepEqual(againstUsual(18, 15), { text: '20% faster than usual', slower: false })
  assert.equal(againstUsual(14.6, 15), null)
  assert.equal(againstUsual(null, 15), null)
  assert.equal(againstUsual(12, undefined), null)
})

test('names and shares', () => {
  assert.equal(shortModel('qwen4-35b-a3b-ud-q4_k_m_4-Bit'), 'qwen4-35b-a3b-ud-q4_k_m')
  assert.equal(cachedShare({ prompt_tokens: 200, cached_tokens: 150 }), 0.75)
  assert.equal(cachedShare({ prompt_tokens: 200, cached_tokens: null }), null)
  assert.equal(cachedShare({ prompt_tokens: 0, cached_tokens: 0 }), null)
})

test('dateRange and requestQueryParams serialize analyst filters', () => {
  const now = new Date(2026, 11, 26, 15, 0)
  assert.deepEqual(dateRange('all', '', '', now), {})
  assert.equal(Number(dateRange('24h', '', '', now).from_ts), now.getTime() - 86_400_000)
  assert.equal(Number(dateRange('7d', '', '', now).from_ts), now.getTime() - 7 * 86_400_000)
  const custom = dateRange('custom', '2026-12-20', '2026-12-26', now)
  assert.ok(Number(custom.from_ts) < Number(custom.to_ts))

  const params = requestQueryParams({
    ...defaultFilter(),
    model: 'qwen4',
    datePreset: '7d',
    runId: 'run-1',
    hotrodBudget: '0.02',
    cacheTier: 'ram',
    workspace: 'stowaway',
    q: '  err_foo  ',
    sortBy: 'ttft_ms',
    sortDir: 'asc',
  }, 'offset~100', now)
  assert.equal(params.model, 'qwen4')
  assert.equal(params.run_id, 'run-1')
  assert.equal(params.hotrod_budget, '0.02')
  assert.equal(params.cache_tier, 'ram')
  assert.equal(params.workspace, 'stowaway')
  assert.equal(params.q, 'err_foo')
  assert.equal(params.sort_by, 'ttft_ms')
  assert.equal(params.sort_dir, 'asc')
  assert.equal(params.before, 'offset~100')
})

test('byRun groups rows by run_id with readable labels', () => {
  const rows = [
    { request_id: '1', run_id: 'run-aaaa1111', ts_ms: 3, model_id: 'qwen4_4-Bit', hotrod: 1, hotrod_budget: 0.02, git_sha: 'abcdef1234' } as RequestRow,
    { request_id: '2', run_id: 'run-bbbb2222', ts_ms: 2, model_id: 'qwen4_4-Bit', hotrod: 0, hotrod_budget: null, git_sha: null } as RequestRow,
    { request_id: '3', run_id: 'run-aaaa1111', ts_ms: 1, model_id: 'qwen4_4-Bit', hotrod: 1, hotrod_budget: 0.02, git_sha: 'abcdef1234' } as RequestRow,
  ]
  const grouped = byRun(rows)
  assert.equal(grouped.length, 2)
  assert.deepEqual(grouped[0]!.rows.map((r) => r.request_id), ['1', '3'])
  assert.equal(grouped[0]!.label, 'qwen4 · HotRod 0.02 · abcdef1 · run-aaaa')
  assert.equal(grouped[1]!.label, 'qwen4 · HotRod off · run-bbbb')
})

test('stageGroups and itlBuckets summarize engine stages and token latency histogram', () => {
  const parts = stageGroups({
    layer_body: 999,
    attention_encode: 20,
    experts_encode: 30,
    router_wait: 15,
    ssd_load: 25,
    sampling: 10,
  })
  assert.deepEqual(parts.map(({ name, value }) => [name, value]), [
    ['GPU compute', 50], ['Router & wait', 15], ['SSD load', 25], ['Sampling & other', 10],
  ])
  assert.deepEqual(stageGroups(null), [])

  const hist = itlBuckets([10, 50, 500], [0, 4, 5, 1])
  assert.deepEqual(hist.map(({ label, count, stall }) => [label, count, stall]), [
    ['10–50', 4, false], ['50–500', 5, false], ['≥500', 1, true],
  ])
  assert.equal(thermalTone('nominal'), 'good')
  assert.equal(thermalTone('moderate'), 'warning')
  assert.equal(thermalTone('heavy'), 'critical')
})
