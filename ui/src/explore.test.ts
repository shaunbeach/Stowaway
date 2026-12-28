import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  frontier, groupLabel, heatWords, labelSides, layerList, layoutFitWords, layoutLabel, placeable, settingTones,
  stabilityCue, tradeHeadline, waitHeadline, waitScale,
  type HeatAnswer, type LayerFitRow, type LayoutFitEntry, type LayoutFitScope, type SetupPoint, type WaitGroup,
} from './explore.ts'

const point = (budget: number | null, decode_tok_s: number, standin_rate: number | null, fields: Partial<SetupPoint> = {}): SetupPoint => ({
  id: `${budget}-${decode_tok_s}`, model_id: 'qwen4', hotrod: budget === null ? 0 : 1, hotrod_budget: budget, expert_slots: 88, replies: 100,
  decode_tok_s, quarters: [decode_tok_s - 1, decode_tok_s + 1], standin_rate, read_bytes_per_token: null, beside_off: 1, ...fields,
})
const off = point(null, 7, 0)

test('the line joins only setups that are best, and ran beside HotRod off', () => {
  const setups = placeable([point(0.05, 14, 0.15), point(0.02, 10, 0.13), off, point(0.02, 12, 0.11),
    point(0.04, 16, 0.07, { beside_off: 0 }), point(0.3, 20, null)])
  assert.deepEqual(frontier(setups).map(({ decode_tok_s }) => decode_tok_s), [7, 12, 14])
  // Without HotRod off nothing says which setups can be ranked.
  assert.deepEqual(frontier(placeable([point(1, 9, 0.1, { beside_off: null }), point(1, 10, 0.2, { beside_off: null })])), [])
})

test('the headline compares with HotRod off on the same days, at the same slots', () => {
  const others = [point(0.04, 16, 0.07, { beside_off: 0.1 }), point(0.05, 15, 0.1, { expert_slots: 96 })]
  assert.equal(tradeHeadline([off, point(0.05, 14, 0.15), ...others]),
    'HotRod 0.05 writes 2.0 times as fast as HotRod off, with stand-ins for 15.0% of its experts.')
  assert.equal(tradeHeadline([off, point(0.05, 7.1, null)]), 'HotRod writes no faster than HotRod off here.')
  assert.equal(tradeHeadline([off, others[0]!]), null)
  assert.match(tradeHeadline([point(1, 9, 0.1, { beside_off: null })]) ?? '', /cannot be told/)
})

test('a budget keeps its colour whatever is shown', () => {
  const tone = settingTones([point(0.05, 1, 0), point(0.02, 1, 0), off, point(0.02, 2, 0)])
  assert.deepEqual([off, point(0.02, 1, 0), point(0.05, 1, 0)].map(tone), ['rest', 'step-3', 'step-4'])
  assert.equal(settingTones([point(1, 1, 0)])(point(1, 1, 0)), 'step-4')
})

test('names of near points do not cover each other', () => {
  assert.deepEqual(labelSides([{ x: 100, y: 100 }, { x: 300, y: 100 }]), ['above', 'above'])
  const sides = labelSides([{ x: 100, y: 100 }, { x: 120, y: 102 }])
  assert.equal(sides[0], 'above')
  assert.notEqual(sides[1], 'above')
})

const level = (name: string, replies: number, decode_tok_s: number | null) => ({ level: name, replies, decode_tok_s })
const heat: HeatAnswer = {
  levels: [{ ...level('nominal', 600, 8.9), off: 0.55 }, { ...level('heavy', 500, 13.6), off: 0.02 }],
  settings: [
    { hotrod: 0, hotrod_budget: null, levels: [level('nominal', 330, 6.5), level('heavy', 18, null)] },
    { hotrod: 1, hotrod_budget: 0.05, levels: [level('nominal', 270, 14.2), level('heavy', 482, 14.4)] },
    { hotrod: null, hotrod_budget: null, levels: [level('nominal', 2, null), level('heavy', 0, null)] },
  ],
  together: { change: 0.53, low: 0.11, high: 0.9, replies: 1100 },
  held: { change: -0.018, low: -0.08, high: 0.02, replies: 752 },
}

test('heat gets no credit for HotRod', () => {
  const all = heatWords(heat, false)
  assert.equal(all.headline, 'Replies that began on a hot Mac were written 53% faster.')
  assert.match(all.notes[1] ?? '', /^But 55% of the replies on a cool Mac had HotRod off, and 2% of those on a hot one/)
  const held = heatWords(heat, true)
  assert.equal(held.headline, 'With the same HotRod setting, heat made no clear difference.')
  assert.deepEqual(held.notes, ['−2%, and likely between −8% and +2%.', 'HotRod off is left out: only 18 of its replies began hot.'])
  const slower = heatWords({ ...heat, held: { change: -0.1, low: -0.15, high: -0.04, replies: 752 } }, true)
  assert.equal(slower.headline, 'With the same HotRod setting, a hot Mac wrote 10% slower.')
  assert.equal(heatWords({ ...heat, held: null }, true).headline, 'Too few replies to compare.')
})

const wait = (from: number, to: number | null, of_replies: number, of_waiting: number, p50_ms = 1000): WaitGroup =>
  ({ from, to, replies: 100, p50_ms, p95_ms: p50_ms * 2, p99_ms: null, of_replies, of_waiting })

test('waits are told by the group that waits most for its size', () => {
  const groups = [wait(0, 64, 0.984, 0.63), wait(16384, null, 0.016, 0.37, 300_000)]
  assert.deepEqual(groups.map(groupLabel), ['Under 64', 'Over 16k'])
  assert.equal(groupLabel(wait(1024, 4096, 1, 1)), '1k to 4k')
  assert.equal(waitHeadline(groups, 'read'), '1.6% of the replies made 37% of the waiting: those that had to read over 16k tokens.')
  assert.equal(waitHeadline(groups.slice(0, 1), 'read'), 'Too few different replies to compare.')
  const { at, ticks } = waitScale(groups)
  assert.ok(at(1000) > 0 && at(600_000) < 100 && at(10_000) > at(1000))
  assert.deepEqual(ticks, [10_000, 60_000, 600_000].filter((tick) => at(tick) < 96).concat(at(1000) > 4 ? [1000] : []).sort((a, b) => a - b))
})

const fitRow = (layer: number, status: LayerFitRow['status'], demand_ratio: number, pressure: number): LayerFitRow => ({
  layer, slots: 88, effective_experts: 88 * pressure, pressure, demand_share: demand_ratio / 4, demand_ratio,
  miss_rate: 0.05, standin_rate: 0.08, churn: 0.6, entropy_sd: 0.12, status,
})

const fitScope = (overrides: Partial<LayoutFitScope> = {}): LayoutFitScope => ({
  replies: 100, runs: 5, num_layers: 4, stability_r: 0.9, stability_p10: 0.74, run_stability_r: 0.96,
  demand_cv: 0.4, top5_demand_share: 0.5,
  layers: [fitRow(0, 'spare', 0.5, 0.6), fitRow(1, 'tight', 1.6, 1.2), fitRow(2, 'balanced', 0.95, 0.9), fitRow(3, 'balanced', 0.95, 0.9)],
  ...overrides,
})

test('slot layout fit summarizes stability, uniform comparison, and tight/spare layers', () => {
  assert.equal(layoutLabel('uniform'), 'Uniform')
  assert.equal(layoutLabel('qwen4-sensitivity'), 'qwen4-sensitivity')
  assert.equal(stabilityCue(0.9), 'Very steady across jobs')
  assert.equal(stabilityCue(0.6), 'Varies by job')
  assert.equal(layerList([fitRow(3, 'tight', 1.5, 1.1), fitRow(7, 'tight', 1.4, 1.1)]), 'L3, L7')

  const sens: LayoutFitEntry = { layout: 'qwen4-sensitivity', all: fitScope(), decode: fitScope() }
  const compared = layoutFitWords(sens, sens.decode!, 0.8)
  assert.equal(compared.headline,
    'Layer routing stays steady across jobs (r = 0.90), and qwen4-sensitivity spreads SSD reads 50% more evenly than uniform.')
  assert.equal(compared.tight.map((r) => r.layer)[0], 1)
  assert.equal(compared.spare.map((r) => r.layer)[0], 0)
  assert.match(compared.notes[0] ?? '', /Tightest: L1.*Most headroom: L0/)

  const varied = layoutFitWords(sens, fitScope({ stability_r: 0.62 }), null)
  assert.equal(varied.headline,
    'Jobs spread experts differently across layers (r = 0.62), and 1 layer is tight on SSD reads while 1 has spare slots.')
})
