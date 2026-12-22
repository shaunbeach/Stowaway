import assert from 'node:assert/strict'
import { test } from 'node:test'
import { runs, scale, spreadOut } from './chart.ts'

test('a value that was not measured is a gap, not a zero', () => {
  const points = [1, null, 3, 4].map((value, at) => ({ at, label: '', values: [value] }))
  assert.deepEqual(runs(points, 0).map((run) => run.map(({ value }) => value)), [[1], [3, 4]])
})

test('the scale has round ends and holds every value', () => {
  assert.deepEqual(scale(11, 14.9, 0, true, false), [0, 20])
  assert.deepEqual(scale(0, 0, 0, true, false), [0, 2])
  for (const [low, high] of [[92, 103], [0.02, 0.93], [310, 52_000], [7, 7]] as const) {
    const [from, to] = scale(low, high, 10, false, false)
    assert.ok(from <= low && to >= high, `${low} to ${high} in ${from} to ${to}`)
  }
  // Without an axis the ends are the values, never closer than asked for.
  assert.deepEqual(scale(40, 42, 12, false, true), [35, 47])
})

test('names at the ends of lines are moved apart, no further than needed', () => {
  assert.deepEqual(spreadOut([10, 100, 50], 15), [10, 100, 50])
  assert.deepEqual(spreadOut([50, 40, 100], 16), [53, 37, 100])
  const three = spreadOut([20, 22, 24], 10)
  assert.deepEqual(three, [12, 22, 32])
  assert.deepEqual(spreadOut([], 10), [])
})
