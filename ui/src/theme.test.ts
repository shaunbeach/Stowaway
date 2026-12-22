import assert from 'node:assert/strict'
import { test } from 'node:test'
import { themeOf } from './theme.ts'

test('an unknown or missing choice follows the Mac', () => {
  assert.equal(themeOf('dark'), 'dark')
  assert.equal(themeOf('light'), 'light')
  assert.equal(themeOf(null), 'auto')
  assert.equal(themeOf('purple'), 'auto')
})
