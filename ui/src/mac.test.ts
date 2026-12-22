import assert from 'node:assert/strict'
import { test } from 'node:test'
import { extraParts, localPort } from './mac.ts'

test('only a server on this Mac has a port to watch', () => {
  assert.equal(localPort('http://127.0.0.1:8082/v1/telemetry'), 8082)
  assert.equal(localPort('http://localhost:8081/v1/telemetry'), 8081)
  assert.equal(localPort('http://192.168.1.4:8081/v1/telemetry'), null)
  assert.equal(localPort('/v1/telemetry'), null)
})

test('images and scratch memory are one part, and nothing is less than nothing', () => {
  const parts = (reading: object) => extraParts({ port: 8081, ...reading }).map(({ name, size }) => [name, size])
  assert.deepEqual(parts({ prompt_cache_bytes: 5e8, vision_bytes: 2e8, other_bytes: 3e8 }),
    [['Prompt cache', 5e8], ['Everything else', 5e8]])
  // An unloaded model: the server's parts are still those of the loaded one.
  assert.deepEqual(parts({ prompt_cache_bytes: 0, other_bytes: -9 }), [])
})
