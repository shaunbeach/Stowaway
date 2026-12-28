import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  applyPreset, buildCliCommand, buildConfigObject, configFromRun,
  DEFAULT_REASONING_BUDGET_MESSAGE, exportFilename, serializeJson, serializeYaml,
} from './exportBuild.ts'
import type { LayoutFitRun } from './explore.ts'
import { isValidLayoutName, layoutNameError } from './layouts.ts'

const sampleRun: LayoutFitRun = {
  run_id: '1d3271b2-0c53-4b80-bc0d-aff955104766',
  day: '2026-12-27',
  first_ms: 1_798_300_000_000,
  last_ms: 1_798_310_000_000,
  replies: 42,
  layout: 'qwen4-sensitivity',
  hotrod: 1,
  hotrod_budget: 0.02,
  launch: {
    ram_gb: 11.3,
    prompt_cache_ram_mib: 0,
    hotrod: 1,
    hotrod_budget: 0.02,
    hotrod_min_rank: 1,
    reasoning_budget: 16384,
    reasoning_budget_message: null,
    no_mmproj: true,
    thinking: 'high',
    concurrency: 1,
    port: 8081,
    max_context: 262144,
    kv_bits: 8,
  },
}

test('CLI, YAML, and JSON exports match the exact schema and never emit elastic slots', () => {
  const cfg = configFromRun('qwen4-35b-a3b-ud-q4_k_m_4-Bit', 'cpp-code', sampleRun, 'from-run')
  const cli = buildCliCommand(cfg)
  assert.equal(
    cli,
    `stowaway --ram 11.3 --prompt-cache-ram 0 --hotrod-budget 0.02 --slot-layout cpp-code --reasoning-budget 16384 --reasoning-budget-message "${DEFAULT_REASONING_BUDGET_MESSAGE}" --no-mmproj --client server --model qwen4-35b-a3b-ud-q4_k_m --answers default --thinking high --concurrency 1`,
  )
  assert.ok(!cli.includes('TINYTITAN_ELASTIC_SLOTS'))

  const expectedYaml = [
    'stowaway-cpp-code:',
    '  baseUrl: http://localhost:8081/v1',
    '  auth: none',
    '  models:',
    '    - id: Qwen4-35B-A3B',
    `      command: '${cli}'`,
    '      contextWindow: 122880',
    '      maxTokens: 32768',
    '      trimTarget: 0.3',
    '      reasoning: true',
    '      input:',
    '        - text',
    '      sampling:',
    '        thinking: { reasoningEffort: high, temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 0 }',
    '        instruct: { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.5 }',
    '',
  ].join('\n')
  assert.equal(serializeYaml(cfg), expectedYaml)

  const parsedJson = JSON.parse(serializeJson(cfg))
  assert.deepEqual(parsedJson, buildConfigObject(cfg))
  assert.equal(exportFilename(cfg, 'cli'), 'stowaway-cpp-code.sh')
  assert.equal(exportFilename(cfg, 'yaml'), 'stowaway-cpp-code.yaml')
  assert.equal(exportFilename(cfg, 'json'), 'stowaway-cpp-code.json')
})

test('presets switch HotRod budget cleanly while keeping edited fields', () => {
  const edited = {
    ...configFromRun('qwen4-35b-a3b-ud-q4_k_m_4-Bit', 'cpp-code', sampleRun, 'from-run'),
    baseUrl: 'http://localhost:8082/v1',
    contextWindow: 65536,
  }
  const daily = applyPreset(edited, 'daily', sampleRun)
  assert.equal(daily.baseUrl, 'http://localhost:8082/v1')
  assert.equal(daily.contextWindow, 65536)
  assert.match(buildCliCommand(daily), /--hotrod-budget 0\.03 --slot-layout cpp-code/)

  const agentic = applyPreset(daily, 'agentic', sampleRun)
  assert.match(buildCliCommand(agentic), /--hotrod-budget 0\.02 --slot-layout cpp-code/)

  const precise = applyPreset(agentic, 'precise', sampleRun)
  const preciseCli = buildCliCommand(precise)
  assert.ok(!preciseCli.includes('--hotrod'))
  assert.match(preciseCli, /--slot-layout cpp-code/)
})

test('layout name validation mirrors NamedSlotLayout rules and rejects built-ins', () => {
  assert.equal(isValidLayoutName('cpp-code'), true)
  assert.equal(isValidLayoutName('rust_v1.2'), true)
  assert.equal(isValidLayoutName('uniform'), false)
  assert.equal(isValidLayoutName('qwen4-sensitivity'), false)
  assert.equal(isValidLayoutName('../escape'), false)
  assert.equal(isValidLayoutName('bad name'), false)
  assert.match(layoutNameError('uniform') ?? '', /built-in/)
})
