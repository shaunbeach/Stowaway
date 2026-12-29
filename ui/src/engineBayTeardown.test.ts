import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  EngineContextGuard,
  teardownEngineScene,
  type EngineSceneResources,
  type MaterialLike,
  type Object3DLike,
  type TextureLike,
} from './engineBayTeardown.ts'

function makeMockSceneResources() {
  const events: string[] = []
  let activeGeometries = 3
  let activeTextures = 4
  const makeGeo = (name: string) => ({
    dispose() {
      activeGeometries = Math.max(0, activeGeometries - 1)
      events.push(`geo:${name}`)
    },
  })
  const makeTex = (name: string): TextureLike => ({
    isTexture: true,
    dispose() {
      activeTextures = Math.max(0, activeTextures - 1)
      events.push(`tex:${name}`)
    },
  })
  const makeMat = (name: string, extra: Record<string, unknown> = {}): MaterialLike => ({
    ...extra,
    dispose() {
      events.push(`mat:${name}`)
    },
  })

  const sharedGeo = makeGeo('shared')
  const floorTex = makeTex('floorCanvas')
  const shadowTex = makeTex('shadowCanvas')
  const envTex = makeTex('envMap')
  const bgTex = makeTex('bgMap')

  const meshSingle: Object3DLike = {
    geometry: makeGeo('block'),
    material: makeMat('floor', { map: floorTex }),
  }
  const meshMultiMat: Object3DLike = {
    geometry: sharedGeo,
    material: [
      makeMat('cylinderSleeve', { roughnessMap: shadowTex }),
      makeMat('cylinderCap'),
    ],
  }
  const meshSharedGeo: Object3DLike = {
    geometry: sharedGeo,
    material: makeMat('fin'),
  }
  const nodes: Object3DLike[] = [meshSingle, meshMultiMat, meshSharedGeo]

  const canvas = {
    width: 1600,
    height: 1100,
    removed: false,
    remove() {
      this.removed = true
      events.push('canvas:remove')
    },
  }

  const renderer = {
    domElement: canvas,
    info: {
      get memory() {
        return { geometries: activeGeometries, textures: activeTextures }
      },
    },
    renderLists: {
      dispose() { events.push('renderer:renderLists') },
    },
    dispose() { events.push('renderer:dispose') },
    forceContextLoss() { events.push('renderer:forceContextLoss') },
  }

  const resources: EngineSceneResources = {
    disposed: false,
    renderer,
    scene: {
      environment: envTex,
      background: bgTex,
      traverse(cb) { nodes.forEach(cb) },
      clear() { events.push('scene:clear') },
    },
    camera: { fov: 40 },
    controls: { dispose() { events.push('controls:dispose') } },
    canvas,
    pmrem: { dispose() { events.push('pmrem:dispose') } },
    renderTargets: [{
      texture: envTex,
      dispose() { events.push('rt:envTarget') },
    }],
    extraGeometries: [sharedGeo, makeGeo('unusedPool')],
    extraTextures: [floorTex],
    rafId: 42,
    cancelFrame(id) { events.push(`raf:cancel:${id}`) },
    timers: [101 as unknown as ReturnType<typeof setTimeout>, 102 as unknown as ReturnType<typeof setTimeout>],
    clearTimer(id) { events.push(`timer:clear:${String(id)}`) },
    unsubscribers: [
      () => events.push('unsub:resize'),
      () => events.push('unsub:pointer'),
      () => events.push('unsub:controls'),
    ],
  }

  return { resources, events, canvas }
}

describe('teardownEngineScene', () => {
  it('cancels rAF/timers/listeners, disposes all scene resources, forces context loss, shrinks & removes canvas, and nulls refs', () => {
    const { resources, events, canvas } = makeMockSceneResources()

    const report = teardownEngineScene(resources, 0)

    assert.equal(report.alreadyDisposed, false)
    assert.equal(report.disposedGeometries, 3) // block, shared (once), unusedPool
    assert.equal(report.disposedMaterials, 4) // floor, cylinderSleeve, cylinderCap, fin
    assert.equal(report.disposedTextures, 4) // floorCanvas, shadowCanvas, envMap, bgMap (each once)
    assert.equal(report.disposedRenderTargets, 1)
    assert.equal(report.disposedPmrem, true)
    assert.deepEqual(report.memoryBeforeDispose, { geometries: 3, textures: 4 })
    assert.deepEqual(report.memoryAfterSceneDispose, { geometries: 0, textures: 0 })
    assert.equal(report.contextLossForced, true)
    assert.equal(report.canvasShrunkAndRemoved, true)
    assert.equal(report.activeContextsRemaining, 0)

    // Verify strict ordering: rAF/timers/listeners first, renderer.dispose() before forceContextLoss(), canvas removed after.
    assert.ok(events.includes('raf:cancel:42'))
    assert.ok(events.includes('timer:clear:101'))
    assert.ok(events.includes('timer:clear:102'))
    assert.ok(events.includes('unsub:resize'))
    assert.ok(events.includes('unsub:pointer'))
    assert.ok(events.includes('unsub:controls'))
    assert.ok(events.includes('controls:dispose'))
    assert.ok(events.includes('scene:clear'))
    assert.ok(events.includes('pmrem:dispose'))
    assert.ok(events.includes('rt:envTarget'))

    const disposeIdx = events.indexOf('renderer:dispose')
    const lossIdx = events.indexOf('renderer:forceContextLoss')
    const removeIdx = events.indexOf('canvas:remove')
    assert.ok(disposeIdx >= 0 && lossIdx > disposeIdx, 'renderer.dispose() must precede renderer.forceContextLoss()')
    assert.ok(removeIdx > lossIdx, 'canvas.remove() must follow context loss')

    // Canvas backing store shrunk to 1x1 and removed from DOM.
    assert.equal(canvas.width, 1)
    assert.equal(canvas.height, 1)
    assert.equal(canvas.removed, true)

    // All scene/renderer/camera/controls/canvas references nulled.
    assert.equal(resources.renderer, null)
    assert.equal(resources.scene, null)
    assert.equal(resources.camera, null)
    assert.equal(resources.controls, null)
    assert.equal(resources.canvas, null)
    assert.equal(resources.pmrem, null)
    assert.equal(resources.rafId, null)
    assert.equal(resources.timers.length, 0)
    assert.equal(resources.unsubscribers.length, 0)

    // Idempotent on second call.
    const second = teardownEngineScene(resources, 0)
    assert.equal(second.alreadyDisposed, true)
  })
})

describe('EngineContextGuard', () => {
  it('enforces single-context invariant across Start -> Stop cycles and StrictMode double-mount races', () => {
    const guard = new EngineContextGuard()
    assert.equal(guard.activeCount, 0)

    // Start #1
    const first = makeMockSceneResources()
    const preempt1 = guard.acquire(first.resources)
    assert.equal(preempt1, null)
    assert.equal(guard.activeCount, 1)

    // Simulated StrictMode / rapid double-mount: acquire #2 BEFORE #1 released!
    const second = makeMockSceneResources()
    const preempt2 = guard.acquire(second.resources)
    assert.ok(preempt2 !== null && !preempt2.alreadyDisposed, 'must synchronously tear down previous context')
    assert.equal(first.resources.disposed, true)
    assert.equal(first.canvas.removed, true)
    assert.equal(first.canvas.width, 1)
    assert.equal(guard.activeCount, 1, 'two WebGL contexts must never coexist')

    // Releasing already-preempted first session is a safe no-op that does not disturb active #2.
    const staleRelease = guard.release(first.resources)
    assert.equal(staleRelease.alreadyDisposed, true)
    assert.equal(guard.activeCount, 1)

    // Stop #2 releases active context completely back to 0.
    const stopReport = guard.release(second.resources)
    assert.equal(stopReport.alreadyDisposed, false)
    assert.equal(stopReport.contextLossForced, true)
    assert.equal(guard.activeCount, 0)
    assert.equal(guard.lastTeardownReport?.memoryAfterSceneDispose?.geometries, 0)
    assert.equal(guard.lastTeardownReport?.memoryAfterSceneDispose?.textures, 0)
  })
})
