// Deterministic WebGL / Three.js teardown routine and single-context guard for
// Engine Bay. Kept free of DOM/WebGL globals so `node --test` can exercise
// every disposal step, ordering guarantee, and double-mount race directly.

export interface Disposable {
  dispose: () => void
}

export interface TextureLike extends Disposable {
  isTexture?: boolean
}

export interface MaterialLike extends Disposable {
  [key: string]: unknown
}

export interface Object3DLike {
  geometry?: Disposable | null
  material?: MaterialLike | MaterialLike[] | null
  traverse?: (cb: (obj: Object3DLike) => void) => void
}

export interface SceneLike extends Object3DLike {
  environment?: unknown
  background?: unknown
  clear?: () => void
}

export interface RenderTargetLike extends Disposable {
  texture?: TextureLike | null
}

export interface CanvasLike {
  width: number
  height: number
  remove: () => void
}

export interface RendererMemoryInfo {
  geometries: number
  textures: number
}

export interface RendererLike extends Disposable {
  domElement: CanvasLike
  forceContextLoss: () => void
  info?: {
    memory?: RendererMemoryInfo
    render?: { calls?: number; triangles?: number }
  }
  renderLists?: Disposable
}

export interface EngineSceneResources {
  disposed: boolean
  renderer: RendererLike | null
  scene: SceneLike | null
  camera: unknown
  controls: Disposable | null
  canvas: CanvasLike | null
  pmrem: Disposable | null
  renderTargets: RenderTargetLike[]
  extraGeometries: Disposable[]
  extraTextures: TextureLike[]
  rafId: number | null
  cancelFrame: (id: number) => void
  timers: ReturnType<typeof setTimeout>[]
  clearTimer: (id: ReturnType<typeof setTimeout>) => void
  unsubscribers: Array<() => void>
}

export interface TeardownReport {
  alreadyDisposed: boolean
  disposedGeometries: number
  disposedMaterials: number
  disposedTextures: number
  disposedRenderTargets: number
  disposedPmrem: boolean
  memoryBeforeDispose: RendererMemoryInfo | null
  memoryAfterSceneDispose: RendererMemoryInfo | null
  contextLossForced: boolean
  canvasShrunkAndRemoved: boolean
  activeContextsRemaining: number
}

function isDisposable(value: unknown): value is Disposable {
  return typeof value === 'object' && value !== null && typeof (value as Disposable).dispose === 'function'
}

function isTextureLike(value: unknown): value is TextureLike {
  return isDisposable(value) && (value as TextureLike).isTexture === true
}

function readMemory(renderer: RendererLike | null): RendererMemoryInfo | null {
  const mem = renderer?.info?.memory
  if (!mem) return null
  return { geometries: mem.geometries, textures: mem.textures }
}

/**
 * Single deterministic teardown routine for the 3D Engine Bay scene.
 *
 * Steps executed in strict order:
 * 1. Cancel `requestAnimationFrame`, clear timers, unsubscribe all listeners.
 * 2. Traverse the Three.js scene graph and dispose every unique `BufferGeometry`,
 *    `Material` (single or array), `Texture` (material maps, CanvasTextures,
 *    environment/background maps), `PMREMGenerator`, and `WebGLRenderTarget`.
 * 3. Dispose `OrbitControls`, call `renderer.dispose()` followed by
 *    `renderer.forceContextLoss()`.
 * 4. Shrink canvas backing store to `1x1`, remove `<canvas>` from the DOM, and
 *    null all references on the resource bag.
 */
export function teardownEngineScene(
  resources: EngineSceneResources,
  activeContextsRemaining = 0,
): TeardownReport {
  if (resources.disposed) {
    return {
      alreadyDisposed: true,
      disposedGeometries: 0,
      disposedMaterials: 0,
      disposedTextures: 0,
      disposedRenderTargets: 0,
      disposedPmrem: false,
      memoryBeforeDispose: null,
      memoryAfterSceneDispose: null,
      contextLossForced: false,
      canvasShrunkAndRemoved: false,
      activeContextsRemaining,
    }
  }
  resources.disposed = true

  // 1. Cancel rAF, clear timers, unsubscribe listeners.
  if (resources.rafId !== null) {
    const id = resources.rafId
    resources.rafId = null
    try { resources.cancelFrame(id) } catch { /* ignore */ }
  }
  for (const timer of resources.timers) {
    try { resources.clearTimer(timer) } catch { /* ignore */ }
  }
  resources.timers.length = 0

  for (const unsub of resources.unsubscribers) {
    try { unsub() } catch { /* ignore */ }
  }
  resources.unsubscribers.length = 0

  const renderer = resources.renderer
  const scene = resources.scene
  const controls = resources.controls
  const canvas = resources.canvas ?? renderer?.domElement ?? null
  const memoryBeforeDispose = readMemory(renderer)

  // Dispose OrbitControls before dropping renderer/canvas.
  if (controls) {
    try { controls.dispose() } catch { /* ignore */ }
  }

  // 2. Recursively traverse scene graph and dispose geometries, materials, textures, render targets, PMREM.
  const seenGeo = new Set<Disposable>()
  const seenMat = new Set<MaterialLike>()
  const seenTex = new Set<TextureLike>()
  const seenRT = new Set<RenderTargetLike>()

  const disposeGeo = (geo: unknown) => {
    if (!isDisposable(geo) || seenGeo.has(geo)) return
    seenGeo.add(geo)
    geo.dispose()
  }

  const disposeTex = (tex: unknown, force = false) => {
    if (!isDisposable(tex)) return
    if (!force && !isTextureLike(tex)) return
    const t = tex as TextureLike
    if (seenTex.has(t)) return
    seenTex.add(t)
    t.dispose()
  }

  const disposeMat = (mat: unknown) => {
    if (!isDisposable(mat)) return
    const m = mat as MaterialLike
    if (seenMat.has(m)) return
    seenMat.add(m)
    for (const value of Object.values(m)) {
      if (isTextureLike(value)) disposeTex(value, true)
    }
    m.dispose()
  }

  if (scene) {
    scene.traverse?.((obj) => {
      if (obj.geometry) disposeGeo(obj.geometry)
      if (obj.material) {
        if (Array.isArray(obj.material)) {
          for (const mat of obj.material) disposeMat(mat)
        } else {
          disposeMat(obj.material)
        }
      }
    })
    if (isTextureLike(scene.environment) || isDisposable(scene.environment)) {
      disposeTex(scene.environment, true)
    }
    scene.environment = null
    if (isTextureLike(scene.background) || isDisposable(scene.background)) {
      disposeTex(scene.background, true)
    }
    scene.background = null
    try { scene.clear?.() } catch { /* ignore */ }
  }

  for (const rt of resources.renderTargets) {
    if (!rt || seenRT.has(rt)) continue
    seenRT.add(rt)
    if (rt.texture) disposeTex(rt.texture, true)
    rt.dispose()
  }
  resources.renderTargets.length = 0

  let disposedPmrem = false
  if (resources.pmrem) {
    resources.pmrem.dispose()
    disposedPmrem = true
  }

  for (const geo of resources.extraGeometries) disposeGeo(geo)
  resources.extraGeometries.length = 0

  for (const tex of resources.extraTextures) disposeTex(tex, true)
  resources.extraTextures.length = 0

  const memoryAfterSceneDispose = readMemory(renderer)

  // 3. Call renderer.dispose() followed by renderer.forceContextLoss().
  let contextLossForced = false
  if (renderer) {
    try { renderer.renderLists?.dispose?.() } catch { /* ignore */ }
    renderer.dispose()
    try {
      renderer.forceContextLoss()
      contextLossForced = true
    } catch { /* ignore */ }
  }

  // 4. Shrink canvas backing store (1x1) to force WebKit to release Metal/IOSurface framebuffer and remove from DOM.
  let canvasShrunkAndRemoved = false
  if (canvas) {
    canvas.width = 1
    canvas.height = 1
    canvas.remove()
    canvasShrunkAndRemoved = true
  }

  // Null all references so GC can reclaim everything immediately.
  resources.renderer = null
  resources.scene = null
  resources.camera = null
  resources.controls = null
  resources.canvas = null
  resources.pmrem = null

  return {
    alreadyDisposed: false,
    disposedGeometries: seenGeo.size,
    disposedMaterials: seenMat.size,
    disposedTextures: seenTex.size,
    disposedRenderTargets: seenRT.size,
    disposedPmrem,
    memoryBeforeDispose,
    memoryAfterSceneDispose,
    contextLossForced,
    canvasShrunkAndRemoved,
    activeContextsRemaining,
  }
}

/**
 * Guards against React StrictMode double-mount and rapid Start/Stop races so
 * two Engine Bay WebGL contexts can never coexist.
 */
export class EngineContextGuard {
  private active: EngineSceneResources | null = null
  private lastReport: TeardownReport | null = null

  get activeCount(): number {
    return this.active && !this.active.disposed ? 1 : 0
  }

  get lastTeardownReport(): TeardownReport | null {
    return this.lastReport
  }

  /**
   * Register a newly created scene resource bag. If a previous scene is still
   * active (e.g., StrictMode double-mount or rapid mode switch), synchronously
   * tears it down first so at most one WebGL context ever exists.
   */
  acquire(resources: EngineSceneResources): TeardownReport | null {
    let preempted: TeardownReport | null = null
    if (this.active && this.active !== resources && !this.active.disposed) {
      const prev = this.active
      this.active = null
      preempted = teardownEngineScene(prev, 0)
      this.lastReport = preempted
    }
    this.active = resources
    return preempted
  }

  /** Deterministically tear down `resources` and release the active slot. */
  release(resources: EngineSceneResources): TeardownReport {
    const isCurrent = this.active === resources
    if (isCurrent) this.active = null
    const remaining = this.activeCount
    const report = teardownEngineScene(resources, remaining)
    if (!report.alreadyDisposed) {
      this.lastReport = report
    }
    return report
  }

  /** Force-release whatever context is currently active (e.g., emergency kill switch). */
  releaseActive(): TeardownReport | null {
    if (!this.active) return null
    return this.release(this.active)
  }
}

/** Process-wide singleton guard used by EngineBayCanvas. */
export const engineContextGuard = new EngineContextGuard()
