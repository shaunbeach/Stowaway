import { useEffect, useRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import {
  PATH_STEPS,
  type CutawayState, type EngineBayState, type EngineSelection,
  type GuidedPathId, type PartId, type PathMode, type PathStep, type SubsystemId,
} from './engineBay.ts'
import {
  createLiveSmoother, ingestLiveSnapshot, isLiveSmootherSettled, stepLiveSmoother,
  type LiveTickSnapshot,
} from './engineBayLive.ts'
import {
  engineContextGuard,
  type EngineSceneResources,
  type TeardownReport,
} from './engineBayTeardown.ts'

export interface CameraGoal {
  pos: [number, number, number]
  target: [number, number, number]
  nonce: number
}

export interface EngineCanvasDiagnostics {
  geometries: number
  textures: number
  drawCalls: number
  triangles: number
  pixelRatio: number
  targetFps: number
  renderedFrames: number
  skippedFrames: number
  activeContexts: number
  lowFootprint: boolean
}

interface Props {
  shown: boolean
  state: EngineBayState
  /** Enables 16 GB-friendly Live rendering profile (pixelRatio 1, ~15 fps, low-power, no mipmaps/transmission). */
  lowFootprint: boolean
  /** Single latest SSE snapshot in Live mode (null in Inspect/Replay). */
  liveSnapshot: LiveTickSnapshot | null
  /** Pause scene animations when Replay transport is paused (allows skipping redundant renders). */
  animationPaused?: boolean
  pathMode: PathMode
  pathStepIndex: number
  pullApart: number
  speedScale: number
  xray: boolean
  cutaway: CutawayState
  scrubLayer: number
  hiddenParts: Partial<Record<PartId, boolean>>
  selection: EngineSelection | null
  cameraGoal: CameraGoal | null
  diagnosticsEnabled?: boolean
  onDiagnostics?: (diag: EngineCanvasDiagnostics) => void
  onTeardown?: (report: TeardownReport) => void
  onSelect: (selection: EngineSelection | null) => void
  onHover: (selection: EngineSelection | null) => void
  onSelectStep: (index: number) => void
}

interface CylinderMeshEntry {
  layer: number
  bank: 0 | 1
  group: THREE.Group
  sleeveMat: THREE.MeshStandardMaterial
  ringMat: THREE.MeshStandardMaterial
  capMat: THREE.MeshStandardMaterial
  bankSign: number
}

interface GhostableEntry {
  mat: THREE.MeshStandardMaterial | THREE.MeshPhysicalMaterial
  subsystem: SubsystemId
  baseOpacity: number
  baseTransparent: boolean
  baseDepthWrite: boolean
  isXrayHousing: boolean
}

const DEFAULT_CAM_POS = new THREE.Vector3(1.2, 8.6, 16.2)
const DEFAULT_CAM_TARGET = new THREE.Vector3(0, 0.7, 0)
const LIVE_TARGET_FPS = 15
const LIVE_FRAME_INTERVAL_MS = 1000 / LIVE_TARGET_FPS
const LIVE_IDLE_FRAME_INTERVAL_MS = 125

function isDarkTheme(): boolean {
  const attr = document.documentElement.dataset.theme
  if (attr === 'dark') return true
  if (attr === 'light') return false
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? true
}

/** Restrained industrial thermal ramp: cool slate -> steel cyan -> amber -> crimson. */
function thermalRingColor(heat: number, out: THREE.Color): THREE.Color {
  if (heat < 0.35) {
    const t = heat / 0.35
    return out.setHSL(0.58 - t * 0.04, 0.28 + t * 0.36, 0.42 + t * 0.08)
  }
  if (heat < 0.70) {
    const t = (heat - 0.35) / 0.35
    return out.setHSL(0.11 - t * 0.04, 0.78, 0.48 + t * 0.03)
  }
  const t = Math.min(1, (heat - 0.70) / 0.30)
  return out.setHSL(0.03 - t * 0.03, 0.84, 0.48 - t * 0.04)
}

function createRadialGridTexture(dark: boolean, lowFootprint: boolean): THREE.CanvasTexture {
  const size = lowFootprint ? 512 : 1024
  const scale = size / 1024
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')!
  const cx = size / 2
  const cy = size / 2
  ctx.clearRect(0, 0, size, size)

  const lineRgb = dark ? '100, 116, 139' : '71, 85, 105'
  ctx.save()
  ctx.strokeStyle = `rgba(${lineRgb}, ${dark ? 0.16 : 0.18})`
  ctx.lineWidth = 1
  const step = Math.round(32 * scale)
  for (let p = 0; p <= size; p += step) {
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, size); ctx.stroke()
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(size, p); ctx.stroke()
  }
  for (let r = 80; r <= 480; r += 80) {
    ctx.beginPath()
    ctx.arc(cx, cy, r * scale, 0, Math.PI * 2)
    ctx.strokeStyle = `rgba(${lineRgb}, ${r % 160 === 0 ? 0.36 : 0.20})`
    ctx.lineWidth = r % 160 === 0 ? 1.5 : 1
    ctx.stroke()
  }
  for (let a = 0; a < 24; a++) {
    const ang = (a / 24) * Math.PI * 2
    const inner = (a % 6 === 0 ? 36 : 160) * scale
    const outer = 485 * scale
    ctx.beginPath()
    ctx.moveTo(cx + Math.cos(ang) * inner, cy + Math.sin(ang) * inner)
    ctx.lineTo(cx + Math.cos(ang) * outer, cy + Math.sin(ang) * outer)
    ctx.strokeStyle = `rgba(${lineRgb}, ${a % 6 === 0 ? 0.30 : 0.12})`
    ctx.lineWidth = a % 6 === 0 ? 1.2 : 0.8
    ctx.stroke()
  }
  ctx.globalCompositeOperation = 'destination-in'
  const mask = ctx.createRadialGradient(cx, cy, size * 0.12, cx, cy, size * 0.49)
  mask.addColorStop(0, 'rgba(255,255,255,1)')
  mask.addColorStop(0.62, 'rgba(255,255,255,0.65)')
  mask.addColorStop(1, 'rgba(255,255,255,0)')
  ctx.fillStyle = mask
  ctx.fillRect(0, 0, size, size)
  ctx.restore()

  const tex = new THREE.CanvasTexture(canvas)
  if (lowFootprint) {
    tex.generateMipmaps = false
    tex.minFilter = THREE.LinearFilter
    tex.magFilter = THREE.LinearFilter
    tex.anisotropy = 1
  } else {
    tex.anisotropy = 4
  }
  return tex
}

function createContactShadowTexture(lowFootprint: boolean): THREE.CanvasTexture {
  const w = lowFootprint ? 256 : 512
  const h = lowFootprint ? 128 : 256
  const scale = w / 512
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')!
  ctx.clearRect(0, 0, w, h)
  const drawSpot = (x: number, y: number, rx: number, ry: number, alpha: number) => {
    ctx.save()
    ctx.translate(x * scale, y * scale)
    ctx.scale(1, ry / rx)
    const rScaled = rx * scale
    const g = ctx.createRadialGradient(0, 0, rScaled * 0.1, 0, 0, rScaled)
    g.addColorStop(0, `rgba(0,0,0,${alpha})`)
    g.addColorStop(0.6, `rgba(0,0,0,${alpha * 0.45})`)
    g.addColorStop(1, 'rgba(0,0,0,0)')
    ctx.fillStyle = g
    ctx.beginPath()
    ctx.arc(0, 0, rScaled, 0, Math.PI * 2)
    ctx.fill()
    ctx.restore()
  }
  drawSpot(82, 128, 72, 46, 0.52)
  drawSpot(256, 128, 128, 62, 0.62)
  drawSpot(256, 178, 56, 30, 0.34)
  drawSpot(428, 128, 72, 48, 0.50)

  const tex = new THREE.CanvasTexture(canvas)
  // Soft radial contact shadow never benefits from mipmaps.
  tex.generateMipmaps = false
  tex.minFilter = THREE.LinearFilter
  tex.magFilter = THREE.LinearFilter
  return tex
}

function createVoluteGeometry(): THREE.BufferGeometry {
  const segments = 56
  const radialSegs = 14
  const positions: number[] = []
  const normals: number[] = []
  const indices: number[] = []
  const center = new THREE.Vector3()
  const tangent = new THREE.Vector3()
  const normal = new THREE.Vector3()
  const binormal = new THREE.Vector3(0, 0, 1)
  const vertex = new THREE.Vector3()

  for (let i = 0; i <= segments; i++) {
    const t = i / segments
    const angle = t * Math.PI * 2.15 - 0.35
    const spiralR = 0.68 + t * 0.46
    const tubeR = 0.16 + t * 0.24
    center.set(Math.cos(angle) * spiralR, Math.sin(angle) * spiralR, 0)
    tangent.set(-Math.sin(angle), Math.cos(angle), 0).normalize()
    normal.crossVectors(binormal, tangent).normalize()
    for (let j = 0; j <= radialSegs; j++) {
      const phi = (j / radialSegs) * Math.PI * 2
      const cosP = Math.cos(phi)
      const sinP = Math.sin(phi)
      const nx = normal.x * cosP + binormal.x * sinP
      const ny = normal.y * cosP + binormal.y * sinP
      const nz = normal.z * cosP + binormal.z * sinP
      vertex.set(center.x + nx * tubeR, center.y + ny * tubeR, center.z + nz * tubeR)
      positions.push(vertex.x, vertex.y, vertex.z)
      normals.push(nx, ny, nz)
    }
  }
  const stride = radialSegs + 1
  for (let i = 0; i < segments; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * stride + j
      const b = (i + 1) * stride + j
      const c = (i + 1) * stride + (j + 1)
      const d = i * stride + (j + 1)
      indices.push(a, b, d, b, c, d)
    }
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3))
  geo.setIndex(indices)
  return geo
}

function addCadEdges(mesh: THREE.Mesh, edgeMat: THREE.LineBasicMaterial, threshold = 24): THREE.LineSegments {
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, threshold), edgeMat)
  mesh.add(edges)
  return edges
}

function tagSubtree(object: THREE.Object3D, sel: EngineSelection) {
  object.userData.selection = sel
  object.traverse((child) => { child.userData.selection = sel })
}

function isGuidedPath(mode: PathMode): mode is GuidedPathId {
  return mode === 'context' || mode === 'experts' || mode === 'hotrod'
}

export function EngineBayCanvas({
  shown, state, lowFootprint, liveSnapshot, animationPaused = false,
  pathMode, pathStepIndex, pullApart, speedScale, xray, cutaway, scrubLayer,
  hiddenParts, selection, cameraGoal, diagnosticsEnabled = false,
  onDiagnostics, onTeardown, onSelect, onHover, onSelectStep,
}: Props) {
  const hostRef = useRef<HTMLDivElement | null>(null)
  const badgeElsRef = useRef<(HTMLButtonElement | null)[]>([])

  const stateRef = useRef(state)
  const lowFootprintRef = useRef(lowFootprint)
  const animationPausedRef = useRef(animationPaused)
  const pathModeRef = useRef(pathMode)
  const pathStepRef = useRef(pathStepIndex)
  const pullApartRef = useRef(pullApart)
  const speedScaleRef = useRef(speedScale)
  const xrayRef = useRef(xray)
  const cutawayRef = useRef(cutaway)
  const scrubLayerRef = useRef(scrubLayer)
  const hiddenPartsRef = useRef(hiddenParts)
  const selectionRef = useRef(selection)
  const shownRef = useRef(shown)
  const diagEnabledRef = useRef(diagnosticsEnabled)
  const onDiagnosticsRef = useRef(onDiagnostics)
  const onTeardownRef = useRef(onTeardown)
  const onSelectRef = useRef(onSelect)
  const onHoverRef = useRef(onHover)

  // Fixed-size zero-growth smoother for Live mode (~1 KB total, never grows).
  const liveSmootherRef = useRef(createLiveSmoother(state.cylinders.length))
  const dirtyRef = useRef(true)

  stateRef.current = state
  lowFootprintRef.current = lowFootprint
  animationPausedRef.current = animationPaused
  pathModeRef.current = pathMode
  pathStepRef.current = pathStepIndex
  pullApartRef.current = pullApart
  speedScaleRef.current = speedScale
  xrayRef.current = xray
  cutawayRef.current = cutaway
  scrubLayerRef.current = scrubLayer
  hiddenPartsRef.current = hiddenParts
  selectionRef.current = selection
  shownRef.current = shown
  diagEnabledRef.current = diagnosticsEnabled
  onDiagnosticsRef.current = onDiagnostics
  onTeardownRef.current = onTeardown
  onSelectRef.current = onSelect
  onHoverRef.current = onHover

  const activeGoalRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null)
  const rebuildCylindersRef = useRef<((count: number) => void) | null>(null)
  const resumeLoopRef = useRef<(() => void) | null>(null)
  const pauseLoopRef = useRef<(() => void) | null>(null)

  // Mark scene dirty whenever interactive visual props change.
  useEffect(() => {
    dirtyRef.current = true
  }, [state, pathMode, pathStepIndex, pullApart, speedScale, xray, cutaway, scrubLayer, hiddenParts, selection, animationPaused])

  // Ingest single latest Live SSE snapshot into fixed-size smoother.
  useEffect(() => {
    if (!liveSnapshot) return
    ingestLiveSnapshot(liveSmootherRef.current, liveSnapshot)
    dirtyRef.current = true
  }, [liveSnapshot])

  useEffect(() => {
    if (cameraGoal) {
      activeGoalRef.current = {
        pos: new THREE.Vector3(...cameraGoal.pos),
        target: new THREE.Vector3(...cameraGoal.target),
      }
      dirtyRef.current = true
    }
  }, [cameraGoal])

  useEffect(() => {
    rebuildCylindersRef.current?.(state.cylinders.length)
    dirtyRef.current = true
  }, [state.cylinders.length])

  useEffect(() => {
    if (shown) resumeLoopRef.current?.()
    else pauseLoopRef.current?.()
  }, [shown])

  useEffect(() => {
    const host = hostRef.current
    if (!host) return

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(40, Math.max(1, host.clientWidth) / Math.max(1, host.clientHeight), 0.1, 140)
    camera.position.copy(DEFAULT_CAM_POS)

    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !lowFootprint,
        alpha: false,
        preserveDrawingBuffer: false,
        powerPreference: lowFootprint ? 'low-power' : 'default',
      })
    } catch {
      return
    }
    const pixelRatio = lowFootprint ? 1 : Math.min(window.devicePixelRatio || 1, 2)
    renderer.setPixelRatio(pixelRatio)
    renderer.setSize(Math.max(1, host.clientWidth), Math.max(1, host.clientHeight))
    renderer.shadowMap.enabled = false
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.08
    renderer.localClippingEnabled = true
    host.appendChild(renderer.domElement)

    // Register immediately with single-context guard so StrictMode or rapid
    // Start/Stop races can never keep two WebGL contexts alive simultaneously.
    const resources: EngineSceneResources = {
      disposed: false,
      renderer,
      scene,
      camera,
      controls: null,
      canvas: renderer.domElement,
      pmrem: null,
      renderTargets: [],
      extraGeometries: [],
      extraTextures: [],
      rafId: null,
      cancelFrame: (id) => cancelAnimationFrame(id),
      timers: [],
      clearTimer: (id) => clearInterval(id),
      unsubscribers: [],
    }
    engineContextGuard.acquire(resources)

    const pmrem = new THREE.PMREMGenerator(renderer)
    const roomEnv = new RoomEnvironment()
    const envTarget = pmrem.fromScene(roomEnv, 0.04)
    scene.environment = envTarget.texture
    roomEnv.dispose()
    pmrem.dispose()
    resources.renderTargets.push(envTarget)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.075
    controls.target.copy(DEFAULT_CAM_TARGET)
    controls.minDistance = 5.5
    controls.maxDistance = 36
    controls.maxPolarAngle = Math.PI * 0.72
    controls.update()
    resources.controls = controls

    let cameraInteracting = false
    const onControlStart = () => {
      activeGoalRef.current = null
      cameraInteracting = true
      dirtyRef.current = true
    }
    const onControlEnd = () => {
      cameraInteracting = false
      dirtyRef.current = true
    }
    const onControlChange = () => {
      dirtyRef.current = true
    }
    controls.addEventListener('start', onControlStart)
    controls.addEventListener('end', onControlEnd)
    controls.addEventListener('change', onControlChange)
    resources.unsubscribers.push(() => {
      controls.removeEventListener('start', onControlStart)
      controls.removeEventListener('end', onControlEnd)
      controls.removeEventListener('change', onControlChange)
    })

    // Studio three-point lighting (no real-time shadow maps).
    const hemi = new THREE.HemisphereLight(0xcbd5e1, 0x0f172a, 0.45)
    scene.add(hemi)
    const keyLight = new THREE.DirectionalLight(0xe2f1ff, 1.45)
    keyLight.position.set(11, 17, 13)
    scene.add(keyLight)
    const fillLight = new THREE.DirectionalLight(0x64748b, 0.55)
    fillLight.position.set(-14, 9, 8)
    scene.add(fillLight)
    const rimLight = new THREE.DirectionalLight(0xffd7aa, 0.85)
    rimLight.position.set(-8, 12, -14)
    scene.add(rimLight)

    // Grounding: radial technical floor grid + soft contact shadow + exponential fog.
    let floorTex = createRadialGridTexture(isDarkTheme(), lowFootprint)
    const floorMat = new THREE.MeshBasicMaterial({ map: floorTex, transparent: true, depthWrite: false })
    const floorPlane = new THREE.Mesh(new THREE.PlaneGeometry(42, 42), floorMat)
    floorPlane.rotation.x = -Math.PI / 2
    floorPlane.position.y = -1.62
    scene.add(floorPlane)

    const shadowTex = createContactShadowTexture(lowFootprint)
    const shadowMat = new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, opacity: 0.72, depthWrite: false })
    const shadowPlane = new THREE.Mesh(new THREE.PlaneGeometry(24, 9), shadowMat)
    shadowPlane.rotation.x = -Math.PI / 2
    shadowPlane.position.set(-0.2, -1.60, 0.25)
    scene.add(shadowPlane)

    const edgeMat = new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.28 })

    const applyTheme = () => {
      const dark = isDarkTheme()
      const bgHex = dark ? 0x0c1017 : 0xe8edf4
      scene.background = new THREE.Color(bgHex)
      scene.fog = new THREE.FogExp2(bgHex, 0.022)
      hemi.intensity = dark ? 0.42 : 0.72
      shadowMat.opacity = dark ? 0.78 : 0.36
      edgeMat.color.setHex(dark ? 0x64748b : 0x475569)
      const nextTex = createRadialGridTexture(dark, lowFootprint)
      floorMat.map = nextTex
      floorMat.needsUpdate = true
      floorTex.dispose()
      floorTex = nextTex
      dirtyRef.current = true
    }
    applyTheme()

    const themeObserver = new MutationObserver(applyTheme)
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    const mq = window.matchMedia?.('(prefers-color-scheme: dark)')
    mq?.addEventListener?.('change', applyTheme)
    resources.unsubscribers.push(() => {
      themeObserver.disconnect()
      mq?.removeEventListener?.('change', applyTheme)
    })

    // Local clipping plane for the `Inside` slice slider across the 40-layer block.
    const blockClipPlane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 12)
    const clipIndicatorMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 })
    const clipPlaneGeo = new THREE.PlaneGeometry(4.2, 3.8)
    const clipIndicator = new THREE.LineSegments(
      new THREE.EdgesGeometry(clipPlaneGeo),
      clipIndicatorMat,
    )
    clipPlaneGeo.dispose()
    clipIndicator.rotation.y = Math.PI / 2
    clipIndicator.position.set(4.4, 0.5, 0)
    clipIndicator.visible = false
    scene.add(clipIndicator)

    // Ghosting registry: every subsystem gets its own clone of base materials.
    const ghostables: GhostableEntry[] = []
    const registerMat = <T extends THREE.MeshStandardMaterial | THREE.MeshPhysicalMaterial>(
      mat: T, subsystem: SubsystemId, isXrayHousing = false,
    ): T => {
      ghostables.push({
        mat, subsystem,
        baseOpacity: mat.opacity,
        baseTransparent: mat.transparent,
        baseDepthWrite: mat.depthWrite,
        isXrayHousing,
      })
      return mat
    }

    const makeGunmetal = (sub: SubsystemId, xrayHousing = false, clipped = false) =>
      registerMat(new THREE.MeshStandardMaterial({
        color: 0x1e232a, metalness: 0.75, roughness: 0.35, envMapIntensity: 1.15,
        clippingPlanes: clipped ? [blockClipPlane] : [],
        clipShadows: clipped,
        side: clipped ? THREE.DoubleSide : THREE.FrontSide,
      }), sub, xrayHousing)

    const makeCastAlum = (sub: SubsystemId, xrayHousing = false, clipped = false) =>
      registerMat(new THREE.MeshStandardMaterial({
        color: 0x647080, metalness: 0.82, roughness: 0.30, envMapIntensity: 1.2,
        clippingPlanes: clipped ? [blockClipPlane] : [],
        side: clipped ? THREE.DoubleSide : THREE.FrontSide,
      }), sub, xrayHousing)

    const makeBrushedAlum = (sub: SubsystemId, clipped = false) =>
      registerMat(new THREE.MeshStandardMaterial({
        color: 0x8a95a5, metalness: 0.86, roughness: 0.24, envMapIntensity: 1.25,
        clippingPlanes: clipped ? [blockClipPlane] : [],
        side: clipped ? THREE.DoubleSide : THREE.FrontSide,
      }), sub, false)

    const makeDarkSteel = (sub: SubsystemId, clipped = false) =>
      registerMat(new THREE.MeshStandardMaterial({
        color: 0x2a313b, metalness: 0.80, roughness: 0.32, envMapIntensity: 1.1,
        clippingPlanes: clipped ? [blockClipPlane] : [],
        side: clipped ? THREE.DoubleSide : THREE.FrontSide,
      }), sub, false)

    const root = new THREE.Group()
    scene.add(root)

    const boltGeo = new THREE.CylinderGeometry(0.055, 0.055, 0.12, 6)

    // ------------------------------------------------------------------
    // 1. FUEL TANK (SSD Storage)
    // ------------------------------------------------------------------
    const fuelTankGroup = new THREE.Group()
    const tankShellMat = makeGunmetal('fuel_tank', true)
    const tankSteelMat = makeDarkSteel('fuel_tank')
    const tankAlumMat = makeBrushedAlum('fuel_tank')
    const tankCastMat = makeCastAlum('fuel_tank')

    const tankCyl = new THREE.Mesh(new THREE.CylinderGeometry(1.48, 1.48, 3.6, 32), tankShellMat)
    tankCyl.rotation.z = Math.PI / 2
    tankCyl.position.y = 0.62
    addCadEdges(tankCyl, edgeMat, 35)
    fuelTankGroup.add(tankCyl)

    const tankSideCapGroup = new THREE.Group()
    const domeGeo = new THREE.SphereGeometry(1.46, 28, 18)
    const flangeGeo = new THREE.CylinderGeometry(1.62, 1.62, 0.16, 32)
    for (const side of [-1, 1]) {
      const targetParent = side === -1 ? tankSideCapGroup : fuelTankGroup
      const dome = new THREE.Mesh(domeGeo, tankSteelMat)
      dome.position.set(side * 1.82, 0.62, 0)
      dome.scale.set(0.38, 1, 1)
      targetParent.add(dome)
      const flange = new THREE.Mesh(flangeGeo, tankAlumMat)
      flange.rotation.z = Math.PI / 2
      flange.position.set(side * 1.78, 0.62, 0)
      addCadEdges(flange, edgeMat, 30)
      targetParent.add(flange)
      for (let b = 0; b < 8; b++) {
        const a = (b / 8) * Math.PI * 2
        const bolt = new THREE.Mesh(boltGeo, tankAlumMat)
        bolt.rotation.z = Math.PI / 2
        bolt.position.set(side * 1.86, 0.62 + Math.cos(a) * 1.54, Math.sin(a) * 1.54)
        targetParent.add(bolt)
      }
    }
    fuelTankGroup.add(tankSideCapGroup)

    const skid = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.16, 2.3), tankSteelMat)
    skid.position.set(0, -1.52, 0)
    addCadEdges(skid, edgeMat)
    fuelTankGroup.add(skid)
    for (const sx of [-1.15, 1.15]) {
      const bracket = new THREE.Mesh(new THREE.BoxGeometry(0.34, 1.15, 2.15), tankCastMat)
      bracket.position.set(sx, -0.92, 0)
      addCadEdges(bracket, edgeMat)
      fuelTankGroup.add(bracket)
      const strap = new THREE.Mesh(new THREE.TorusGeometry(1.51, 0.045, 8, 32), tankAlumMat)
      strap.rotation.y = Math.PI / 2
      strap.position.set(sx, 0.62, 0)
      fuelTankGroup.add(strap)
    }

    const gaugeHousing = new THREE.Mesh(new THREE.BoxGeometry(2.35, 0.24, 0.14), tankSteelMat)
    gaugeHousing.position.set(0, 0.62, 1.46)
    addCadEdges(gaugeHousing, edgeMat)
    fuelTankGroup.add(gaugeHousing)
    const tankGaugeMat = registerMat(new THREE.MeshStandardMaterial({
      color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.65, roughness: 0.25, metalness: 0.2,
    }), 'fuel_tank')
    const gaugeBar = new THREE.Mesh(new THREE.BoxGeometry(2.15, 0.10, 0.08), tankGaugeMat)
    gaugeBar.position.set(0, 0.62, 1.52)
    fuelTankGroup.add(gaugeBar)

    tagSubtree(fuelTankGroup, { kind: 'subsystem', id: 'fuel_tank' })
    fuelTankGroup.position.set(-8.6, 0, 0)
    root.add(fuelTankGroup)

    // ------------------------------------------------------------------
    // 2. FUEL LINES & INJECTORS
    // ------------------------------------------------------------------
    const fuelLinesGroup = new THREE.Group()
    const lineAlumMat = makeBrushedAlum('fuel_lines')
    const lineSteelMat = makeDarkSteel('fuel_lines')
    const pipeCurveTop = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-6.45, 0.88, -0.52),
      new THREE.Vector3(-5.25, 1.48, -0.82),
      new THREE.Vector3(-4.10, 1.32, -0.92),
    ])
    const pipeCurveBot = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-6.45, 0.36, 0.52),
      new THREE.Vector3(-5.25, 1.02, 0.82),
      new THREE.Vector3(-4.10, 1.32, 0.92),
    ])
    const fuelPipeMat = registerMat(new THREE.MeshStandardMaterial({
      color: 0x334155, metalness: 0.35, roughness: 0.18, transparent: true, opacity: 0.48,
      emissive: 0x0ea5e9, emissiveIntensity: 0.15,
    }), 'fuel_lines')
    for (const curve of [pipeCurveTop, pipeCurveBot]) {
      fuelLinesGroup.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 32, 0.11, 12, false), fuelPipeMat))
      for (const u of [0.06, 0.5, 0.94]) {
        const pt = curve.getPointAt(u)
        const tan = curve.getTangentAt(u)
        const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 0.14, 14), lineAlumMat)
        collar.position.copy(pt)
        collar.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tan)
        fuelLinesGroup.add(collar)
      }
    }
    const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 2.35, 16), lineAlumMat)
    rail.rotation.x = Math.PI / 2
    rail.position.set(-4.10, 1.32, 0)
    addCadEdges(rail, edgeMat, 30)
    fuelLinesGroup.add(rail)
    for (const nz of [-0.88, 0, 0.88]) {
      const nozzle = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.10, 0.45, 12), lineSteelMat)
      nozzle.rotation.z = Math.PI / 2
      nozzle.position.set(-3.86, 1.32, nz)
      fuelLinesGroup.add(nozzle)
    }

    const dashMat = registerMat(new THREE.MeshStandardMaterial({
      color: 0x38bdf8, emissive: 0x38bdf8, emissiveIntensity: 1.35, roughness: 0.2,
    }), 'fuel_lines')
    const dashGeo = new THREE.CapsuleGeometry(0.042, 0.34, 4, 8)
    const dashes: { mesh: THREE.Mesh; curve: THREE.CatmullRomCurve3; offset: number }[] = []
    for (let i = 0; i < 14; i++) {
      const mesh = new THREE.Mesh(dashGeo, dashMat)
      const curve = i % 2 === 0 ? pipeCurveTop : pipeCurveBot
      fuelLinesGroup.add(mesh)
      dashes.push({ mesh, curve, offset: i / 14 })
    }
    tagSubtree(fuelLinesGroup, { kind: 'subsystem', id: 'fuel_lines' })
    root.add(fuelLinesGroup)

    // ------------------------------------------------------------------
    // 3. ENGINE BLOCK (Billet Twin-Bank Housing + Cutaway Panels + 40 Finned Cylinders)
    // ------------------------------------------------------------------
    const engineBlockGroup = new THREE.Group()
    const blockHousingGroup = new THREE.Group()
    const blockGunmetalMat = makeGunmetal('engine_block', true, true)
    const blockSteelMat = makeDarkSteel('engine_block', true)
    const blockAlumMat = makeBrushedAlum('engine_block', true)
    const blockCastMat = makeCastAlum('engine_block', false, true)

    const internalCrank = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 8.0, 18), blockAlumMat)
    internalCrank.rotation.z = Math.PI / 2
    internalCrank.position.set(0, -0.52, 0)
    blockHousingGroup.add(internalCrank)

    const backWall = new THREE.Mesh(new THREE.BoxGeometry(8.3, 1.28, 1.55), blockGunmetalMat)
    backWall.position.set(0, -0.52, -0.85)
    addCadEdges(backWall, edgeMat)
    blockHousingGroup.add(backWall)

    const sump = new THREE.Mesh(new THREE.BoxGeometry(7.7, 0.42, 2.55), blockSteelMat)
    sump.position.set(0, -1.36, 0)
    addCadEdges(sump, edgeMat)
    blockHousingGroup.add(sump)

    const frontCoverGroup = new THREE.Group()
    const frontWall = new THREE.Mesh(new THREE.BoxGeometry(8.3, 1.28, 1.55), blockGunmetalMat)
    frontWall.position.set(0, -0.52, 0.85)
    addCadEdges(frontWall, edgeMat)
    frontCoverGroup.add(frontWall)
    blockHousingGroup.add(frontCoverGroup)

    const topCoverGroup = new THREE.Group()
    for (const vz of [-1.42, 0, 1.42]) {
      const deckRail = new THREE.Mesh(new THREE.BoxGeometry(8.42, 0.14, 0.24), blockAlumMat)
      deckRail.position.set(0, 0.16, vz)
      addCadEdges(deckRail, edgeMat)
      topCoverGroup.add(deckRail)
    }
    blockHousingGroup.add(topCoverGroup)

    const sideCoverGroup = new THREE.Group()
    for (let rx = -3.4; rx <= 3.41; rx += 1.36) {
      const rib = new THREE.Mesh(new THREE.BoxGeometry(0.12, 1.02, 3.38), blockCastMat)
      rib.position.set(rx, -0.52, 0)
      sideCoverGroup.add(rib)
    }
    blockHousingGroup.add(sideCoverGroup)

    tagSubtree(blockHousingGroup, { kind: 'subsystem', id: 'engine_block' })
    engineBlockGroup.add(blockHousingGroup)

    const bankAGroup = new THREE.Group()
    const bankBGroup = new THREE.Group()
    engineBlockGroup.add(bankAGroup)
    engineBlockGroup.add(bankBGroup)
    root.add(engineBlockGroup)

    const sleeveGeo = new THREE.CylinderGeometry(0.165, 0.175, 1.18, 18)
    const finGeo = new THREE.CylinderGeometry(0.205, 0.205, 0.045, 18)
    const thermalBandGeo = new THREE.CylinderGeometry(0.195, 0.195, 0.16, 18)
    const pistonCapGeo = new THREE.CylinderGeometry(0.185, 0.185, 0.11, 18)
    const pistonPinGeo = new THREE.CylinderGeometry(0.06, 0.06, 0.16, 12)
    resources.extraGeometries.push(
      boltGeo, domeGeo, flangeGeo, dashGeo,
      sleeveGeo, finGeo, thermalBandGeo, pistonCapGeo, pistonPinGeo,
    )
    let cylinderEntries: CylinderMeshEntry[] = []

    const rebuildCylinders = (count: number) => {
      for (const entry of cylinderEntries) {
        entry.group.parent?.remove(entry.group)
        entry.sleeveMat.dispose()
        entry.ringMat.dispose()
        entry.capMat.dispose()
      }
      cylinderEntries = []
      const n = Math.max(1, count)
      const perBank = Math.ceil(n / 2)
      const span = 7.45
      const spacing = perBank > 1 ? span / (perBank - 1) : 0
      for (let i = 0; i < n; i++) {
        const bank: 0 | 1 = i < perBank ? 0 : 1
        const slotInBank = bank === 0 ? i : i - perBank
        const x = perBank > 1 ? -span / 2 + slotInBank * spacing : 0
        const bankSign = bank === 0 ? -1 : 1
        const z = bankSign * 0.84
        const group = new THREE.Group()
        group.position.set(x, 0.16, z)
        group.rotation.x = bankSign * 0.19

        const sleeveMat = new THREE.MeshStandardMaterial({
          color: 0x262d36, metalness: 0.78, roughness: 0.34, envMapIntensity: 1.1,
          clippingPlanes: [blockClipPlane], side: THREE.DoubleSide,
        })
        const ringMat = new THREE.MeshStandardMaterial({
          color: 0x64748b, emissive: 0x38bdf8, emissiveIntensity: 0.3, metalness: 0.55, roughness: 0.28,
          clippingPlanes: [blockClipPlane], side: THREE.DoubleSide,
        })
        const capMat = new THREE.MeshStandardMaterial({
          color: 0x8a95a5, metalness: 0.88, roughness: 0.22, envMapIntensity: 1.25,
          clippingPlanes: [blockClipPlane], side: THREE.DoubleSide,
        })

        const sleeve = new THREE.Mesh(sleeveGeo, sleeveMat)
        sleeve.position.y = 0.59
        group.add(sleeve)
        for (const fy of [0.32, 0.54, 0.76]) {
          const fin = new THREE.Mesh(finGeo, blockSteelMat)
          fin.position.y = fy
          group.add(fin)
        }
        const band = new THREE.Mesh(thermalBandGeo, ringMat)
        band.position.y = 1.02
        group.add(band)
        const cap = new THREE.Mesh(pistonCapGeo, capMat)
        cap.position.y = 1.22
        group.add(cap)
        const pin = new THREE.Mesh(pistonPinGeo, blockAlumMat)
        pin.position.y = 1.32
        group.add(pin)

        tagSubtree(group, { kind: 'layer', layer: i })
        ;(bank === 0 ? bankAGroup : bankBGroup).add(group)
        cylinderEntries.push({ layer: i, bank, group, sleeveMat, ringMat, capMat, bankSign })
      }
    }
    rebuildCylindersRef.current = rebuildCylinders
    rebuildCylinders(stateRef.current.cylinders.length)

    // ------------------------------------------------------------------
    // 4. BYPASS MANIFOLD / TURBO (HotRod)
    // ------------------------------------------------------------------
    const hotrodGroup = new THREE.Group()
    const voluteMat = makeCastAlum('hotrod_turbo', true)
    const turboAlumMat = makeBrushedAlum('hotrod_turbo')
    const turboGunmetalMat = makeGunmetal('hotrod_turbo')
    const turboSteelMat = makeDarkSteel('hotrod_turbo')

    const volutePos = new THREE.Vector3(0, 1.28, 3.25)
    const volute = new THREE.Mesh(createVoluteGeometry(), voluteMat)
    volute.position.copy(volutePos)
    addCadEdges(volute, edgeMat, 28)
    hotrodGroup.add(volute)

    const turboFrontShroud = new THREE.Mesh(new THREE.CylinderGeometry(0.68, 0.74, 0.42, 24, 1, true), turboAlumMat)
    turboFrontShroud.rotation.x = Math.PI / 2
    turboFrontShroud.position.set(0, 1.28, 3.44)
    hotrodGroup.add(turboFrontShroud)

    const backplate = new THREE.Mesh(new THREE.CylinderGeometry(0.74, 0.74, 0.14, 24), turboGunmetalMat)
    backplate.rotation.x = Math.PI / 2
    backplate.position.set(0, 1.28, 3.04)
    hotrodGroup.add(backplate)

    const impellerGroup = new THREE.Group()
    impellerGroup.position.set(0, 1.28, 3.30)
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.22, 0.34, 16), turboSteelMat)
    hub.rotation.x = Math.PI / 2
    impellerGroup.add(hub)
    const bladeGeo = new THREE.BoxGeometry(0.065, 0.46, 0.22)
    for (let b = 0; b < 8; b++) {
      const blade = new THREE.Mesh(bladeGeo, turboSteelMat)
      const angle = (b / 8) * Math.PI * 2
      blade.position.set(Math.cos(angle) * 0.32, Math.sin(angle) * 0.32, 0)
      blade.rotation.z = angle + 0.45
      blade.rotation.y = 0.32
      impellerGroup.add(blade)
    }
    hotrodGroup.add(impellerGroup)

    const wastegateMat = registerMat(new THREE.MeshStandardMaterial({
      color: 0x3f4754, emissive: 0xf59e0b, emissiveIntensity: 0.0, metalness: 0.65, roughness: 0.25,
    }), 'hotrod_turbo')
    const wastegateRing = new THREE.Mesh(new THREE.TorusGeometry(0.66, 0.038, 10, 32), wastegateMat)
    wastegateRing.position.set(0, 1.28, 3.64)
    hotrodGroup.add(wastegateRing)

    const bypassLeft = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.98, 1.28, 3.22),
      new THREE.Vector3(-2.35, 1.72, 2.35),
      new THREE.Vector3(-2.95, 0.35, 1.56),
    ])
    const bypassRight = new THREE.CatmullRomCurve3([
      new THREE.Vector3(1.06, 1.44, 3.22),
      new THREE.Vector3(2.35, 1.72, 2.35),
      new THREE.Vector3(2.95, 0.35, 1.56),
    ])
    for (const runner of [bypassLeft, bypassRight]) {
      hotrodGroup.add(new THREE.Mesh(new THREE.TubeGeometry(runner, 24, 0.14, 12, false), voluteMat))
      const endFlange = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 0.09, 14), turboAlumMat)
      endFlange.position.copy(runner.getPointAt(0.95))
      endFlange.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), runner.getTangentAt(0.95))
      hotrodGroup.add(endFlange)
    }
    tagSubtree(hotrodGroup, { kind: 'subsystem', id: 'hotrod_turbo' })
    root.add(hotrodGroup)

    // ------------------------------------------------------------------
    // 5. FLYWHEEL & COOLING RESERVOIR
    // ------------------------------------------------------------------
    const flywheelRootGroup = new THREE.Group()
    const flywheelSubGroup = new THREE.Group()
    const reservoirSubGroup = new THREE.Group()
    const fwAlumMat = makeBrushedAlum('flywheel_cooling')
    const fwGunmetalMat = makeGunmetal('flywheel_cooling')
    const fwCastMat = makeCastAlum('flywheel_cooling')
    const fwSteelMat = makeDarkSteel('flywheel_cooling')

    // Avoid Three.js `transmission` in low-footprint Live mode: transmission
    // silently allocates a full-screen HalfFloat MSAA offscreen render target
    // and renders the entire opaque scene twice every frame.
    const smokedGlassMat = lowFootprint
      ? registerMat(new THREE.MeshStandardMaterial({
          color: 0x334155, metalness: 0.14, roughness: 0.16,
          transparent: true, opacity: 0.34, depthWrite: false, envMapIntensity: 1.15,
        }), 'flywheel_cooling')
      : registerMat(new THREE.MeshPhysicalMaterial({
          color: 0x1e293b, metalness: 0.08, roughness: 0.14, transmission: 0.68,
          thickness: 0.55, ior: 1.45, transparent: true, opacity: 0.42, envMapIntensity: 1.3,
        }), 'flywheel_cooling')

    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.20, 0.20, 2.7, 18), fwAlumMat)
    shaft.rotation.z = Math.PI / 2
    shaft.position.set(-1.55, -0.35, 0)
    flywheelSubGroup.add(shaft)
    const coupling = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.34, 0.28, 18), fwSteelMat)
    coupling.rotation.z = Math.PI / 2
    coupling.position.set(-2.35, -0.35, 0)
    addCadEdges(coupling, edgeMat, 30)
    flywheelSubGroup.add(coupling)

    const wheelSpin = new THREE.Group()
    wheelSpin.position.set(-0.35, -0.35, 0)
    const wheelRim = new THREE.Mesh(new THREE.TorusGeometry(1.38, 0.19, 12, 36), fwAlumMat)
    wheelRim.rotation.y = Math.PI / 2
    wheelSpin.add(wheelRim)
    const wheelWeb = new THREE.Mesh(new THREE.CylinderGeometry(1.22, 1.22, 0.14, 32), fwGunmetalMat)
    wheelWeb.rotation.z = Math.PI / 2
    addCadEdges(wheelWeb, edgeMat, 30)
    wheelSpin.add(wheelWeb)
    const wheelHub = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.46, 0.38, 24), fwAlumMat)
    wheelHub.rotation.z = Math.PI / 2
    wheelSpin.add(wheelHub)
    for (let b = 0; b < 8; b++) {
      const a = (b / 8) * Math.PI * 2
      const bolt = new THREE.Mesh(boltGeo, fwSteelMat)
      bolt.rotation.z = Math.PI / 2
      bolt.position.set(0.20, Math.cos(a) * 0.33, Math.sin(a) * 0.33)
      wheelSpin.add(bolt)
    }
    const slotGeo = new THREE.BoxGeometry(0.18, 0.34, 0.14)
    for (let s = 0; s < 6; s++) {
      const a = (s / 6) * Math.PI * 2
      const slot = new THREE.Mesh(slotGeo, fwCastMat)
      slot.position.set(0, Math.cos(a) * 0.84, Math.sin(a) * 0.84)
      slot.rotation.x = a
      wheelSpin.add(slot)
    }
    const toothGeo = new THREE.BoxGeometry(0.32, 0.16, 0.14)
    for (let t = 0; t < 18; t++) {
      const a = (t / 18) * Math.PI * 2
      const tooth = new THREE.Mesh(toothGeo, fwAlumMat)
      tooth.position.set(0, Math.cos(a) * 1.60, Math.sin(a) * 1.60)
      tooth.rotation.x = a
      wheelSpin.add(tooth)
    }
    flywheelSubGroup.add(wheelSpin)

    const resX = 1.75
    const tankGlass = new THREE.Mesh(new THREE.CylinderGeometry(1.02, 1.02, 2.95, 32), smokedGlassMat)
    tankGlass.position.set(resX, 0.22, 0)
    reservoirSubGroup.add(tankGlass)
    const resBottom = new THREE.Mesh(new THREE.CylinderGeometry(1.14, 1.18, 0.28, 32), fwCastMat)
    resBottom.position.set(resX, -1.36, 0)
    addCadEdges(resBottom, edgeMat, 30)
    reservoirSubGroup.add(resBottom)

    const resTopCapGroup = new THREE.Group()
    const resTop = new THREE.Mesh(new THREE.CylinderGeometry(1.14, 1.14, 0.24, 32), fwCastMat)
    resTop.position.set(resX, 1.80, 0)
    addCadEdges(resTop, edgeMat, 30)
    resTopCapGroup.add(resTop)
    const pressureCap = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.42, 0.18, 20), fwAlumMat)
    pressureCap.position.set(resX, 1.98, 0)
    addCadEdges(pressureCap, edgeMat, 30)
    resTopCapGroup.add(pressureCap)
    reservoirSubGroup.add(resTopCapGroup)

    const rodGeo = new THREE.CylinderGeometry(0.036, 0.036, 3.16, 8)
    for (let r = 0; r < 4; r++) {
      const a = (r / 4) * Math.PI * 2 + Math.PI / 4
      const rod = new THREE.Mesh(rodGeo, fwAlumMat)
      rod.position.set(resX + Math.cos(a) * 1.08, 0.22, Math.sin(a) * 1.08)
      reservoirSubGroup.add(rod)
    }
    const ceilingMat = registerMat(new THREE.MeshStandardMaterial({
      color: 0xdc2626, emissive: 0xdc2626, emissiveIntensity: 0.65, roughness: 0.28,
    }), 'flywheel_cooling')
    const ceilingRing = new THREE.Mesh(new THREE.TorusGeometry(1.04, 0.035, 10, 32), ceilingMat)
    ceilingRing.rotation.x = Math.PI / 2
    ceilingRing.position.set(resX, 1.46, 0)
    reservoirSubGroup.add(ceilingRing)

    const fluidMat = registerMat(new THREE.MeshStandardMaterial({
      color: 0x0ea5e9, emissive: 0x0284c7, emissiveIntensity: 0.42,
      transparent: true, opacity: 0.72, roughness: 0.16, metalness: 0.1,
    }), 'flywheel_cooling')
    const fluidMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.90, 0.90, 2.7, 28), fluidMat)
    fluidMesh.position.set(resX, -1.22, 0)
    reservoirSubGroup.add(fluidMesh)

    resources.extraGeometries.push(bladeGeo, slotGeo, toothGeo, rodGeo)

    flywheelRootGroup.add(flywheelSubGroup)
    flywheelRootGroup.add(reservoirSubGroup)
    tagSubtree(flywheelRootGroup, { kind: 'subsystem', id: 'flywheel_cooling' })
    flywheelRootGroup.position.set(7.0, 0, 0)
    root.add(flywheelRootGroup)

    // ------------------------------------------------------------------
    // Raycasting: click-to-select & hover (drag-safe, ignores hidden parts)
    // ------------------------------------------------------------------
    const raycaster = new THREE.Raycaster()
    const pointer = new THREE.Vector2()
    let downX = 0
    let downY = 0
    let hoveredKey: string | null = null

    const isObjectVisible = (obj: THREE.Object3D): boolean => {
      let cur: THREE.Object3D | null = obj
      while (cur) {
        if (!cur.visible) return false
        cur = cur.parent
      }
      return true
    }

    const pickAt = (event: PointerEvent): EngineSelection | null => {
      const rect = renderer.domElement.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return null
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(pointer, camera)
      const hits = raycaster.intersectObjects(root.children, true)
      for (const hit of hits) {
        if (hit.object instanceof THREE.LineSegments || !isObjectVisible(hit.object)) continue
        const sel = hit.object.userData.selection as EngineSelection | undefined
        if (sel) return sel
      }
      return null
    }

    const selectionKey = (sel: EngineSelection | null) =>
      sel === null ? null : sel.kind === 'layer' ? `L${sel.layer}` : sel.id

    const onPointerDown = (event: PointerEvent) => { downX = event.clientX; downY = event.clientY }
    const onPointerUp = (event: PointerEvent) => {
      if (Math.hypot(event.clientX - downX, event.clientY - downY) > 5) return
      const picked = pickAt(event)
      if (picked) {
        dirtyRef.current = true
        onSelectRef.current(picked)
      }
    }
    const onPointerMove = (event: PointerEvent) => {
      const picked = pickAt(event)
      const key = selectionKey(picked)
      if (key !== hoveredKey) {
        hoveredKey = key
        renderer.domElement.style.cursor = picked ? 'pointer' : 'grab'
        dirtyRef.current = true
        onHoverRef.current(picked)
      }
    }
    const onPointerLeave = () => {
      if (hoveredKey !== null) {
        hoveredKey = null
        dirtyRef.current = true
        onHoverRef.current(null)
      }
    }

    const domEl = renderer.domElement
    domEl.addEventListener('pointerdown', onPointerDown)
    domEl.addEventListener('pointerup', onPointerUp)
    domEl.addEventListener('pointermove', onPointerMove)
    domEl.addEventListener('pointerleave', onPointerLeave)
    resources.unsubscribers.push(() => {
      domEl.removeEventListener('pointerdown', onPointerDown)
      domEl.removeEventListener('pointerup', onPointerUp)
      domEl.removeEventListener('pointermove', onPointerMove)
      domEl.removeEventListener('pointerleave', onPointerLeave)
    })

    const resizeObserver = new ResizeObserver(() => {
      if (resources.disposed) return
      const w = Math.max(1, host.clientWidth)
      const h = Math.max(1, host.clientHeight)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
      dirtyRef.current = true
    })
    resizeObserver.observe(host)
    resources.unsubscribers.push(() => resizeObserver.disconnect())

    // ------------------------------------------------------------------
    // Render loop — throttled to ~15 fps in Live mode & skips redundant renders
    // ------------------------------------------------------------------
    let pullT = pullApartRef.current
    let lastRenderTime = 0
    let flowPhase = 0
    let renderedFrames = 0
    let skippedFrames = 0
    const tmpColor = new THREE.Color()
    const upAxis = new THREE.Vector3(0, 1, 0)
    const tmpTan = new THREE.Vector3()
    const tmpProj = new THREE.Vector3()
    const prevCamPos = camera.position.clone()
    const prevCamTarget = controls.target.clone()

    const isSelectedSubsystem = (id: SubsystemId) => {
      const sel = selectionRef.current
      return sel?.kind === 'subsystem' && sel.id === id
    }

    const assemblyOffset = (sub: SubsystemId, p: number): [number, number, number] => {
      if (sub === 'fuel_tank') return [-p * 3.0, 0, 0]
      if (sub === 'fuel_lines') return [-p * 1.25, p * 0.85, 0]
      if (sub === 'hotrod_turbo') return [0, p * 1.05, p * 2.15]
      if (sub === 'flywheel_cooling') return [p * 2.9, 0, 0]
      return [0, 0, 0]
    }

    const tick = (now: number) => {
      resources.rafId = null
      if (resources.disposed || !shownRef.current || document.hidden) return

      const isLiveMode = lowFootprintRef.current
      const smoother = liveSmootherRef.current
      const settled = isLiveMode && isLiveSmootherSettled(smoother)

      // 1. Frame pacing: throttle Live mode to ~15 fps (and ~8 fps gentle idle RPM).
      if (isLiveMode && lastRenderTime > 0) {
        const minInterval = settled && smoother.connected
          ? LIVE_IDLE_FRAME_INTERVAL_MS
          : LIVE_FRAME_INTERVAL_MS
        if (!dirtyRef.current && !cameraInteracting && !activeGoalRef.current && (now - lastRenderTime) < minInterval - 1) {
          skippedFrames += 1
          resources.rafId = requestAnimationFrame(tick)
          return
        }
      }

      const dt = lastRenderTime > 0
        ? Math.min(0.15, Math.max(0.001, (now - lastRenderTime) / 1000))
        : 0.016

      // Smooth damped camera goal animation.
      const goal = activeGoalRef.current
      if (goal) {
        const k = Math.min(1, dt * 6.5)
        camera.position.lerp(goal.pos, k)
        controls.target.lerp(goal.target, k)
        if (camera.position.distanceTo(goal.pos) < 0.04 && controls.target.distanceTo(goal.target) < 0.04) {
          activeGoalRef.current = null
        }
        dirtyRef.current = true
      }

      controls.update()
      const cameraMoved =
        camera.position.distanceToSquared(prevCamPos) > 1e-8 ||
        controls.target.distanceToSquared(prevCamTarget) > 1e-8

      const pullMoving = Math.abs(pullApartRef.current - pullT) > 1e-3

      // Step fixed-size Live smoother if in Live mode.
      const smootherChanged = isLiveMode ? stepLiveSmoother(smoother, dt) : false

      // Skip redundant renderer.render() when nothing changed and camera isn't moving:
      // - In Live mode when disconnected and settled to rest
      // - In Replay/Inspect when paused and camera/transitions are stationary
      const liveIdleSpin = isLiveMode && smoother.connected
      const activeMotion = isLiveMode
        ? (smootherChanged || liveIdleSpin)
        : !animationPausedRef.current

      if (renderedFrames > 0 && !dirtyRef.current && !cameraMoved && !pullMoving && !activeMotion) {
        skippedFrames += 1
        resources.rafId = requestAnimationFrame(tick)
        return
      }

      lastRenderTime = now
      dirtyRef.current = false
      prevCamPos.copy(camera.position)
      prevCamTarget.copy(controls.target)

      const cur = stateRef.current
      const mode = pathModeRef.current
      const guided = isGuidedPath(mode)
      const steps: readonly PathStep[] = guided ? PATH_STEPS[mode] : []
      const activeStep = guided ? steps[Math.min(pathStepRef.current, steps.length - 1)] ?? null : null
      const focusSet = activeStep ? new Set<SubsystemId>(activeStep.focusSubsystems) : null

      // Continuous Pull-apart interpolation.
      pullT += (pullApartRef.current - pullT) * Math.min(1, dt * 8)
      if (Math.abs(pullApartRef.current - pullT) < 1e-3) pullT = pullApartRef.current
      fuelTankGroup.position.x = -8.6 - pullT * 3.0
      fuelLinesGroup.position.set(-pullT * 1.25, pullT * 0.85, 0)
      hotrodGroup.position.set(0, pullT * 1.05, pullT * 2.15)
      flywheelRootGroup.position.x = 7.0 + pullT * 2.9

      // Parts visibility toggles from searchable Parts drawer.
      const hidden = hiddenPartsRef.current
      fuelTankGroup.visible = !hidden.tank_vessel
      fuelLinesGroup.visible = !hidden.fuel_manifold
      blockHousingGroup.visible = !hidden.block_housing
      bankAGroup.visible = !hidden.bank_a
      bankBGroup.visible = !hidden.bank_b
      hotrodGroup.visible = !hidden.turbo_housing
      flywheelSubGroup.visible = !hidden.flywheel_assembly
      reservoirSubGroup.visible = !hidden.coolant_reservoir

      // Inside cutaway panels & local clipping plane slice.
      const cut = cutawayRef.current
      const inside = mode === 'inside'
      topCoverGroup.visible = !(inside && cut.topOff)
      resTopCapGroup.visible = !(inside && cut.topOff)
      frontCoverGroup.visible = !(inside && cut.frontOff)
      turboFrontShroud.visible = !(inside && cut.frontOff)
      sideCoverGroup.visible = !(inside && cut.sideOff)
      tankSideCapGroup.visible = !(inside && cut.sideOff)

      if (inside && cut.slice > 0) {
        const sliceX = 4.35 - (cut.slice / 100) * 8.7
        blockClipPlane.constant = sliceX
        clipIndicator.visible = true
        clipIndicator.position.x = sliceX
      } else {
        blockClipPlane.constant = 12
        clipIndicator.visible = false
      }

      // Ghost-out unrelated subsystems during guided path modes + X-Ray housing toggle.
      const isXray = xrayRef.current
      edgeMat.opacity = isXray ? 0.78 : guided ? 0.34 : 0.26
      for (const item of ghostables) {
        const ghosted = focusSet !== null && !focusSet.has(item.subsystem)
        const wantTrans = ghosted || (isXray && item.isXrayHousing) || item.baseTransparent
        const wantOpacity = ghosted ? 0.13 : (isXray && item.isXrayHousing) ? 0.24 : item.baseOpacity
        const wantDepthWrite = ghosted ? false : (isXray && item.isXrayHousing) ? false : item.baseDepthWrite
        if (item.mat.transparent !== wantTrans || item.mat.depthWrite !== wantDepthWrite) {
          item.mat.transparent = wantTrans
          item.mat.depthWrite = wantDepthWrite
          item.mat.needsUpdate = true
        }
        item.mat.opacity = wantOpacity
      }

      const speed = speedScaleRef.current
      const lerpFactor = Math.min(1, dt * 8.5)

      // 1. Fuel tank residency gauge bar & highlight.
      const residency = isLiveMode ? smoother.cacheResidency : cur.fuelTank.fillLevel
      const targetGaugeX = Math.max(0.1, Math.min(1, residency))
      gaugeBar.scale.x += (targetGaugeX - gaugeBar.scale.x) * lerpFactor
      gaugeBar.position.x = -(2.15 * (1 - gaugeBar.scale.x)) / 2
      tankGaugeMat.emissiveIntensity = isSelectedSubsystem('fuel_tank') || focusSet?.has('fuel_tank')
        ? 1.35
        : 0.4 + targetGaugeX * 0.5

      // 2. Directional flow dashes along fuel lines (SSD MiB/s + demand misses).
      const intensity = isLiveMode ? smoother.fuelIntensity : cur.fuelLines.intensity
      const flowSpeed = isLiveMode ? smoother.fuelFlowSpeed : cur.fuelLines.flowSpeed
      if (!animationPausedRef.current) {
        flowPhase = (flowPhase + dt * flowSpeed * speed * 0.62) % 1
      }
      thermalRingColor(intensity, tmpColor)
      dashMat.color.lerp(tmpColor, lerpFactor)
      dashMat.emissive.lerp(tmpColor, lerpFactor)
      const targetDashEmissive = focusSet && !focusSet.has('fuel_lines')
        ? 0.15
        : 0.55 + intensity * 1.45
      dashMat.emissiveIntensity += (targetDashEmissive - dashMat.emissiveIntensity) * lerpFactor
      fuelPipeMat.emissive.lerp(tmpColor, lerpFactor)
      const targetPipeEmissive = 0.06 + intensity * 0.34 + (isSelectedSubsystem('fuel_lines') ? 0.45 : 0)
      fuelPipeMat.emissiveIntensity += (targetPipeEmissive - fuelPipeMat.emissiveIntensity) * lerpFactor
      for (const d of dashes) {
        const u = (flowPhase + d.offset) % 1
        d.curve.getPointAt(u, d.mesh.position)
        d.curve.getTangentAt(u, tmpTan)
        d.mesh.quaternion.setFromUnitVectors(upAxis, tmpTan)
      }

      // 3. Engine block & 40 finned cylinders (per-layer live pulse + smooth decay).
      const blockGhosted = focusSet !== null && !focusSet.has('engine_block')
      blockGunmetalMat.emissive.setHex(isSelectedSubsystem('engine_block') ? 0x1d4ed8 : 0x000000)
      blockGunmetalMat.emissiveIntensity = isSelectedSubsystem('engine_block') ? 0.35 : 0
      const selLayer = selectionRef.current?.kind === 'layer' ? selectionRef.current.layer : -1
      const activeScrub = inside ? scrubLayerRef.current : -1
      const layerKind = activeStep?.focusLayerKind

      for (let i = 0; i < cylinderEntries.length; i++) {
        const entry = cylinderEntries[i]!
        const cyl = cur.cylinders[i]
        if (!cyl) continue
        const heat = isLiveMode ? (smoother.layerHeat[i] ?? cyl.heat) : cyl.heat
        const pulse = isLiveMode ? (smoother.layerPulse[i] ?? 0) : (cyl.pulse ?? 0)
        const isScrub = activeScrub === entry.layer
        const targetZ = entry.bankSign * (0.84 + pullT * 0.65)
        const targetY = 0.16 + (isScrub ? 0.22 : pulse * 0.09)
        entry.group.position.z += (targetZ - entry.group.position.z) * lerpFactor
        entry.group.position.y += (targetY - entry.group.position.y) * lerpFactor
        entry.group.scale.x += (cyl.diameterScale - entry.group.scale.x) * lerpFactor
        entry.group.scale.z += (cyl.diameterScale - entry.group.scale.z) * lerpFactor
        entry.group.scale.y += (cyl.heightScale - entry.group.scale.y) * lerpFactor

        let layerGhosted = blockGhosted
        if (!blockGhosted && layerKind && layerKind !== 'all') {
          if (layerKind === 'deltanet') layerGhosted = entry.layer % 4 === 3
          else if (layerKind === 'qsa') layerGhosted = entry.layer % 4 !== 3
          else if (layerKind === 'ngram') layerGhosted = entry.layer !== 2
        }
        const cylOp = layerGhosted ? 0.14 : 1.0
        for (const m of [entry.sleeveMat, entry.ringMat, entry.capMat]) {
          if (m.transparent !== layerGhosted) {
            m.transparent = layerGhosted
            m.depthWrite = !layerGhosted
            m.needsUpdate = true
          }
          m.opacity = cylOp
        }

        thermalRingColor(heat, tmpColor)
        if (isScrub) tmpColor.setHex(entry.layer === 2 ? 0xa855f7 : entry.layer % 4 === 3 ? 0xf59e0b : 0x38bdf8)
        entry.ringMat.color.lerp(tmpColor, lerpFactor)
        entry.ringMat.emissive.lerp(tmpColor, lerpFactor)
        const isSel = selLayer === entry.layer || isScrub
        const isHov = hoveredKey === `L${entry.layer}`
        const targetRingEmissive = layerGhosted
          ? 0.05
          : isSel
            ? 1.65
            : isHov
              ? 0.95
              : 0.24 + heat * 0.92 + pulse * 0.95
        entry.ringMat.emissiveIntensity += (targetRingEmissive - entry.ringMat.emissiveIntensity) * lerpFactor
        entry.sleeveMat.emissive.lerp(tmpColor, lerpFactor)
        const targetSleeveEmissive = layerGhosted
          ? 0
          : isSel
            ? 0.38
            : isHov
              ? 0.18
              : (heat > 0.65 ? (heat - 0.65) * 0.45 : 0) + pulse * 0.26
        entry.sleeveMat.emissiveIntensity += (targetSleeveEmissive - entry.sleeveMat.emissiveIntensity) * lerpFactor
        entry.capMat.emissive.setHex(isSel ? 0x38bdf8 : 0x000000)
        entry.capMat.emissiveIntensity = layerGhosted ? 0 : isSel ? 0.65 : 0
      }

      // 4. HotRod turbo wheel & wastegate bypass ring (stand-ins/tok & spool intensity).
      const glow = isLiveMode ? smoother.turboSpool : cur.hotrod.glow
      const spinning = (isLiveMode ? glow > 0.02 : cur.hotrod.active && glow > 0.05)
      if (!animationPausedRef.current) {
        impellerGroup.rotation.z -= dt * speed * (spinning ? 2.0 + glow * 9.0 : 0.1)
      }
      wastegateMat.emissive.setHex(glow > 0.68 ? 0xe11d48 : 0xf59e0b)
      const targetWastegate = focusSet && !focusSet.has('hotrod_turbo')
        ? 0.0 : spinning ? 0.4 + glow * 1.5 : 0.0
      wastegateMat.emissiveIntensity += (targetWastegate - wastegateMat.emissiveIntensity) * lerpFactor
      voluteMat.emissive.setHex(isSelectedSubsystem('hotrod_turbo') ? 0xd97706 : 0x000000)
      voluteMat.emissiveIntensity = isSelectedSubsystem('hotrod_turbo') ? 0.28 : 0

      // 5. Flywheel RPM (decode tok/s) & cooling reservoir (KV/memory utilization).
      const rpm = isLiveMode
        ? smoother.flywheelRpm
        : (cur.flywheel.rpmScale ?? (1.0 + cur.fuelLines.flowSpeed * 0.42))
      if (!animationPausedRef.current) {
        wheelSpin.rotation.x += dt * speed * rpm
      }
      const fill = isLiveMode ? smoother.coolingFill : cur.flywheel.fillRatio
      fluidMesh.scale.y += (fill - fluidMesh.scale.y) * lerpFactor
      fluidMesh.position.y = -1.22 + (2.7 * fluidMesh.scale.y) / 2
      if (fill >= 0.9 || cur.flywheel.pressure === 'critical') fluidMat.color.setHex(0xdc2626)
      else if (fill >= 0.78 || cur.flywheel.pressure === 'warning') fluidMat.color.setHex(0xd97706)
      else fluidMat.color.setHex(0x0ea5e9)
      fluidMat.emissive.copy(fluidMat.color)
      fluidMat.emissiveIntensity = focusSet && !focusSet.has('flywheel_cooling')
        ? 0.08
        : (isSelectedSubsystem('flywheel_cooling') ? 0.85 : 0.38)

      renderer.render(scene, camera)
      renderedFrames += 1

      // Project numbered 3D path badges directly to overlay DOM nodes (zero React churn).
      if (guided) {
        const w = host.clientWidth
        const h = host.clientHeight
        for (let i = 0; i < steps.length; i++) {
          const el = badgeElsRef.current[i]
          if (!el) continue
          const st = steps[i]!
          const off = assemblyOffset(st.anchorAssembly, pullT)
          tmpProj.set(st.anchor[0] + off[0], st.anchor[1] + off[1], st.anchor[2] + off[2]).project(camera)
          if (tmpProj.z > 1) {
            el.style.opacity = '0'
            el.style.pointerEvents = 'none'
          } else {
            const sx = (tmpProj.x * 0.5 + 0.5) * w
            const sy = (-tmpProj.y * 0.5 + 0.5) * h
            el.style.transform = `translate3d(${sx.toFixed(1)}px, ${sy.toFixed(1)}px, 0) translate(-50%, -50%)`
            el.style.opacity = '1'
            el.style.pointerEvents = 'auto'
          }
        }
      }

      resources.rafId = requestAnimationFrame(tick)
    }

    const startLoop = () => {
      if (resources.disposed || resources.rafId !== null || !shownRef.current || document.hidden) return
      dirtyRef.current = true
      resources.rafId = requestAnimationFrame(tick)
    }
    const stopLoop = () => {
      if (resources.rafId !== null) {
        cancelAnimationFrame(resources.rafId)
        resources.rafId = null
      }
    }
    resumeLoopRef.current = startLoop
    pauseLoopRef.current = stopLoop

    // Periodic lightweight diagnostics readout (1 Hz, only emits when collapsible diag panel is open).
    const diagTimer = setInterval(() => {
      if (resources.disposed || !diagEnabledRef.current || !onDiagnosticsRef.current) return
      onDiagnosticsRef.current({
        geometries: renderer.info.memory.geometries,
        textures: renderer.info.memory.textures,
        drawCalls: renderer.info.render.calls,
        triangles: renderer.info.render.triangles,
        pixelRatio,
        targetFps: lowFootprint ? LIVE_TARGET_FPS : 60,
        renderedFrames,
        skippedFrames,
        activeContexts: engineContextGuard.activeCount,
        lowFootprint,
      })
    }, 1000)
    resources.timers.push(diagTimer)

    startLoop()

    return () => {
      resumeLoopRef.current = null
      pauseLoopRef.current = null
      rebuildCylindersRef.current = null
      const report = engineContextGuard.release(resources)
      cylinderEntries = []
      if (!report.alreadyDisposed) {
        console.info(
          '[EngineBay] teardownEngineScene',
          {
            before: report.memoryBeforeDispose,
            afterSceneDispose: report.memoryAfterSceneDispose,
            disposedGeometries: report.disposedGeometries,
            disposedMaterials: report.disposedMaterials,
            disposedTextures: report.disposedTextures,
            disposedRenderTargets: report.disposedRenderTargets,
            contextLossForced: report.contextLossForced,
            canvasShrunkAndRemoved: report.canvasShrunkAndRemoved,
            activeContexts: report.activeContextsRemaining,
          },
        )
        onTeardownRef.current?.(report)
      }
    }
  }, [lowFootprint])

  const guidedSteps = isGuidedPath(pathMode) ? PATH_STEPS[pathMode] : []

  return (
    <div className="engine-canvas-wrap">
      <div ref={hostRef} className="engine-canvas-host" />
      {guidedSteps.length > 0 && (
        <div className="engine-badges-layer" aria-label="Path callout badges">
          {guidedSteps.map((st, idx) => (
            <button
              key={`${pathMode}-${st.step}`}
              ref={(el) => { badgeElsRef.current[idx] = el }}
              type="button"
              className={`engine-badge ${idx === pathStepIndex ? 'active' : ''}`}
              onClick={() => onSelectStep(idx)}
              title={`${st.step}. ${st.shortLabel}`}
            >
              <span>{st.step}</span>
              <em>{st.shortLabel}</em>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
