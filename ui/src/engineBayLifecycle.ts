// Ignition state machine, auto-off timer logic, and auto-kill trigger helpers
// for Engine Bay. Kept pure and DOM-optional for direct `node --test` coverage.

export type EnginePowerMode = 'off' | 'live' | 'replay' | 'inspect'
export type AutoOffPreset = 120 | 180 | 300 | null
export type ParkedReason =
  | null
  | 'manual_stop'
  | 'tab_switch'
  | 'window_hidden'
  | 'auto_off_timer'

export interface AutoOffOption {
  label: string
  seconds: AutoOffPreset
}

export const DEFAULT_AUTO_OFF_SEC: AutoOffPreset = 180
export const EXTEND_AUTO_OFF_SEC = 120

export const AUTO_OFF_OPTIONS: readonly AutoOffOption[] = [
  { label: '2m', seconds: 120 },
  { label: '3m', seconds: 180 },
  { label: '5m', seconds: 300 },
  { label: 'Manual', seconds: null },
]

export interface EngineIgnitionState {
  /** 'off' = cold parked state (zero WebGL). */
  power: EnginePowerMode
  /** Replay run picker expanded while parked (still zero WebGL until a run is chosen). */
  replayPickerOpen: boolean
  /** Auto-off timer duration in Live mode, or null for Manual. */
  autoOffSec: AutoOffPreset
  /** Wall-clock deadline (ms) for Live auto-off shutdown, or null when inactive. */
  autoOffDeadlineMs: number | null
  /** Cached remaining milliseconds until auto-off. */
  remainingMs: number | null
  /** Reason the engine returned to Engine Off, for parked status messaging. */
  parkedReason: ParkedReason
  /** Monotonic counter incremented each time an engine session ignites. */
  sessionId: number
}

export type EngineIgnitionAction =
  | { type: 'START_LIVE'; nowMs: number }
  | { type: 'OPEN_REPLAY_PICKER' }
  | { type: 'CLOSE_REPLAY_PICKER' }
  | { type: 'START_REPLAY' }
  | { type: 'START_INSPECT' }
  | { type: 'STOP_ENGINE'; reason: Exclude<ParkedReason, null> }
  | { type: 'SET_AUTO_OFF'; preset: AutoOffPreset; nowMs: number }
  | { type: 'EXTEND_AUTO_OFF'; nowMs: number; extraSec?: number }
  | { type: 'TICK_TIMER'; nowMs: number }
  | { type: 'DISMISS_BANNER' }

export function createInitialIgnitionState(
  autoOffSec: AutoOffPreset = DEFAULT_AUTO_OFF_SEC,
): EngineIgnitionState {
  return {
    power: 'off',
    replayPickerOpen: false,
    autoOffSec,
    autoOffDeadlineMs: null,
    remainingMs: null,
    parkedReason: null,
    sessionId: 0,
  }
}

export function engineIgnitionReducer(
  state: EngineIgnitionState,
  action: EngineIgnitionAction,
): EngineIgnitionState {
  switch (action.type) {
    case 'START_LIVE': {
      const deadline = state.autoOffSec !== null ? action.nowMs + state.autoOffSec * 1000 : null
      return {
        ...state,
        power: 'live',
        replayPickerOpen: false,
        autoOffDeadlineMs: deadline,
        remainingMs: state.autoOffSec !== null ? state.autoOffSec * 1000 : null,
        parkedReason: null,
        sessionId: state.sessionId + 1,
      }
    }

    case 'OPEN_REPLAY_PICKER': {
      if (state.power !== 'off') return state
      return { ...state, replayPickerOpen: true }
    }

    case 'CLOSE_REPLAY_PICKER': {
      if (!state.replayPickerOpen) return state
      return { ...state, replayPickerOpen: false }
    }

    case 'START_REPLAY':
      return {
        ...state,
        power: 'replay',
        replayPickerOpen: false,
        autoOffDeadlineMs: null,
        remainingMs: null,
        parkedReason: null,
        sessionId: state.sessionId + 1,
      }

    case 'START_INSPECT':
      return {
        ...state,
        power: 'inspect',
        replayPickerOpen: false,
        autoOffDeadlineMs: null,
        remainingMs: null,
        parkedReason: null,
        sessionId: state.sessionId + 1,
      }

    case 'STOP_ENGINE': {
      // Preserve an existing parked banner (e.g. auto-off expiry) if already parked.
      if (state.power === 'off') return state
      return {
        ...state,
        power: 'off',
        replayPickerOpen: false,
        autoOffDeadlineMs: null,
        remainingMs: null,
        parkedReason: action.reason,
      }
    }

    case 'SET_AUTO_OFF': {
      if (state.power !== 'live') {
        return { ...state, autoOffSec: action.preset }
      }
      const deadline = action.preset !== null ? action.nowMs + action.preset * 1000 : null
      return {
        ...state,
        autoOffSec: action.preset,
        autoOffDeadlineMs: deadline,
        remainingMs: action.preset !== null ? action.preset * 1000 : null,
      }
    }

    case 'EXTEND_AUTO_OFF': {
      if (state.power !== 'live' || state.autoOffDeadlineMs === null) return state
      const extraMs = (action.extraSec ?? EXTEND_AUTO_OFF_SEC) * 1000
      const nextDeadline = Math.max(action.nowMs, state.autoOffDeadlineMs) + extraMs
      return {
        ...state,
        autoOffDeadlineMs: nextDeadline,
        remainingMs: Math.max(0, nextDeadline - action.nowMs),
      }
    }

    case 'TICK_TIMER': {
      if (state.power !== 'live' || state.autoOffDeadlineMs === null) return state
      const rem = Math.max(0, state.autoOffDeadlineMs - action.nowMs)
      if (rem <= 0) {
        return {
          ...state,
          power: 'off',
          replayPickerOpen: false,
          autoOffDeadlineMs: null,
          remainingMs: null,
          parkedReason: 'auto_off_timer',
        }
      }
      // Quantize to displayed whole seconds so 250ms polling never causes redundant React renders.
      const quantizedMs = Math.ceil(rem / 1000) * 1000
      if (state.remainingMs === quantizedMs) return state
      return { ...state, remainingMs: quantizedMs }
    }

    case 'DISMISS_BANNER':
      return state.parkedReason === null ? state : { ...state, parkedReason: null }
  }
}

/** Whether WebGL is allowed to mount right now. Strictly false when parked, tab hidden, or map-only view. */
export function shouldMountWebGL(
  shown: boolean,
  power: EnginePowerMode,
  viewMode: '3d' | 'split' | 'map',
): boolean {
  return shown && power !== 'off' && viewMode !== 'map'
}

/** Format remaining countdown milliseconds as `m:ss` (e.g., `2:41`, `0:09`, `0:00`). */
export function formatCountdown(remainingMs: number): string {
  const totalSec = Math.ceil(Math.max(0, remainingMs) / 1000)
  const mins = Math.floor(totalSec / 60)
  const secs = totalSec % 60
  return `${mins}:${String(secs).padStart(2, '0')}`
}

/** Parked banner text shown when returning to Engine Off. */
export function parkedBannerMessage(reason: ParkedReason): string | null {
  switch (reason) {
    case 'auto_off_timer':
      return 'Engine auto-stopped to conserve RAM'
    case 'tab_switch':
      return 'Engine stopped when switching tabs to conserve RAM'
    case 'window_hidden':
      return 'Engine stopped while window was hidden or minimized to conserve RAM'
    case 'manual_stop':
      return 'Engine stopped — WebGL context released'
    case null:
      return null
  }
}

export interface VisibilityEventTarget {
  addEventListener: (type: string, listener: (event: Event) => void) => void
  removeEventListener: (type: string, listener: (event: Event) => void) => void
}

export interface VisibilityDocumentLike extends VisibilityEventTarget {
  hidden: boolean
}

/**
 * Subscribe to browser `document.visibilitychange`, `window.pagehide`, and the
 * `Stowaway.app` native `stowaway:visibility` event (forwarded from AppKit
 * `NSWindow.didChangeOcclusionStateNotification` / `didMiniaturizeNotification`
 * / `NSApplication.didHideNotification`). Invokes `onHidden()` whenever the
 * window becomes hidden, minimized, or occluded.
 */
export function attachVisibilityAutoKill(
  doc: VisibilityDocumentLike,
  win: VisibilityEventTarget,
  onHidden: () => void,
): () => void {
  const handleVisibility = () => {
    if (doc.hidden) onHidden()
  }
  const handleAppVisibility = (event: Event) => {
    const detail = (event as CustomEvent<{ visible?: boolean }>).detail
    if (detail && detail.visible === false) onHidden()
  }
  const handlePageHide = () => {
    onHidden()
  }

  doc.addEventListener('visibilitychange', handleVisibility)
  win.addEventListener('stowaway:visibility', handleAppVisibility)
  win.addEventListener('pagehide', handlePageHide)

  return () => {
    doc.removeEventListener('visibilitychange', handleVisibility)
    win.removeEventListener('stowaway:visibility', handleAppVisibility)
    win.removeEventListener('pagehide', handlePageHide)
  }
}
