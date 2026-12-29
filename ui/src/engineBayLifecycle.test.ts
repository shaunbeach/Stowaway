import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  attachVisibilityAutoKill,
  AUTO_OFF_OPTIONS,
  createInitialIgnitionState,
  DEFAULT_AUTO_OFF_SEC,
  engineIgnitionReducer,
  formatCountdown,
  parkedBannerMessage,
  shouldMountWebGL,
  type VisibilityDocumentLike,
  type VisibilityEventTarget,
} from './engineBayLifecycle.ts'

class FakeEventTarget implements VisibilityEventTarget {
  private listeners = new Map<string, Set<(event: Event) => void>>()

  addEventListener(type: string, listener: (event: Event) => void): void {
    let set = this.listeners.get(type)
    if (!set) {
      set = new Set()
      this.listeners.set(type, set)
    }
    set.add(listener)
  }

  removeEventListener(type: string, listener: (event: Event) => void): void {
    this.listeners.get(type)?.delete(listener)
  }

  emit(type: string, event: Event = { type } as Event): void {
    for (const listener of this.listeners.get(type) ?? []) listener(event)
  }

  listenerCount(type: string): number {
    return this.listeners.get(type)?.size ?? 0
  }
}

describe('Engine Bay ignition lifecycle', () => {
  it('defaults to cold Engine Off with zero WebGL mounted and keeps WebGL off while Replay picker is open', () => {
    let state = createInitialIgnitionState()
    assert.equal(state.power, 'off')
    assert.equal(state.autoOffSec, DEFAULT_AUTO_OFF_SEC)
    assert.equal(DEFAULT_AUTO_OFF_SEC, 180)
    assert.deepEqual(AUTO_OFF_OPTIONS.map((o) => o.label), ['2m', '3m', '5m', 'Manual'])

    // Navigating to Engine Bay (shown=true) MUST NOT mount WebGL.
    assert.equal(shouldMountWebGL(true, state.power, '3d'), false)
    assert.equal(shouldMountWebGL(true, state.power, 'split'), false)

    // Clicking "Replay Run" opens the run picker while keeping power='off' (zero WebGL).
    state = engineIgnitionReducer(state, { type: 'OPEN_REPLAY_PICKER' })
    assert.equal(state.power, 'off')
    assert.equal(state.replayPickerOpen, true)
    assert.equal(shouldMountWebGL(true, state.power, '3d'), false)

    // Only once a run is chosen does Replay mount WebGL.
    state = engineIgnitionReducer(state, { type: 'START_REPLAY' })
    assert.equal(state.power, 'replay')
    assert.equal(state.replayPickerOpen, false)
    assert.equal(shouldMountWebGL(true, state.power, '3d'), true)
    assert.equal(shouldMountWebGL(true, state.power, 'split'), true)
    // Switching to map-only view unmounts WebGL cleanly.
    assert.equal(shouldMountWebGL(true, state.power, 'map'), false)
  })

  it('handles Start -> Stop and tab-leave auto-teardown cleanly across modes', () => {
    const t0 = 1_000_000
    let state = createInitialIgnitionState()

    // Start Inspect -> Stop Engine
    state = engineIgnitionReducer(state, { type: 'START_INSPECT' })
    assert.equal(state.power, 'inspect')
    assert.equal(shouldMountWebGL(true, state.power, '3d'), true)

    state = engineIgnitionReducer(state, { type: 'STOP_ENGINE', reason: 'manual_stop' })
    assert.equal(state.power, 'off')
    assert.equal(shouldMountWebGL(true, state.power, '3d'), false)
    assert.ok(parkedBannerMessage(state.parkedReason)?.includes('stopped'))

    // Start Live -> Leave tab (`shown` becomes false + STOP_ENGINE('tab_switch'))
    state = engineIgnitionReducer(state, { type: 'START_LIVE', nowMs: t0 })
    assert.equal(state.power, 'live')
    assert.equal(shouldMountWebGL(false, state.power, '3d'), false)

    state = engineIgnitionReducer(state, { type: 'STOP_ENGINE', reason: 'tab_switch' })
    assert.equal(state.power, 'off')
    assert.equal(state.autoOffDeadlineMs, null)
    // Returning to Engine Bay stays parked (Engine Off).
    assert.equal(shouldMountWebGL(true, state.power, '3d'), false)
  })

  it('enforces Live auto-off timer expiry, +2m extend, and Manual override', () => {
    const t0 = 5_000_000
    let state = createInitialIgnitionState() // default 3m (180s)

    state = engineIgnitionReducer(state, { type: 'START_LIVE', nowMs: t0 })
    assert.equal(state.power, 'live')
    assert.equal(state.remainingMs, 180_000)
    assert.equal(formatCountdown(state.remainingMs!), '3:00')

    // After 19 seconds: 2:41 remaining.
    state = engineIgnitionReducer(state, { type: 'TICK_TIMER', nowMs: t0 + 19_000 })
    assert.equal(state.power, 'live')
    assert.equal(formatCountdown(state.remainingMs!), '2:41')

    // Click +2m extend -> adds 120s -> 4:41 remaining.
    state = engineIgnitionReducer(state, { type: 'EXTEND_AUTO_OFF', nowMs: t0 + 19_000 })
    assert.equal(state.power, 'live')
    assert.equal(formatCountdown(state.remainingMs!), '4:41')

    // Tick at 4:40 elapsed -> still running with 0:01 left.
    state = engineIgnitionReducer(state, { type: 'TICK_TIMER', nowMs: t0 + 19_000 + 280_000 })
    assert.equal(state.power, 'live')
    assert.equal(formatCountdown(state.remainingMs!), '0:01')

    // Tick at deadline (0:00) -> auto-stops cleanly with exact required banner!
    state = engineIgnitionReducer(state, { type: 'TICK_TIMER', nowMs: t0 + 19_000 + 281_000 })
    assert.equal(state.power, 'off')
    assert.equal(state.autoOffDeadlineMs, null)
    assert.equal(state.parkedReason, 'auto_off_timer')
    assert.equal(parkedBannerMessage(state.parkedReason), 'Engine auto-stopped to conserve RAM')

    // Subsequent tab switch while already parked does NOT overwrite the auto-stop banner.
    state = engineIgnitionReducer(state, { type: 'STOP_ENGINE', reason: 'tab_switch' })
    assert.equal(parkedBannerMessage(state.parkedReason), 'Engine auto-stopped to conserve RAM')

    // Manual preset disables countdown auto-shutdown.
    state = engineIgnitionReducer(state, { type: 'SET_AUTO_OFF', preset: null, nowMs: t0 + 400_000 })
    state = engineIgnitionReducer(state, { type: 'START_LIVE', nowMs: t0 + 400_000 })
    assert.equal(state.power, 'live')
    assert.equal(state.autoOffDeadlineMs, null)
    state = engineIgnitionReducer(state, { type: 'TICK_TIMER', nowMs: t0 + 9_000_000 })
    assert.equal(state.power, 'live')
  })

  it('auto-tears down on document.visibilitychange hidden, Stowaway.app occlusion, and pagehide', () => {
    const docTarget = new FakeEventTarget()
    const doc: VisibilityDocumentLike = {
      hidden: false,
      addEventListener: (t, l) => docTarget.addEventListener(t, l),
      removeEventListener: (t, l) => docTarget.removeEventListener(t, l),
    }
    const win = new FakeEventTarget()

    let hiddenCount = 0
    const unsub = attachVisibilityAutoKill(doc, win, () => { hiddenCount += 1 })

    // Visible visibilitychange does not trigger teardown.
    doc.hidden = false
    docTarget.emit('visibilitychange')
    assert.equal(hiddenCount, 0)

    // Hidden visibilitychange triggers teardown.
    doc.hidden = true
    docTarget.emit('visibilitychange')
    assert.equal(hiddenCount, 1)

    // Native Stowaway.app visible:true does not trigger teardown; visible:false does.
    win.emit('stowaway:visibility', { detail: { visible: true } } as unknown as Event)
    assert.equal(hiddenCount, 1)
    win.emit('stowaway:visibility', { detail: { visible: false, reason: 'miniaturized' } } as unknown as Event)
    assert.equal(hiddenCount, 2)

    // pagehide triggers teardown.
    win.emit('pagehide')
    assert.equal(hiddenCount, 3)

    // Cleanup removes every listener.
    unsub()
    assert.equal(docTarget.listenerCount('visibilitychange'), 0)
    assert.equal(win.listenerCount('stowaway:visibility'), 0)
    assert.equal(win.listenerCount('pagehide'), 0)
    docTarget.emit('visibilitychange')
    win.emit('stowaway:visibility', { detail: { visible: false } } as unknown as Event)
    assert.equal(hiddenCount, 3)
  })
})
