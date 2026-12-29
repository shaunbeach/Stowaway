import Testing

@testable import StowawayAppCore

@Suite("Window visibility forwarding")
struct WindowVisibilityTests {
    @Test func emitsScriptOnlyOnVisibilityTransitions() {
        var tracker = WindowVisibilityTracker()

        // Initial visible seed emits once; duplicate visible updates are suppressed.
        let initial = tracker.transition(occluded: false, miniaturized: false, appHidden: false)
        #expect(initial?.contains("visible: true") == true)
        #expect(tracker.transition(occluded: false, miniaturized: false, appHidden: false) == nil)

        // Minimizing transitions to hidden with reason 'miniaturized'.
        let minScript = tracker.transition(occluded: false, miniaturized: true, appHidden: false)
        #expect(minScript?.contains("stowaway:visibility") == true)
        #expect(minScript?.contains("visible: false") == true)
        #expect(minScript?.contains("reason: 'miniaturized'") == true)

        // Subsequent occlusion while still minimized does not emit duplicate false events.
        #expect(tracker.transition(occluded: true, miniaturized: true, appHidden: false) == nil)

        // Restoring emits visible: true.
        let restored = tracker.transition(occluded: false, miniaturized: false, appHidden: false)
        #expect(restored?.contains("visible: true") == true)
        #expect(restored?.contains("reason: 'visible'") == true)
    }

    @Test func distinguishesOccludedAndAppHiddenReasons() {
        var tracker = WindowVisibilityTracker()
        _ = tracker.transition(occluded: false, miniaturized: false, appHidden: false)

        let occluded = tracker.transition(occluded: true, miniaturized: false, appHidden: false)
        #expect(occluded?.contains("visible: false") == true)
        #expect(occluded?.contains("reason: 'occluded'") == true)

        _ = tracker.transition(occluded: false, miniaturized: false, appHidden: false)

        let hidden = tracker.transition(occluded: false, miniaturized: false, appHidden: true)
        #expect(hidden?.contains("visible: false") == true)
        #expect(hidden?.contains("reason: 'app_hidden'") == true)

        // Explicit minimize while already hidden still emits when forceEmitWhenHidden is true.
        let forcedMin = tracker.transition(
            occluded: true,
            miniaturized: true,
            appHidden: false,
            forceEmitWhenHidden: true
        )
        #expect(forcedMin?.contains("visible: false") == true)
        #expect(forcedMin?.contains("reason: 'miniaturized'") == true)
    }
}
