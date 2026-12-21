import Foundation
import Testing
@testable import TinyTitan

/// The adaptive switch (docs/studies/qwen4-dflash.md): drafting pauses when a run of
/// blocks keeps fewer tokens per row than a row costs in plain decode
/// tokens, and probes again after a pause that doubles while runs keep
/// losing. Times are synthetic: a plain step costs 100 ns.
@Suite struct DFlashAdaptiveSwitchTests {
    static func warmed(window: Int = 4, pause: Int = 3, maxPause: Int = 12) -> DFlashAdaptiveSwitch {
        var s = DFlashAdaptiveSwitch(enabled: true, warmup: 2, window: window, pause: pause, maxPause: maxPause)
        #expect(!s.shouldDraft)
        s.recordPlain(nanos: 100)
        #expect(!s.shouldDraft)
        s.recordPlain(nanos: 100)
        #expect(s.shouldDraft)
        return s
    }

    /// `rows` rows emitting `emitted` tokens, each row costing `rowCost` plain steps.
    static func block(_ s: inout DFlashAdaptiveSwitch, rows: Int, emitted: Int, rowCost: Double) {
        s.recordBlock(nanos: UInt64(Double(rows) * rowCost * 100), rows: rows, emitted: emitted, draftNanos: 0)
    }

    @Test func aWinningRunKeepsDrafting() {
        var s = Self.warmed()
        for _ in 0..<12 { Self.block(&s, rows: 5, emitted: 4, rowCost: 0.7) }
        #expect(s.shouldDraft)
        #expect(s.pauses == 0)
        #expect(abs((s.lastKeptPerRow ?? 0) - 0.8) < 1e-9)
        #expect(abs((s.lastRowCost ?? 0) - 0.7) < 1e-9)
    }

    @Test func aLosingRunPausesThenProbesWithADoublingPause() {
        var s = Self.warmed()
        for _ in 0..<3 { Self.block(&s, rows: 3, emitted: 2, rowCost: 0.9) }
        #expect(s.shouldDraft, "a run is judged only once it is whole")
        Self.block(&s, rows: 3, emitted: 2, rowCost: 0.9)
        #expect(!s.shouldDraft)
        #expect(s.pauses == 1)
        for _ in 0..<3 { s.recordPlain(nanos: 100) }
        #expect(s.shouldDraft, "probes after the pause")
        for _ in 0..<4 { Self.block(&s, rows: 3, emitted: 2, rowCost: 0.9) }
        var paused = 0
        while !s.shouldDraft { s.recordPlain(nanos: 100); paused += 1 }
        #expect(paused == 6, "the second pause doubles")
        for _ in 0..<4 { Self.block(&s, rows: 5, emitted: 4, rowCost: 0.7) }
        for _ in 0..<4 { Self.block(&s, rows: 3, emitted: 2, rowCost: 0.9) }
        paused = 0
        while !s.shouldDraft { s.recordPlain(nanos: 100); paused += 1 }
        #expect(paused == 3, "a winning run resets the pause")
    }

    @Test func thePauseStopsDoublingAtItsCap() {
        var s = Self.warmed(window: 1, pause: 4, maxPause: 10)
        var pauses: [Int] = []
        for _ in 0..<4 {
            Self.block(&s, rows: 2, emitted: 1, rowCost: 1)
            var n = 0
            while !s.shouldDraft { s.recordPlain(nanos: 100); n += 1 }
            pauses.append(n)
        }
        #expect(pauses == [4, 8, 10, 10])
    }

    /// A slower plain step makes the same blocks pay: the row cost is
    /// measured against plain decode as it is now.
    @Test func theRowCostFollowsThePlainStep() {
        var s = DFlashAdaptiveSwitch(enabled: true, warmup: 1, window: 2, pause: 2, maxPause: 2)
        s.recordPlain(nanos: 100)
        for _ in 0..<2 { s.recordBlock(nanos: 270, rows: 3, emitted: 2, draftNanos: 0) }
        #expect(!s.shouldDraft, "0.67 kept a row against a cost of 0.9")
        s.recordPlain(nanos: 160)
        s.recordPlain(nanos: 160)
        #expect(s.shouldDraft)
        for _ in 0..<2 { s.recordBlock(nanos: 270, rows: 3, emitted: 2, draftNanos: 0) }
        #expect(s.shouldDraft)
        #expect((s.lastRowCost ?? 1) < 2.0 / 3)
    }

    /// A block that drafted nothing is a plain step behind its draft pass.
    @Test func aBlockThatDraftedNothingTimesAPlainStep() {
        var s = DFlashAdaptiveSwitch(enabled: true, warmup: 0, window: 8)
        #expect(s.plainNanos == nil)
        s.recordBlock(nanos: 130, rows: 1, emitted: 1, draftNanos: 30)
        #expect(s.plainNanos == 100)
    }

    @Test func offDraftsEveryStep() {
        var s = DFlashAdaptiveSwitch(enabled: false)
        #expect(s.shouldDraft)
        s.recordPlain(nanos: 100)
        for _ in 0..<20 { s.recordBlock(nanos: 1000, rows: 4, emitted: 1, draftNanos: 0) }
        #expect(s.shouldDraft)
        #expect(s.pauses == 0)
    }

    @Test func theFirstDraftHasItsOwnCut() {
        let c: [Float] = [0.6, 0.9, 0.8, 0.5, 0.9]
        #expect(DFlashShadow.draftCount(confidence: c, cap: 7, cutFirst: 0.5, cut: 0.7) == 3)
        #expect(DFlashShadow.draftCount(confidence: c, cap: 2, cutFirst: 0.5, cut: 0.7) == 2)
        #expect(DFlashShadow.draftCount(confidence: c, cap: 7, cutFirst: 0.65, cut: 0.7) == 0)
        #expect(DFlashShadow.draftCount(confidence: c, cap: 0, cutFirst: 0.5, cut: 0.7) == 0)
        #expect(DFlashShadow.draftCount(confidence: [0.1, 0.9], cap: 7, cutFirst: 0, cut: 0.7) == 2,
                "a first cut of 0 keeps the first draft, as before")
    }

    @Test func stagedGEMVsFollowHotRodUnlessSet() {
        #expect(RealForwardRunner.dflashPassStagedGDNDefault(environment: nil, hotrod: true))
        #expect(!RealForwardRunner.dflashPassStagedGDNDefault(environment: nil, hotrod: false))
        #expect(RealForwardRunner.dflashPassStagedGDNDefault(environment: "1", hotrod: false))
        #expect(!RealForwardRunner.dflashPassStagedGDNDefault(environment: "0", hotrod: true))
        #expect(RealForwardRunner.dflashPassStagedGDNDefault(environment: "", hotrod: true))
    }
}
