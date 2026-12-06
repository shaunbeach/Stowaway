import Foundation
import Testing

@testable import TinyTitan

/// The core loop's layer schedule and state-layer numbering (Looped-Qwen4:
/// core 12..<28 of a 40-layer Qwen4 run three times).
@Suite("Core loop schedule and state layers")
struct ArchConfigCoreLoopTests {
    static func qwen4(loop: CoreLoop?) throws -> ArchConfig {
        var config = try ArchConfig.qwen4Exp(
            manifest: ArchConfigQwen4ExpTests.manifest(ArchConfigQwen4ExpTests.leaked35B))
        config.coreLoop = loop
        return config
    }

    @Test func withoutALoopTheScheduleIsUnchanged() throws {
        let config = try Self.qwen4(loop: nil)
        #expect(config.executionVisits.map(\.layer) == config.executionLayerSequence)
        #expect(config.executionVisits.allSatisfy { $0.pass == 0 })
        #expect(config.kvLayersCount == 40 && config.stateLayerCount == 40)
        for layer in 0..<40 {
            #expect(config.loopStateLayer(layer, pass: 0) == layer)
            #expect(config.maskForKVLayer(layer) == config.fullAttentionLayerMask[layer])
        }
    }

    @Test func threePassesVisitTheCoreThreeTimesThenTheCodaOnce() throws {
        let config = try Self.qwen4(loop: CoreLoop(start: 12, end: 28, passes: 3))
        let visits = config.executionVisits
        #expect(visits.count == 12 + 3 * 16 + 12)
        #expect(visits.prefix(12).map(\.layer) == Array(0..<12))
        for pass in 0..<3 {
            let core = visits[(12 + 16 * pass)..<(28 + 16 * pass)]
            #expect(core.map(\.layer) == Array(12..<28))
            #expect(core.allSatisfy { $0.pass == pass })
        }
        #expect(visits.suffix(12).map(\.layer) == Array(28..<40))
        #expect(visits.suffix(12).allSatisfy { $0.pass == 0 })
    }

    @Test func extraPassesGetTheirOwnStateLayersOfTheSameKind() throws {
        let config = try Self.qwen4(loop: CoreLoop(start: 12, end: 28, passes: 3))
        #expect(config.kvLayersCount == 40 + 2 * 16)
        #expect(config.loopStateLayer(12, pass: 1) == 40)
        #expect(config.loopStateLayer(27, pass: 1) == 55)
        #expect(config.loopStateLayer(12, pass: 2) == 56)
        #expect(config.loopStateLayer(27, pass: 2) == 71)
        // Outside the core, and on pass 0, a layer keeps its own state.
        #expect(config.loopStateLayer(11, pass: 1) == 11)
        #expect(config.loopStateLayer(28, pass: 2) == 28)
        #expect(config.loopStateLayer(15, pass: 0) == 15)
        var seen = Set<Int>()
        for pass in 0..<3 {
            for layer in 12..<28 {
                let state = config.loopStateLayer(layer, pass: pass)
                #expect(seen.insert(state).inserted, "state layer \(state) is shared")
                #expect(config.maskForKVLayer(state) == config.fullAttentionLayerMask[layer])
                #expect(config.stateLayerIsLinear(state) == config.layerIsLinear(layer))
            }
        }
    }

    @Test func gdnStateCoversEveryLinearStateLayer() throws {
        let plain = try Self.qwen4(loop: nil)
        let looped = try Self.qwen4(loop: CoreLoop(start: 12, end: 28, passes: 3))
        // 30 linear layers, plus 12 of the core's for each of two extra passes.
        let perLayer = GDNStateManager.worstCaseBytes(config: plain) / 30
        #expect(GDNStateManager.worstCaseBytes(config: looped) == perLayer * (30 + 24))
    }
}
