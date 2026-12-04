import Testing
@testable import TinyTitan

/// Which staged-commit boundaries commit: the coarse set under HotRod on a
/// hyper-connection family (Qwen4), every boundary otherwise, where the
/// coarse sets measured slower.
@Suite struct DecodeStageRolesTests {
    typealias Stages = RealForwardRunner.DecodeStages

    @Test func hotrodOnQwen4CommitsTheCoarseSet() {
        let stages = Stages.defaultFor(hotrod: true, hyperConnections: true)
        #expect(stages == .coarse)
        let roles = stages.roles
        // The layer's first piece on both attention kinds, the attention
        // core and output, and the routed phase 1.
        for role in ["glue.entry_attn", "qsa.select", "gdn.delta", "qsa.attention",
                     "gdn.outproj", "qsa.oproj", "moe_phase1"] {
            #expect(roles?.contains(role) == true)
        }
        #expect(roles?.contains("gdn.inproj") == false)
        #expect(roles?.contains("glue.router") == false)
    }

    @Test func everyBoundaryCommitsElsewhere() {
        #expect(Stages.defaultFor(hotrod: false, hyperConnections: true) == .all)
        #expect(Stages.defaultFor(hotrod: true, hyperConnections: false) == .all)
        #expect(Stages.defaultFor(hotrod: false, hyperConnections: false) == .all)
        #expect(Stages.all.roles == nil)
    }

    /// A tail boundary commits part of the tail buffer before the attention
    /// buffer's own final commit; that is only ordered correctly when the
    /// attention output boundary has already committed the attention work.
    @Test func noPresetCommitsTheTailAheadOfTheAttentionOutput() {
        for stages in [Stages.all, .coarse] {
            guard let roles = stages.roles else { continue }
            if roles.contains(where: { $0.hasPrefix("glue.") && $0 != "glue.entry_attn" }) {
                #expect(roles.contains("gdn.outproj") && roles.contains("qsa.oproj"))
            }
        }
    }
}
