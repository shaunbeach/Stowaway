import Testing
@testable import TinyTitan

/// Which staged-commit boundaries commit by default: the coarse set under
/// HotRod on a hyper-connection family (Qwen4), every boundary otherwise,
/// where the coarse set measured slower.
@Suite struct DecodeStageRolesTests {
    @Test func hotrodOnQwen4CommitsTheCoarseSet() {
        let roles = RealForwardRunner.defaultStageRoles(hotrod: true, hyperConnections: true)
        #expect(roles == RealForwardRunner.hotrodCoarseStageRoles)
        // The layer's first piece on both attention kinds, the attention
        // core, and the routed phase 1.
        for role in ["glue.entry_attn", "qsa.select", "gdn.delta", "qsa.attention", "moe_phase1"] {
            #expect(roles?.contains(role) == true)
        }
        #expect(roles?.contains("gdn.inproj") == false)
        #expect(roles?.contains("glue.router") == false)
    }

    @Test func everyBoundaryCommitsElsewhere() {
        #expect(RealForwardRunner.defaultStageRoles(hotrod: false, hyperConnections: true) == nil)
        #expect(RealForwardRunner.defaultStageRoles(hotrod: true, hyperConnections: false) == nil)
        #expect(RealForwardRunner.defaultStageRoles(hotrod: false, hyperConnections: false) == nil)
    }
}
