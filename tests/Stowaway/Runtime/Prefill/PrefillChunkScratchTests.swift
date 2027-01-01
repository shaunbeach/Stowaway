import Testing
import Metal
@testable import Stowaway

@Suite struct PrefillChunkScratchTests {
    @Test func qwen36T32LayoutMatchesScratchContract() {
        let layout = PrefillChunkScratchLayout(config: .qwen36_35B_A3B, chunkTokens: 32)

        #expect(layout.chunkTokens == 32)
        #expect(layout.hiddenElements == 32 * 2048)
        #expect(layout.normedElements == 32 * 2048)
        // q_proj emits per-head [query ; gate] halves: 2 * 16 heads * 256.
        #expect(layout.qElements == 32 * 8192)
        #expect(layout.kStageElements == 32 * 512)
        #expect(layout.vStageElements == 32 * 512)
        #expect(layout.attentionOutputElements == 32 * 4096)
        #expect(layout.denseXElements == 32 * 2048)
        #expect(layout.routedXElements == 32 * 2048)
        #expect(layout.routerXElements == 32 * 2048)
        #expect(layout.h1Elements == 32 * 2048)
        #expect(layout.h2Elements == 32 * 2048)
        #expect(layout.routePartialElements == 32 * 8 * 2048)
        #expect(layout.routeIDElements == 32 * 8)
        #expect(layout.routeWeightElements == 32 * 8)
        #expect(layout.sharedExpertScratchElements == 512)
        #expect(layout.routedPairMicrobatchRows == 32)
        #expect(layout.routedGateUpActElements == 3 * 32 * 512)
        #expect(layout.routedDownOutputElements == 32 * 2048)
        // Qwen 3.6 extensions: split q/gate halves, gated-DeltaNet bundle,
        // and the shared-expert scalar gate.
        #expect(layout.attnGateElementsPerToken == 4096)
        #expect(layout.gdnQKVDim == 8192)
        #expect(layout.gdnValueDim == 4096)
        #expect(layout.gdnVHeads == 32)
        #expect(layout.sharedScalarGateElements == 1)
        #expect(layout.gdnConvOutElements == 32 * 8192)
        #expect(layout.gdnZElements == 32 * 4096)
        #expect(layout.gdnAElements == 32 * 32)
        #expect(layout.sharedScalarGateBufferElements == 32)

        let worksheetT32UpperBound = Int(4.5 * 1_048_576.0)
        #expect(layout.totalPersistentBytes <= worksheetT32UpperBound)
    }

    @Test func layoutClampsChunkSizeToRuntimeBounds() {
        #expect(PrefillChunkScratchLayout(config: .qwen36_35B_A3B, chunkTokens: 0).chunkTokens == 1)
        #expect(PrefillChunkScratchLayout(config: .qwen36_35B_A3B, chunkTokens: 8_192).chunkTokens == 4_096)
    }

    @Test func qwenLongChunkScratchRemainsBounded() {
        let layout = PrefillChunkScratchLayout(config: .qwen36_35B_A3B,
                                               chunkTokens: 4_096)
        #expect(layout.chunkTokens == 4_096)
        #expect(layout.totalPersistentBytes < 1_024 * 1_048_576)
    }

    @Test func allocationUsesPrivateScratchAndSharedRouteMetadata() throws {
        let ctx = try MetalContext()
        let toy = ArchConfig.qwenToy()
        let layout = PrefillChunkScratchLayout(config: toy, chunkTokens: 4)

        let scratch = try PrefillChunkScratchBuffers.allocate(device: ctx.device, layout: layout)

        #expect(scratch.layout == layout)
        #expect(scratch.hidden.length == layout.hiddenElements * MemoryLayout<Float16>.stride)
        #expect(scratch.denseX.length == layout.denseXElements * MemoryLayout<Float16>.stride)
        #expect(scratch.routedX.length == layout.routedXElements * MemoryLayout<Float16>.stride)
        #expect(scratch.routerX.length == layout.routerXElements * MemoryLayout<Float16>.stride)
        #expect(scratch.routePartials.length == layout.routePartialElements * MemoryLayout<Float16>.stride)
        #expect(scratch.routeIDs.length == layout.routeIDElements * MemoryLayout<UInt32>.stride)
        #expect(scratch.routeWeights.length == layout.routeWeightElements * MemoryLayout<Float16>.stride)
        #expect(scratch.routedGateUpActScratch.length == layout.routedGateUpActElements * MemoryLayout<Float16>.stride)
        #expect(scratch.routedDownScratch.length == layout.routedDownOutputElements * MemoryLayout<Float16>.stride)
        #expect(scratch.hidden.storageMode == MTLStorageMode.private)
        #expect(scratch.denseX.storageMode == MTLStorageMode.private)
        #expect(scratch.routedX.storageMode == MTLStorageMode.private)
        #expect(scratch.routerX.storageMode == MTLStorageMode.private)
        #expect(scratch.routedGateUpActScratch.storageMode == MTLStorageMode.private)
        #expect(scratch.routedDownScratch.storageMode == MTLStorageMode.private)
        #expect(scratch.routeIDs.storageMode == MTLStorageMode.shared)
        #expect(scratch.routeWeights.storageMode == MTLStorageMode.shared)
        #expect(scratch.aliasedHeap == nil)
    }

    @Test func heapAliasEnvDefaultsOffAndHonorsOne() {
        #expect(!PrefillChunkScratchLayout.heapAliasEnabled(environment: [:]))
        #expect(!PrefillChunkScratchLayout.heapAliasEnabled(
            environment: [PrefillChunkScratchLayout.heapAliasEnvironmentKey: "0"]))
        #expect(PrefillChunkScratchLayout.heapAliasEnabled(
            environment: [PrefillChunkScratchLayout.heapAliasEnvironmentKey: "1"]))
    }

    @Test func heapAliasedLayoutReducesFootprintAndKeepsLiveGroupsDisjoint() throws {
        let ctx = try MetalContext()
        let unaliasedLayout = PrefillChunkScratchLayout(
            config: .qwen36_35B_A3B, chunkTokens: 4_096, heapAliased: false)
        let aliasedLayout = PrefillChunkScratchLayout(
            config: .qwen36_35B_A3B, chunkTokens: 4_096, heapAliased: true)

        // Qwen 3.6 at 4096 tokens drops >200 MiB (GDN vs full vs routePartials
        // plus unused denseX/routerX placeholders).
        #expect(aliasedLayout.denseXElements == 0)
        #expect(aliasedLayout.routerXElements == 0)
        #expect(unaliasedLayout.totalPersistentBytes - aliasedLayout.totalPersistentBytes
                > 200 * 1_048_576)

        // Allocate a compact Qwen 3.6 aliased scratch and verify Metal heap
        // placement, hazard tracking, and pairwise non-overlap within every
        // simultaneously-live group.
        let smallAliased = PrefillChunkScratchLayout(
            config: .qwen36_35B_A3B, chunkTokens: 32, heapAliased: true)
        let scratch = try PrefillChunkScratchBuffers.allocate(
            device: ctx.device, layout: smallAliased)
        let heap = try #require(scratch.aliasedHeap)
        #expect(heap.type == .placement)
        #expect(heap.storageMode == .private)
        #expect(heap.hazardTrackingMode == .tracked)
        #expect(scratch.denseX.length == MemoryLayout<Float16>.stride)
        #expect(scratch.routerX.length == MemoryLayout<Float16>.stride)

        func assertDisjoint(_ buffers: [MTLBuffer], group: String) {
            for b in buffers {
                #expect(b.heap === heap, "\(group): \(b.label ?? "") not on aliased heap")
            }
            for i in 0..<buffers.count {
                let aStart = buffers[i].heapOffset
                let aEnd = aStart + buffers[i].length
                for j in (i + 1)..<buffers.count {
                    let bStart = buffers[j].heapOffset
                    let bEnd = bStart + buffers[j].length
                    let overlaps = aStart < bEnd && bStart < aEnd
                    #expect(!overlaps,
                            "\(group): \(buffers[i].label ?? "") [\(aStart)..<\(aEnd)) overlaps \(buffers[j].label ?? "") [\(bStart)..<\(bEnd))")
                }
            }
        }

        // Linear (GDN) attention group active inside attention CB.
        assertDisjoint([
            scratch.q, scratch.attentionOutput,
            scratch.gdnConvOut, scratch.gdnZ, scratch.gdnA, scratch.gdnB, scratch.gdnY,
        ], group: "linear")

        // Full/SWA attention group active inside attention CB.
        assertDisjoint([
            scratch.q, scratch.attentionOutput,
            scratch.kStage, scratch.vStage, scratch.attnQ, scratch.attnGate,
        ], group: "full")

        // Routed MoE partials alias from offset 0 on the same heap (strictly
        // after waitForCompletion(cb)).
        #expect(scratch.routePartials.heap === heap)
        #expect(scratch.routePartials.heapOffset == 0)

        // Persistent buffers live across attention + MoE stay outside the heap.
        for persistent in [scratch.hidden, scratch.normed, scratch.routedX,
                           scratch.h1, scratch.h2, scratch.sharedGateScratch,
                           scratch.routedGateUpActScratch, scratch.routedDownScratch] {
            #expect(persistent.heap == nil,
                    "\(persistent.label ?? "") must not alias the attention/MoE heap")
        }
    }

    @Test func heapAliasedLayoutPreservesGemmaAndInklingBuffers() {
        let gemmaUnaliased = PrefillChunkScratchLayout(
            config: .gemma4_26B_A4B, chunkTokens: 4_096, heapAliased: false)
        let gemmaAliased = PrefillChunkScratchLayout(
            config: .gemma4_26B_A4B, chunkTokens: 4_096, heapAliased: true)
        #expect(gemmaAliased.denseXElements == gemmaAliased.blockElements)
        #expect(gemmaAliased.routerXElements == gemmaAliased.blockElements)
        #expect(gemmaUnaliased.totalPersistentBytes - gemmaAliased.totalPersistentBytes
                > 90 * 1_048_576)

        let inklingAliased = PrefillChunkScratchLayout(
            config: .inkling2_mini, chunkTokens: 32, heapAliased: true)
        #expect(inklingAliased.denseXElements == inklingAliased.blockElements)
        #expect(inklingAliased.routerXElements == 0)
    }
}
