import Foundation
import Metal
import Testing

@testable import TinyTitan

@Suite struct HotRodPhase1CacheTests {
    private static let expertStride = 4096
    private static let numExperts = 8

    private static func tagByte(_ expert: Int) -> UInt8 {
        UInt8((expert * 37 + 11) & 0xFF)
    }

    private static func writeSyntheticLayer() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("hotrod-p1-\(UUID().uuidString).bin")
        var data = Data(capacity: numExperts * expertStride)
        for e in 0..<numExperts {
            data.append(Data(repeating: tagByte(e), count: expertStride))
        }
        try data.write(to: url)
        return url
    }

    private static func makeLayout(path: String) -> StreamLayout {
        StreamLayout(
            path: path,
            streamOffset: 0,
            streamSize: UInt64(numExperts * expertStride),
            expertsPerLayer: numExperts,
            expertStride: UInt64(expertStride))
    }

    @Test func prefillSeedingCopiesTopScoredStagedExpertsWithoutExtraIO() throws {
        let url = try Self.writeSyntheticLayer()
        defer { try? FileManager.default.removeItem(at: url) }
        let device = try MetalContext().device
        let streamer = try PreadExpertStreamer(
            layout: Self.makeLayout(path: url.path), device: device, slotCount: 3,
            ghostLFU: true, lfuDecay: true)

        // Start with 1 stale resident (expert 0) and 2 empty slots.
        _ = try streamer.loadExpertsCached(experts: [0])
        let readsBefore = streamer.statistics().readOperations

        // Prepare staged buffers in RAM for experts 2, 4, 6.
        let stagedIDs = [2, 4, 6]
        var stagedBufs: [MTLBuffer] = []
        var stagedPtrs: [Int: UnsafeMutableRawPointer] = [:]
        for e in stagedIDs {
            let buf = try #require(device.makeBuffer(length: Self.expertStride, options: .storageModeShared))
            memset(buf.contents(), Int32(Self.tagByte(e)), Self.expertStride)
            stagedBufs.append(buf)
            stagedPtrs[e] = buf.contents()
        }

        // Prompt scores strongly favor staged experts 4, 2, 6 over stale resident 0.
        var scores = [Double](repeating: 0, count: Self.numExperts)
        scores[4] = 100.0
        scores[2] = 80.0
        scores[6] = 60.0
        scores[0] = 5.0
        let copied = withExtendedLifetime(stagedBufs) {
            streamer.seedFromPrefill(scores: scores, sumRecency: 10.0, stagedPointers: stagedPtrs)
        }
        #expect(copied == 3)
        #expect(streamer.residentExperts() == [2, 4, 6])
        #expect(streamer.statistics().readOperations == readsBefore)

        // Residency table and bytes in slots match the newly seeded experts.
        #expect(streamer.residencyEntry(expert: 0).state == ExpertResidencyEntry.empty)
        for e in [2, 4, 6] {
            #expect(streamer.residencyEntry(expert: e).state == ExpertResidencyEntry.resident)
        }
        let plan = try streamer.planExpertsCached(experts: [4, 2, 6])
        #expect(plan.misses.isEmpty)
        for (i, entry) in streamer.expertCachePlanBuffers(plan).enumerated() {
            let e = [4, 2, 6][i]
            let ptr = entry.buffer.contents().assumingMemoryBound(to: UInt8.self)
            #expect(ptr[0] == Self.tagByte(e) && ptr[Self.expertStride - 1] == Self.tagByte(e))
        }
    }

    @Test func ghostLFUPreventsStandInPoisoningAndTracksMissingExperts() throws {
        let url = try Self.writeSyntheticLayer()
        defer { try? FileManager.default.removeItem(at: url) }
        let device = try MetalContext().device
        let streamer = try PreadExpertStreamer(
            layout: Self.makeLayout(path: url.path), device: device, slotCount: 2,
            cachePolicy: .lfu, ghostLFU: true, lfuDecay: false)

        // Load residents 0 and 1.
        _ = try streamer.loadExpertsCached(experts: [0, 1])

        // For 5 decode steps, true router wants [0, 5], but HotRod substitutes 1 for 5.
        // Under Ghost-LFU, expert 1 must NOT gain LFU counts from being a stand-in,
        // while missing expert 5 accumulates ghost counts.
        for _ in 0..<5 {
            let plan = try streamer.planExpertsCached(
                experts: [0, 1], accountingExperts: [0, 5], isDecodeStep: true)
            _ = try streamer.executeExpertCachePlan(plan)
        }

        // Now expert 5 is actually loaded -> evicts 1 (low count), keeping 0.
        let load5 = try streamer.planExpertsCached(
            experts: [0, 5], accountingExperts: [0, 5], isDecodeStep: true)
        _ = try streamer.executeExpertCachePlan(load5)
        #expect(streamer.residentExperts() == [0, 5])

        // Next, a one-off miss for expert 6 arrives alongside expert 0: because
        // expert 5 already accumulated 6 steps of ghost+real counts, 5 stays
        // ahead of a lower-count slot if compared; here verify rank-0 expert 0
        // outranks rank-1 expert 5 so 5 (not 0) is evicted when 6 is loaded.
        let load6 = try streamer.planExpertsCached(
            experts: [0, 6], accountingExperts: [0, 6], isDecodeStep: true)
        _ = try streamer.executeExpertCachePlan(load6)
        #expect(streamer.residentExperts() == [0, 6])
    }

    @Test func lfuDecayHalvesCountsEvery256DecodeSteps() throws {
        let url = try Self.writeSyntheticLayer()
        defer { try? FileManager.default.removeItem(at: url) }
        let device = try MetalContext().device
        let streamer = try PreadExpertStreamer(
            layout: Self.makeLayout(path: url.path), device: device, slotCount: 2,
            cachePolicy: .lfu, ghostLFU: true, lfuDecay: true)

        _ = try streamer.loadExpertsCached(experts: [0, 1])
        // Give expert 0 a burst of 40 rank-0 uses early on.
        for _ in 0..<40 {
            let p = try streamer.planExpertsCached(experts: [0], accountingExperts: [0], isDecodeStep: true)
            _ = try streamer.executeExpertCachePlan(p)
        }
        // Then 1024 steps where expert 1 is used instead (4 halvings: 40*30=1200 -> 75, while 1 stays high).
        for _ in 0..<1024 {
            let p = try streamer.planExpertsCached(experts: [1], accountingExperts: [1], isDecodeStep: true)
            _ = try streamer.executeExpertCachePlan(p)
        }
        // Now loading expert 2 must evict stale expert 0, keeping active expert 1.
        let p = try streamer.planExpertsCached(experts: [2], accountingExperts: [2], isDecodeStep: true)
        _ = try streamer.executeExpertCachePlan(p)
        #expect(streamer.residentExperts() == [1, 2])
    }

    @Test func fetchDirectReadsCorrectBytesAndCopyResidentMaskMatches() throws {
        let url = try Self.writeSyntheticLayer()
        defer { try? FileManager.default.removeItem(at: url) }
        let reader = try ParallelExpertReader(
            path: url.path, expertStride: Self.expertStride, threads: 2, bypassCache: true)
        var bufA = [UInt8](repeating: 0, count: Self.expertStride)
        var bufB = [UInt8](repeating: 0, count: Self.expertStride)
        try bufA.withUnsafeMutableBytes { rawA in
            try bufB.withUnsafeMutableBytes { rawB in
                try reader.fetchDirect(
                    offsets: [UInt64(3 * Self.expertStride), UInt64(7 * Self.expertStride)],
                    into: [rawA.baseAddress!, rawB.baseAddress!])
            }
        }
        #expect(bufA.allSatisfy { $0 == Self.tagByte(3) })
        #expect(bufB.allSatisfy { $0 == Self.tagByte(7) })

        let device = try MetalContext().device
        let streamer = try PreadExpertStreamer(
            layout: Self.makeLayout(path: url.path), device: device, slotCount: 3)
        _ = try streamer.loadExpertsCached(experts: [1, 5])
        var mask: [Bool] = []
        streamer.copyResidentMask(into: &mask)
        #expect(mask.count == Self.numExperts)
        #expect((0..<Self.numExperts).filter { mask[$0] } == streamer.residentExperts())
    }

    @Test func prefillSeedingBlendsPriorDecodeWorkingSetOnWarmOverlap() throws {
        let url = try Self.writeSyntheticLayer()
        defer { try? FileManager.default.removeItem(at: url) }
        let device = try MetalContext().device
        let streamer = try PreadExpertStreamer(
            layout: Self.makeLayout(path: url.path), device: device, slotCount: 3,
            ghostLFU: true, lfuDecay: true)

        // Residents 0, 1, 2: experts 0 & 1 match the prompt, while expert 2 was
        // heavily used during the prior turn's decode (assistant reply).
        _ = try streamer.loadExpertsCached(experts: [0, 1, 2])
        for _ in 0..<20 {
            let p = try streamer.planExpertsCached(
                experts: [2, 0], accountingExperts: [2, 0], isDecodeStep: true)
            _ = try streamer.executeExpertCachePlan(p)
        }
        let stagedBuf = try #require(device.makeBuffer(length: Self.expertStride, options: .storageModeShared))
        memset(stagedBuf.contents(), Int32(Self.tagByte(5)), Self.expertStride)
        // Prompt favors 0, 1, and weakly 5 (overlap = 2/3 = 66.7% > 50%).
        var scores = [Double](repeating: 0, count: Self.numExperts)
        scores[0] = 500; scores[1] = 450; scores[5] = 50; scores[2] = 0
        let copied = withExtendedLifetime(stagedBuf) {
            streamer.seedFromPrefill(scores: scores, sumRecency: 10.0, stagedPointers: [5: stagedBuf.contents()])
        }
        // High-use decode expert 2 survives over weak prompt expert 5 on warm overlap.
        #expect(copied == 0)
        #expect(streamer.residentExperts() == [0, 1, 2])
    }

    @Test func recordDecodeRouteUsageUpdatesCountsWhenGhostLFUDisabled() throws {
        let url = try Self.writeSyntheticLayer()
        defer { try? FileManager.default.removeItem(at: url) }
        let device = try MetalContext().device
        let streamer = try PreadExpertStreamer(
            layout: Self.makeLayout(path: url.path), device: device, slotCount: 2,
            cachePolicy: .lfu, ghostLFU: false, lfuDecay: false)

        _ = try streamer.loadExpertsCached(experts: [0, 1])
        // Bump expert 0 via recordDecodeRouteUsage with executedExperts: nil (DFlash all-hit path).
        for _ in 0..<5 {
            streamer.recordDecodeRouteUsage(experts: [0])
        }
        // Loading expert 2 must evict expert 1, keeping the bumped expert 0.
        let plan = try streamer.planExpertsCached(experts: [2])
        _ = try streamer.executeExpertCachePlan(plan)
        #expect(streamer.residentExperts() == [0, 2])
    }

    @Test func adoptAndSeedDoNotDuplicateLoadingOrPinnedExperts() throws {
        let url = try Self.writeSyntheticLayer()
        defer { try? FileManager.default.removeItem(at: url) }
        let device = try MetalContext().device
        let streamer = try PreadExpertStreamer(
            layout: Self.makeLayout(path: url.path), device: device, slotCount: 3,
            ghostLFU: true, lfuDecay: true)

        // Pin expert 0 in a resident slot, and put expert 3 into .loading via planExpertsCached.
        let pinPlan = try streamer.planExpertsCached(experts: [0])
        _ = try streamer.executeExpertCachePlan(pinPlan)
        let lease = try streamer.pin(pinPlan)
        defer { lease.release() }

        let loadingPlan = try streamer.planExpertsCached(experts: [3])
        #expect(loadingPlan.misses.count == 1)

        let buf0 = try #require(device.makeBuffer(length: Self.expertStride, options: .storageModeShared))
        let buf3 = try #require(device.makeBuffer(length: Self.expertStride, options: .storageModeShared))
        memset(buf0.contents(), Int32(Self.tagByte(0)), Self.expertStride)
        memset(buf3.contents(), Int32(Self.tagByte(3)), Self.expertStride)

        // adoptPrefetchedExperts must skip expert 3 while it is .loading.
        let adopted = withExtendedLifetime(buf3) {
            streamer.adoptPrefetchedExperts([3: buf3.contents()])
        }
        #expect(adopted == 0)

        // seedFromPrefill must not duplicate pinned expert 0 or .loading expert 3.
        var scores = [Double](repeating: 0, count: Self.numExperts)
        scores[0] = 100
        scores[3] = 90
        let copied = withExtendedLifetime((buf0, buf3)) {
            streamer.seedFromPrefill(
                scores: scores, sumRecency: 10,
                stagedPointers: [0: buf0.contents(), 3: buf3.contents()])
        }
        #expect(copied == 0)

        // Complete the loading plan so the streamer finishes cleanly.
        _ = try streamer.executeExpertCachePlan(loadingPlan)
        #expect(streamer.residentExperts() == [0, 3])
    }

    @Test func prefetchRingSkipDeferredAndSummaryLock() throws {
        let device = try MetalContext().device
        let ring = try ExpertPrefetchRing(device: device, expertStride: 4096, slotCount: 2)
        ring.skipDeferred(3)
        #expect(ring.matchedInFlightSkipped == 3)
        #expect(ring.summary.contains("prefetch_ring begins=0"))
    }

    @Test func expertIOSchedulerCapsSpeculativeWorkersSoDemandNeverStarves() {
        let scheduler = ExpertIOScheduler(workerCount: 4, maxConcurrentSpeculative: 2)
        defer { scheduler.shutdown() }
        let specStarted = DispatchSemaphore(value: 0)
        let releaseSpec = DispatchSemaphore(value: 0)
        let demandDone = DispatchSemaphore(value: 0)
        let specFinished = DispatchSemaphore(value: 0)

        // Submit 4 blocking speculative jobs; only 2 may run concurrently,
        // leaving 2 workers free for demand work.
        for _ in 0..<4 {
            scheduler.submit(priority: .speculative) {
                specStarted.signal()
                releaseSpec.wait()
                specFinished.signal()
            }
        }
        #expect(specStarted.wait(timeout: .now() + 2) == .success)
        #expect(specStarted.wait(timeout: .now() + 2) == .success)
        // A 3rd speculative job must NOT start while 2 are active.
        #expect(specStarted.wait(timeout: .now() + 0.05) == .timedOut)

        // Two demand jobs must complete immediately without waiting for speculative work.
        for _ in 0..<2 {
            scheduler.submit(priority: .demand) {
                demandDone.signal()
            }
        }
        #expect(demandDone.wait(timeout: .now() + 2) == .success)
        #expect(demandDone.wait(timeout: .now() + 2) == .success)

        // Release all 4 speculative jobs so the scheduler drains cleanly.
        for _ in 0..<4 { releaseSpec.signal() }
        for _ in 0..<4 {
            #expect(specFinished.wait(timeout: .now() + 2) == .success)
        }
    }
}
