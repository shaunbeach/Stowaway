import Darwin
import Foundation
import Metal
import StowawayFormat
import Testing
@testable import Stowaway

@Suite("TTDD Phase 1: Router-Norm Prewarm, Hotness Decay, Short-Prompt Shielding & P-Core Pinning")
struct Phase1WarmStartAndThreadingTests {

    // MARK: - Router-norm L2 ranking

    @Test func routerRowL2NormsBF16AndDeterministicTieBreak() {
        // 4 experts × 4 columns in BF16:
        // row 0: [1, 1, 1, 1] -> norm = 2.0
        // row 1: [0, 3, 0, 4] -> norm = 5.0
        // row 2: [2, 0, 0, 0] -> norm = 2.0 (tie with row 0 -> 0 wins)
        // row 3: [0, 0, -1, 0] -> norm = 1.0
        let rows: [[Float]] = [
            [1, 1, 1, 1],
            [0, 3, 0, 4],
            [2, 0, 0, 0],
            [0, 0, -1, 0],
        ]
        let bf16 = rows.flatMap { $0.map(Quantization.bf16Bits) }
        let norms = bf16.withUnsafeBytes { raw in
            Model.routerRowL2Norms(
                weights: raw.baseAddress!,
                scales: nil,
                biases: nil,
                rows: 4,
                columns: 4,
                dtype: 1,
                weightBits: 16)
        }
        #expect(norms.count == 4)
        #expect(abs(norms[0] - 2.0) < 1e-3)
        #expect(abs(norms[1] - 5.0) < 1e-3)
        #expect(abs(norms[2] - 2.0) < 1e-3)
        #expect(abs(norms[3] - 1.0) < 1e-3)
        #expect(Model.rankExpertsByL2Norm(norms) == [1, 0, 2, 3])
        #expect(Model.rankExpertsByL2Norm(norms, limit: 2) == [1, 0])
    }

    @Test func routerRowL2NormsAffine8AndAffine4() {
        let cols = Quantization.groupSize
        // 3 rows of 64 columns with constant magnitudes 1.0, 4.0, 2.0.
        let r0 = [Float](repeating: 1.0, count: cols)
        let r1 = [Float](repeating: 4.0, count: cols)
        let r2 = [Float](repeating: -2.0, count: cols)

        // Affine 8-bit: scale=1.0, bias=rowVal, q=0 -> reconstructed w = rowVal
        let q8 = [UInt8](repeating: 0, count: 3 * cols)
        let scales8 = [Quantization.bf16Bits(1.0), Quantization.bf16Bits(1.0), Quantization.bf16Bits(1.0)]
        let biases8 = [Quantization.bf16Bits(1.0), Quantization.bf16Bits(4.0), Quantization.bf16Bits(-2.0)]
        let norms8 = q8.withUnsafeBytes { wRaw in
            scales8.withUnsafeBytes { sRaw in
                biases8.withUnsafeBytes { bRaw in
                    Model.routerRowL2Norms(
                        weights: wRaw.baseAddress!,
                        scales: sRaw.baseAddress,
                        biases: bRaw.baseAddress,
                        rows: 3,
                        columns: cols,
                        dtype: 0,
                        weightBits: 8)
                }
            }
        }
        #expect(Model.rankExpertsByL2Norm(norms8) == [1, 2, 0])
        #expect(abs(norms8[1] - 32.0) < 1e-2)

        // Affine 4-bit via Quantization.quantizeInt4Affine
        let enc = [r0, r1, r2].map(Quantization.quantizeInt4Affine)
        let q4 = enc.flatMap(\.packed)
        let s4 = enc.flatMap(\.scales)
        let b4 = enc.flatMap(\.biases)
        let norms4 = q4.withUnsafeBytes { wRaw in
            s4.withUnsafeBytes { sRaw in
                b4.withUnsafeBytes { bRaw in
                    Model.routerRowL2Norms(
                        weights: wRaw.baseAddress!,
                        scales: sRaw.baseAddress,
                        biases: bRaw.baseAddress,
                        rows: 3,
                        columns: cols,
                        dtype: 0,
                        weightBits: 4)
                }
            }
        }
        #expect(Model.rankExpertsByL2Norm(norms4) == [1, 2, 0])
        #expect(abs(norms4[1] - 32.0) < 0.5)
    }

    @Test func modelRouterNormWarmListAndEvictingWarmRestore() throws {
        let dir = try ModelLoaderTests.writeToySynthetic()
        defer { try? FileManager.default.removeItem(at: dir) }
        let device = try #require(MTLCreateSystemDefaultDevice())
        let model = try Model.load(
            directoryURL: dir, device: device,
            expecting: .qwenToy(), streamingMode: .pread(slotCount: 4))
        let warmList = model.routerNormWarmList()
        #expect(warmList.count == model.config.numLayers)
        for layerList in warmList {
            #expect(layerList.count == 4)
            #expect(Set(layerList).count == 4)
        }
        // Fill all 4 slots with [0, 1, 2, 3].
        #expect(try model.warmRoutedExperts(layer: 0, experts: [0, 1, 2, 3]) == 4)
        // Without eviction, full cache reads 0.
        #expect(try model.warmRoutedExperts(layer: 0, experts: [6, 7], allowEviction: false) == 0)
        // With allowEviction (snapshot restore), missing hinted experts evict and load.
        #expect(try model.warmRoutedExperts(layer: 0, experts: [6, 7], allowEviction: true) == 2)
        let resident = Set(try model.routedExpertResidentIDs(layer: 0))
        #expect(resident.contains(6) && resident.contains(7))
    }

    // MARK: - 30-minute half-life expert hotness decay

    @Test func expertHotnessDecayMathAndPersistence() throws {
        // Exact half-life math: 1800s -> 0.5, 3600s -> 0.25, 0s -> 1.0, negative -> 1.0
        #expect(ExpertHotnessTable.decayFactor(elapsedSeconds: 0, halfLifeSeconds: 1_800) == 1.0)
        #expect(ExpertHotnessTable.decayFactor(elapsedSeconds: -100, halfLifeSeconds: 1_800) == 1.0)
        #expect(abs(ExpertHotnessTable.decayFactor(elapsedSeconds: 1_800, halfLifeSeconds: 1_800) - 0.5) < 1e-6)
        #expect(abs(ExpertHotnessTable.decayFactor(elapsedSeconds: 3_600, halfLifeSeconds: 1_800) - 0.25) < 1e-6)
        #expect(ExpertHotnessTable.decayFactor(elapsedSeconds: 100_000, halfLifeSeconds: 1_800) == 0.0)

        let t0: Double = 1_700_000_000
        let table = ExpertHotnessTable(layerCount: 2, expertsPerLayer: 8, nowUnixSeconds: t0)
        // Record rank-weighted usage at t0: rank 0 (expert 5) outweighs rank 1 (expert 2).
        table.record(layer: 0, experts: [5, 2], rankWeighted: true, nowUnixSeconds: t0)
        let initialE5 = table.score(layer: 0, expert: 5, at: t0)
        let initialE2 = table.score(layer: 0, expert: 2, at: t0)
        #expect(initialE5 > initialE2 && initialE2 > 0)

        // After 1800s (one half-life), score halves.
        let halfE5 = table.score(layer: 0, expert: 5, at: t0 + 1_800)
        #expect(abs(halfE5 - initialE5 * 0.5) < 1e-4)

        // Export at t0 + 1800, restore into fresh table at t0 + 3600 (another half-life -> 0.25x).
        let snap = table.exportSnapshot(nowUnixSeconds: t0 + 1_800)
        let encoded = try JSONEncoder().encode(snap)
        let decoded = try JSONDecoder().decode(ExpertHotnessSnapshot.self, from: encoded)
        #expect(decoded == snap)

        let restored = ExpertHotnessTable(layerCount: 2, expertsPerLayer: 8, nowUnixSeconds: t0 + 3_600)
        #expect(restored.restore(from: decoded, nowUnixSeconds: t0 + 3_600))
        let quarterE5 = restored.score(layer: 0, expert: 5, at: t0 + 3_600)
        #expect(abs(quarterE5 - initialE5 * 0.25) < 1e-4)

        let ranked = restored.rankedExperts(limit: 4, nowUnixSeconds: t0 + 3_600)
        #expect(ranked[0] == [5, 2])
        #expect(ranked[1].isEmpty)

        // Mismatched geometry is rejected cleanly.
        let wrongShape = ExpertHotnessTable(layerCount: 3, expertsPerLayer: 8, nowUnixSeconds: t0)
        #expect(!wrongShape.restore(from: decoded, nowUnixSeconds: t0 + 3_600))
    }

    // MARK: - Short-prompt L1 shielding

    @Test func shortPrefillShieldProtectsHotExpertsFromTailEviction() throws {
        // 8 experts, 4 cache slots, tile size 2.
        // Simulated 8-token prompt routes hot experts 0, 1, 2 on every token,
        // and tail experts 3, 4, 5, 6, 7 once each on early tokens.
        var routeIDs: [UInt32] = []
        for pos in 0..<8 {
            routeIDs.append(contentsOf: [0, 1, 2, UInt32(3 + (pos % 5))])
        }
        let shielded = RealForwardRunner.shortPrefillShieldSet(
            routeIDs: routeIDs,
            tokenCount: 8,
            topK: 4,
            numExperts: 8,
            activeSlots: 4,
            tileExpertCount: 2)
        // With 4 slots and 8 distinct experts, reserve = min(2, max(1, 4/4)) = 1 -> shield cap 3.
        #expect(shielded == Set([0, 1, 2]))

        // Verify PreadExpertStreamer keeps shielded experts [0, 1, 2] resident
        // while streaming unshielded tail experts [3, 4, 5, 6, 7] through slot 3.
        let device = try #require(MTLCreateSystemDefaultDevice())
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("stowaway-shield-test-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let strideBytes = Int(getpagesize())
        try Data(count: strideBytes * 8).write(to: tmp)
        let layout = StreamLayout(
            path: tmp.path,
            streamOffset: 0,
            streamSize: UInt64(strideBytes * 8),
            expertsPerLayer: 8,
            expertStride: UInt64(strideBytes))
        let streamer = try PreadExpertStreamer(
            layout: layout, device: device, slotCount: 4, cachePolicy: .lfu)

        streamer.beginShortPrefillShield(experts: shielded)
        defer { streamer.endShortPrefillShield() }

        // Tile 0 loads hot experts [0, 1]; Tile 1 loads [2, 3];
        // Later tiles load unshielded tail experts [4], [5], [6], [7].
        for tile in [[0, 1], [2, 3], [4], [5], [6], [7]] {
            let plan = try streamer.planExpertsCached(experts: tile, isDecodeStep: false)
            _ = try streamer.executeExpertCachePlan(plan)
        }
        let residentAfter = Set(streamer.residentExperts())
        #expect(shielded.isSubset(of: residentAfter))
        #expect(residentAfter.contains(7))
    }

    // MARK: - Apple Silicon P-core pinning

    @Test func appleSiliconThreadingOptOutAndBestEffortPin() throws {
        #expect(AppleSiliconThreading.isEnabled(for: nil))
        #expect(AppleSiliconThreading.isEnabled(for: ""))
        #expect(AppleSiliconThreading.isEnabled(for: "1"))
        #expect(!AppleSiliconThreading.isEnabled(for: "0"))

        let disabled = AppleSiliconThreading.pinCurrentThreadToPCore(
            affinityTag: 1, enabled: false, force: true)
        #expect(!disabled.enabled && !disabled.qosApplied && !disabled.clusterBound && !disabled.affinityApplied)

        let enabled = AppleSiliconThreading.pinCurrentThreadToPCore(
            affinityTag: 7, enabled: true, force: true)
        #expect(enabled.enabled)
        #expect(enabled.qosApplied || enabled.clusterBound || enabled.affinityApplied)
        #expect(ProcessInfo.processInfo.environment["VECLIB_MAXIMUM_THREADS"] == "1")

        // Cached fast-path preserves the exact same result without error.
        let cached = AppleSiliconThreading.pinCurrentThreadToPCore(
            affinityTag: 7, enabled: true, force: false)
        #expect(cached == enabled)

        // On a dedicated pthread (as used by ParallelExpertReader workers),
        // USER_INTERACTIVE QoS succeeds even when cluster/affinity sysctls
        // degrade gracefully on unprivileged macOS processes.
        let sem = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable {
            // unchecked-invariant: written once by the child thread before signaling `sem`, read after wait.
            var result: AppleSiliconThreading.PinResult?
        }
        let box = Box()
        let worker = Thread {
            box.result = AppleSiliconThreading.pinCurrentThreadToPCore(
                affinityTag: 8, enabled: true, force: true)
            sem.signal()
        }
        worker.start()
        sem.wait()
        let workerResult = try #require(box.result)
        #expect(workerResult.enabled)
        #expect(workerResult.qosApplied)
    }
}
