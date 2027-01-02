import Foundation
import Metal
import Testing
import StowawayValidationSupport

@testable import Stowaway

/// Prefill staging: experts read into the stager's pool during attention are
/// bound from there, byte-for-byte the expert the cache would have loaded,
/// and they do not enter or disturb the slot cache.
extension PrefillGroupedRoutedMoETests {
  @Test func stagedExpertsAreBoundFromThePoolAndBypassTheCache() async throws {
    let dir = try ModelLoaderTests.writeToySynthetic()
    defer { try? FileManager.default.removeItem(at: dir) }
    let device = try #require(MTLCreateSystemDefaultDevice())
    let model = try Model.load(
      directoryURL: dir,
      device: device,
      expecting: .qwenToy(),
      streamingMode: .pread(slotCount: 16))
    let routes = try Self.tileFetchRoutes()

    let stager = PrefillExpertStager(capacity: 2)
    // Three candidates against a pool of two: only the first two are read.
    try stager.begin(model: model, device: device, layer: 1, experts: [3, 5, 1])
    #expect(stager.stagedExperts(in: [1, 3, 5], layer: 1) == [3, 5])
    #expect(stager.stagedExperts(in: [1, 3, 5], layer: 0).isEmpty)
    let staged = try await stager.views(for: [3, 5], layer: 1)

    let mixed = try await PrefillStreamedTileBinding.fetchBindingForTile(
      model: model, layer: 1, tileIndex: 0, routes: routes, staged: staged)
    #expect(mixed.expertIDs == [1, 3, 5])
    // Only expert 1 went through the cache.
    #expect(mixed.plannedMissSlots.count == 1)
    try mixed.binding.validateCoversPairs(
      routes.sortedPairs, pairStart: 0, pairCount: routes.sortedPairs.count)
    for (index, expert) in mixed.expertIDs.enumerated() {
      let view = mixed.binding.views[index]
      #expect(Self.byte(view, at: 0) == 1)
      #expect(Self.byte(view, at: 1) == UInt8(expert))
      #expect((view.buffer === staged[expert]?.buffer) == (expert != 1))
    }

    // The cache saw expert 1 only: a plain fetch now hits 1 and misses 3, 5.
    let plain = try await PrefillStreamedTileBinding.fetchBindingForTile(
      model: model, layer: 1, tileIndex: 0, routes: routes)
    #expect(plain.plannedHits == 1)
    #expect(plain.plannedMissIndices.count == 2)

    // A tile whose experts are all staged plans nothing at all.
    let stagerAll = PrefillExpertStager(capacity: 8)
    try stagerAll.begin(model: model, device: device, layer: 0, experts: [1, 3, 5])
    let allStaged = try await stagerAll.views(for: [1, 3, 5], layer: 0)
    let full = try await PrefillStreamedTileBinding.fetchBindingForTile(
      model: model, layer: 0, tileIndex: 0, routes: routes, staged: allStaged)
    #expect(!full.usedPlannedFetch && full.plannedMissSlots.isEmpty)
    for (index, expert) in full.expertIDs.enumerated() {
      #expect(Self.byte(full.binding.views[index], at: 1) == UInt8(expert))
    }
    stager.release()
    stagerAll.release()
  }
}

extension PrefillGroupedRoutedMoETests {
  /// Staging guesses "every non-resident expert"; Inkling 2 and Qwen4 need a
  /// longer chunk than the other families before that guess pays.
  @Test func stagingCutoffIsPerFamily() {
    #expect(PrefillExpertStager.minimumChunkTokens(for: .inkling2) == 768)
    #expect(PrefillExpertStager.minimumChunkTokens(for: .qwen38flash) == 512)
    for family: ModelFamily in [.qwen36, .gemma4, .lfm2moe, .flint, .maxwell] {
      #expect(PrefillExpertStager.minimumChunkTokens(for: family) == 256)
    }
  }

  /// Regression: `completedPointers(forLayer:)` drains and clears `operations`
  /// via `finishOutstandingReads()`. Calling `views(for:layer:)` afterward
  /// must not trap on empty `operations`, and `finishLayer()` must clear the
  /// active layer binding while keeping cumulative counters across chunks.
  @Test func completedPointersAndFinishLayerPreventStaleCrossChunkLookup() async throws {
    let dir = try ModelLoaderTests.writeToySynthetic()
    defer { try? FileManager.default.removeItem(at: dir) }
    let device = try #require(MTLCreateSystemDefaultDevice())
    let model = try Model.load(
      directoryURL: dir,
      device: device,
      expecting: .qwenToy(),
      streamingMode: .pread(slotCount: 16))

    let stager = PrefillExpertStager(capacity: 4)
    try stager.begin(model: model, device: device, layer: 1, experts: [1, 3, 5])
    let pointers = try stager.completedPointers(forLayer: 1)
    #expect(Set(pointers.keys) == [1, 3, 5])

    // `operations` was emptied by `completedPointers`; `views` must not trap.
    let viewsAfterDrain = try await stager.views(for: [1, 3], layer: 1)
    #expect(Set(viewsAfterDrain.keys) == [1, 3])
    for expert in [1, 3] {
      let view = try #require(viewsAfterDrain[expert])
      #expect(Self.byte(view, at: 0) == 1)
      #expect(Self.byte(view, at: 1) == UInt8(expert))
    }

    let stagedBefore = stager.stagedCount
    let usedBefore = stager.usedCount
    try stager.finishLayer()
    #expect(stager.layer == -1)
    #expect(stager.stagedExperts(in: [1, 3, 5], layer: 1).isEmpty)
    #expect(try await stager.views(for: [1, 3, 5], layer: 1).isEmpty)
    #expect(try stager.completedPointers(forLayer: 1).isEmpty)
    // Pool counters survive across chunks until `release()`.
    #expect(stager.stagedCount == stagedBefore)
    #expect(stager.usedCount == usedBefore)

    stager.release()
    #expect(stager.stagedCount == 0 && stager.usedCount == 0)
  }

  /// End-to-end regression for the multi-chunk crash where chunk 1 stages and
  /// seeds the expert cache on the last routed layer (`t >= minimumChunkTokens`)
  /// and chunk 2 is a short remainder (`t < minimumChunkTokens`) that skips
  /// staging and reaches that same layer without `release()` running in between.
  @Test func stagedChunkFollowedByUnstagedTailChunkDoesNotTrap() async throws {
    let dir = try QwenToySynthetic.write(weightBits: 4)
    defer { try? FileManager.default.removeItem(at: dir) }
    let ctx = try MetalContext()
    let arch = ArchConfig.qwenToy()
    let model = try Model.load(
      directoryURL: dir,
      device: ctx.device,
      expecting: arch,
      streamingMode: .pread(slotCount: 4))
    let runtime = try RuntimeConfiguration(
      prefillChunkTokens: 256,
      forceLogitsHead: true)
    let runner = try RealForwardRunner(
      model: model,
      context: ctx,
      maxContext: 512,
      slots: 1,
      runtimeConfiguration: runtime)
    let logits = try #require(ctx.device.makeBuffer(
      length: arch.vocabSize * MemoryLayout<UInt16>.stride,
      options: .storageModeShared))

    // Chunk 1 = 256 tokens (>= minimumChunkTokens for qwen36) -> stages + seeds.
    // Chunk 2 = 4 tokens (< 256) -> skips staging and visits the last routed layer.
    let tokens: [Int32] = (0..<260).map { Int32(($0 * 13 + 7) % 1000 + 1) }
    var progress: [Int] = []
    let result = try await runner.prefillChunked(
      tokens: tokens[...],
      startPosition: 0,
      outputMode: .logits,
      config: .production(chunkTokens: 256),
      into: logits,
      onProgress: { progress.append($0) })
    #expect(result == PrefillResult(newPosition: 260, seed: .logitsWritten))
    #expect(progress == [256, 260])
    #expect(runner.prefillStager?.layer == -1)
    let values = Fp16Buffer.read(logits, count: arch.vocabSize)
    #expect(values.allSatisfy { $0.isFinite })
  }

  @Test func demandPrefetchFlagDefaultsOffAndMatchesExactUnstagedOutput() async throws {
    #expect(!RealForwardRunner.prefillDemandPrefetchFlag(environment: [:]))
    #expect(!RealForwardRunner.prefillDemandPrefetchFlag(
      environment: [RealForwardRunner.prefillDemandPrefetchEnvironmentKey: "0"]))
    #expect(RealForwardRunner.prefillDemandPrefetchFlag(
      environment: [RealForwardRunner.prefillDemandPrefetchEnvironmentKey: "1"]))

    let pairs = [
      PrefillTokenExpertPair(token: 0, expert: 3, rank: 0, weight: 0.5),
      PrefillTokenExpertPair(token: 0, expert: 1, rank: 1, weight: 0.5),
      PrefillTokenExpertPair(token: 1, expert: 2, rank: 0, weight: 0.5),
      PrefillTokenExpertPair(token: 1, expert: 0, rank: 1, weight: 0.5),
    ]
    let resident: Set<Int> = [1, 3]
    let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
      pairs, queryCount: 2, topK: 2, numExperts: 4, tileExpertCount: 2,
      expertSortKeys: PrefillMoEGrouping.residentFirstSortKeys(
        physicalOffsets: [0, 10, 20, 30], resident: Array(resident)))
    #expect(RealForwardRunner.demandPrefetchMissOrder(routes: routes, resident: resident)
            == [0, 2])

    // Short 32-token chunk (< minimumChunkTokens): demand prefetch must match
    // unstaged logits bit-identically and leave the stager cleanly unbound.
    let dir = try QwenToySynthetic.write(weightBits: 4)
    defer { try? FileManager.default.removeItem(at: dir) }
    let ctx = try MetalContext()
    let arch = ArchConfig.qwenToy()
    let model = try Model.load(
      directoryURL: dir, device: ctx.device, expecting: arch,
      streamingMode: .pread(slotCount: 4))
    let runtime = try RuntimeConfiguration(prefillChunkTokens: 256, forceLogitsHead: true)
    let runner = try RealForwardRunner(
      model: model, context: ctx, maxContext: 512, slots: 1, runtimeConfiguration: runtime)
    let logitsOff = try #require(ctx.device.makeBuffer(
      length: arch.vocabSize * MemoryLayout<UInt16>.stride, options: .storageModeShared))
    let logitsOn = try #require(ctx.device.makeBuffer(
      length: arch.vocabSize * MemoryLayout<UInt16>.stride, options: .storageModeShared))
    let tokens: [Int32] = (0..<32).map { Int32(($0 * 17 + 5) % 1000 + 1) }

    runner.prefillDemandPrefetchOverride = false
    _ = try await runner.prefillChunked(
      tokens: tokens[...], startPosition: 0, outputMode: .logits,
      config: .production(chunkTokens: 256), into: logitsOff, onProgress: { _ in })
    let ref = Fp16Buffer.read(logitsOff, count: arch.vocabSize)

    runner.reset()
    runner.prefillDemandPrefetchOverride = true
    _ = try await runner.prefillChunked(
      tokens: tokens[...], startPosition: 0, outputMode: .logits,
      config: .production(chunkTokens: 256), into: logitsOn, onProgress: { _ in })
    let got = Fp16Buffer.read(logitsOn, count: arch.vocabSize)
    #expect(runner.prefillStager?.layer == -1)
    #expect(got == ref)
  }
}
