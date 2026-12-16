import Metal
import Testing

@testable import TinyTitan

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
}
