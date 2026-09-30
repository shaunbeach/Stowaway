import Testing
@testable import TinyTitan

@Suite struct PrefillRuntimeConfigTests {
    @Test(arguments: [32, 64, 128, 256, 512, 1_024, 2_048, 4_096])
    func productionUsesCompleteChunkedPath(_ chunkTokens: Int) throws {
        let config = PrefillRuntimeConfig.production(chunkTokens: chunkTokens)
        #expect(config.mode == .chunked)
        #expect(config.chunkTokens == chunkTokens)
    }

    @Test func offDisablesChunkedPrefill() {
        let config = PrefillRuntimeConfig.off
        #expect(config.mode == .off)
        #expect(!config.enabled)
    }

    @Test func plannerUsesConfiguredChunkSize() {
        let spans = PrefillChunkPlanner.spans(
            tokenCount: 130,
            startPosition: 7,
            config: .production(chunkTokens: 64))
        #expect(spans.map(\.tokenCount) == [64, 64, 2])
        #expect(spans.map(\.startPosition) == [7, 71, 135])
    }

    @Test func plannerSupportsLongQwenChunks() {
        let spans = PrefillChunkPlanner.spans(
            tokenCount: 8_194,
            startPosition: 0,
            config: .production(chunkTokens: 4_096))
        #expect(spans.map(\.tokenCount) == [4_096, 4_096, 2])
        #expect(spans.map(\.startPosition) == [0, 4_096, 8_192])
    }

    /// Gemma 4 image prompts: an image never straddles a chunk and a chunk
    /// never holds two, but text shares chunks with an image.
    @Test func plannerKeepsImageBlocksWhole() {
        // Fits: one chunk for text, image and text.
        var spans = PrefillChunkPlanner.spans(tokenCount: 50, startPosition: 0, chunkTokens: 64,
                                              keepingWhole: [10..<40])
        #expect(spans.map(\.tokenCount) == [50])
        // A boundary inside the image moves to its start.
        spans = PrefillChunkPlanner.spans(tokenCount: 130, startPosition: 3, chunkTokens: 64,
                                          keepingWhole: [50..<90])
        #expect(spans.map(\.tokenCount) == [50, 64, 16])
        #expect(spans.map(\.startPosition) == [3, 53, 117])
        #expect(spans.map(\.completedCount) == [50, 114, 130])
        // Two images that would share a chunk are split before the second.
        spans = PrefillChunkPlanner.spans(tokenCount: 60, startPosition: 0, chunkTokens: 64,
                                          keepingWhole: [2..<20, 25..<40])
        #expect(spans.map(\.tokenCount) == [25, 35])
        // An image exactly a chunk long, at the start.
        spans = PrefillChunkPlanner.spans(tokenCount: 70, startPosition: 0, chunkTokens: 64,
                                          keepingWhole: [0..<64])
        #expect(spans.map(\.tokenCount) == [64, 6])
    }

    @Test func diagnosticsPreserveUnknownValues() {
        let diagnostics = PrefillExecutionDiagnostics(
            config: .production(chunkTokens: 128),
            executedMode: .unsupported,
            kvStorageMode: nil,
            unsupportedReason: "unavailable")
        #expect(diagnostics.kvStorageMode == nil)
        #expect(diagnostics.chunkCompleteness == .unsupported)
        #expect(diagnostics.unsupportedReason == "unavailable")
    }
}
