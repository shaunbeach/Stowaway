import Foundation
import Metal
import Testing
@testable import TinyTitan

/// Opt-in: runs a real Gemma 4 vision pack on a real image and dumps what
/// `tools/vision_reference.py --gemma-pack` compares against transformers.
/// Skipped unless `TINYTITAN_TEST_GEMMA_VISION_PACK`,
/// `TINYTITAN_TEST_VISION_IMAGE` and `TINYTITAN_TEST_VISION_DUMP` are set.
@Suite struct GemmaVisionEncoderLiveTests {
    private static let environment = ProcessInfo.processInfo.environment

    @Test(.enabled(if: environment["TINYTITAN_TEST_GEMMA_VISION_PACK"] != nil
                   && environment["TINYTITAN_TEST_VISION_IMAGE"] != nil
                   && environment["TINYTITAN_TEST_VISION_DUMP"] != nil))
    func encodeRealImageAndDump() throws {
        let env = Self.environment
        let packURL = URL(fileURLWithPath: env["TINYTITAN_TEST_GEMMA_VISION_PACK"]!, isDirectory: true)
        let image = URL(fileURLWithPath: env["TINYTITAN_TEST_VISION_IMAGE"]!)
        let dump = URL(fileURLWithPath: env["TINYTITAN_TEST_VISION_DUMP"]!, isDirectory: true)
        let softTokens = Int(env["TINYTITAN_TEST_VISION_MAX_TOKENS"] ?? "") ?? 280

        let context = try MetalContext()
        let pack = try GemmaVisionPack(url: packURL, device: context.device)
        let encoder = try GemmaVisionEncoder(pack: pack, context: context)
        let pre = try GemmaImagePreprocessor.preprocess(data: Data(contentsOf: image),
                                                        config: pack.config, softTokens: softTokens)
        _ = try encoder.encode(pre)  // warm: pipelines, first touch of the mapped weights
        let start = Date()
        let output = try encoder.encode(pre)
        let seconds = Date().timeIntervalSince(start)
        let tokens = pre.patchCount / pack.config.patchesPerToken
        print("gemma vision live: grid \(pre.gridHeight)x\(pre.gridWidth), \(tokens) tokens, "
              + String(format: "%.3f s", seconds))

        try FileManager.default.createDirectory(at: dump, withIntermediateDirectories: true)
        try pre.pixels.withUnsafeBytes { try Data($0).write(to: dump.appendingPathComponent("patches.f32")) }
        let positions = pre.positions.flatMap { [$0.x, $0.y] }
        try positions.withUnsafeBytes { try Data($0).write(to: dump.appendingPathComponent("positions.i32")) }
        let count = tokens * pack.config.textHiddenSize
        let pointer = output.contents().assumingMemoryBound(to: Float16.self)
        let embeddings = (0..<count).map { Float(pointer[$0]) }
        let finite = embeddings.allSatisfy { $0.isFinite }
        #expect(finite)
        try embeddings.withUnsafeBytes { try Data($0).write(to: dump.appendingPathComponent("embeddings.f32")) }
    }
}
