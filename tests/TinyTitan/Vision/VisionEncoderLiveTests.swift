import Foundation
import Metal
import Testing
@testable import TinyTitan

/// Opt-in: runs a real mmproj on a real image and dumps what
/// `tools/vision_reference.py` compares against transformers. Skipped unless
/// `TINYTITAN_TEST_MMPROJ`, `TINYTITAN_TEST_VISION_IMAGE` and
/// `TINYTITAN_TEST_VISION_DUMP` are all set, so CI never needs the 900 MB file.
@Suite struct VisionEncoderLiveTests {
    private static let environment = ProcessInfo.processInfo.environment

    @Test(.enabled(if: environment["TINYTITAN_TEST_MMPROJ"] != nil
                   && environment["TINYTITAN_TEST_VISION_IMAGE"] != nil
                   && environment["TINYTITAN_TEST_VISION_DUMP"] != nil))
    func encodeRealImageAndDump() throws {
        let env = Self.environment
        let mmproj = URL(fileURLWithPath: env["TINYTITAN_TEST_MMPROJ"]!)
        let image = URL(fileURLWithPath: env["TINYTITAN_TEST_VISION_IMAGE"]!)
        let dump = URL(fileURLWithPath: env["TINYTITAN_TEST_VISION_DUMP"]!, isDirectory: true)
        let maxTokens = Int(env["TINYTITAN_TEST_VISION_MAX_TOKENS"] ?? "") ?? 1024

        let context = try MetalContext()
        let projector = try VisionProjector(url: mmproj, device: context.device)
        let encoder = try VisionEncoder(projector: projector, context: context)
        let limits = VisionImagePreprocessor.Limits(config: projector.config, maxTokens: maxTokens)
        let pre = try VisionImagePreprocessor.preprocess(data: Data(contentsOf: image),
                                                         config: projector.config, limits: limits)
        _ = try encoder.encode(pre)  // warm: pipelines, first touch of the mapped weights
        let start = Date()
        let output = try encoder.encode(pre)
        let seconds = Date().timeIntervalSince(start)
        let tokens = pre.patchCount / projector.config.mergeUnit
        print("vision live: grid \(pre.gridHeight)x\(pre.gridWidth), \(tokens) tokens, "
              + String(format: "%.3f s", seconds))

        try FileManager.default.createDirectory(at: dump, withIntermediateDirectories: true)
        let grid = ["height": pre.gridHeight, "width": pre.gridWidth]
        try JSONSerialization.data(withJSONObject: grid).write(to: dump.appendingPathComponent("grid.json"))
        let patches = pre.patches.map(Float.init)
        try patches.withUnsafeBytes { try Data($0).write(to: dump.appendingPathComponent("patches.f32")) }
        let count = tokens * projector.config.projectionDim
        let pointer = output.contents().assumingMemoryBound(to: Float16.self)
        let embeddings = (0..<count).map { Float(pointer[$0]) }
        let finite = embeddings.allSatisfy { $0.isFinite }
        #expect(finite)
        try embeddings.withUnsafeBytes { try Data($0).write(to: dump.appendingPathComponent("embeddings.f32")) }
    }
}
