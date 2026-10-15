import Foundation
import Metal
import Testing
@testable import TinyTitan

/// Opt-in: runs a real MiniCPM-V 4.7 mmproj on a real image and dumps what
/// `tools/vision_reference.py --minicpm` compares against. Skipped unless
/// `TINYTITAN_TEST_MINICPM_MMPROJ`, `TINYTITAN_TEST_VISION_IMAGE` and
/// `TINYTITAN_TEST_VISION_DUMP` are all set.
@Suite struct MiniCPMVisionEncoderLiveTests {
    private static let environment = ProcessInfo.processInfo.environment

    @Test(.enabled(if: environment["TINYTITAN_TEST_MINICPM_MMPROJ"] != nil
                   && environment["TINYTITAN_TEST_VISION_IMAGE"] != nil
                   && environment["TINYTITAN_TEST_VISION_DUMP"] != nil))
    func encodeRealImageAndDump() throws {
        let env = Self.environment
        let mmproj = URL(fileURLWithPath: env["TINYTITAN_TEST_MINICPM_MMPROJ"]!)
        let image = URL(fileURLWithPath: env["TINYTITAN_TEST_VISION_IMAGE"]!)
        let dump = URL(fileURLWithPath: env["TINYTITAN_TEST_VISION_DUMP"]!, isDirectory: true)

        let context = try MetalContext()
        let projector = try MiniCPMVisionProjector(url: mmproj, device: context.device)
        let encoder = try MiniCPMVisionEncoder(projector: projector, context: context)
        let pre = try MiniCPMImagePreprocessor.preprocess(data: Data(contentsOf: image),
                                                          config: projector.config)
        _ = try encoder.encode(pre)  // warm: pipelines, first touch of the mapped weights
        let start = Date()
        let output = try encoder.encode(pre)
        let seconds = Date().timeIntervalSince(start)
        let tokens = pre.patchCount / 16
        print("minicpm vision live: grid \(pre.gridHeight)x\(pre.gridWidth), \(tokens) tokens, "
              + String(format: "%.3f s", seconds))

        try FileManager.default.createDirectory(at: dump, withIntermediateDirectories: true)
        let grid = ["height": pre.gridHeight, "width": pre.gridWidth]
        try JSONSerialization.data(withJSONObject: grid).write(to: dump.appendingPathComponent("grid.json"))
        let patches = pre.patches.map(Float.init)
        try patches.withUnsafeBytes { try Data($0).write(to: dump.appendingPathComponent("patches.f32")) }
        let coordinates = pre.coordinates.flatMap { [$0.x, $0.y] }
        try coordinates.withUnsafeBytes {
            try Data($0).write(to: dump.appendingPathComponent("coordinates.i32"))
        }
        let count = tokens * projector.config.projectionDim
        let pointer = output.contents().assumingMemoryBound(to: Float16.self)
        let embeddings = (0..<count).map { Float(pointer[$0]) }
        #expect(embeddings.allSatisfy { $0.isFinite })
        try embeddings.withUnsafeBytes { try Data($0).write(to: dump.appendingPathComponent("embeddings.f32")) }
    }
}
