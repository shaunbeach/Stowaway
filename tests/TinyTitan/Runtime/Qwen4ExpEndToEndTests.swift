import Foundation
import Metal
import Testing
import TinyTitanFormat
import TinyTitanValidationSupport

@testable import TinyTitan
@testable import TinyTitanRepackCore

/// A `qwen4_exp` model at a geometry no preset knows, through everything a
/// real install goes through: the converter-form snapshot is repacked, the
/// install verified, its geometry resolved from the manifest, loaded, and run
/// token by token and as a chunked prefill. Random weights and no reference:
/// what this proves is that nothing on the way assumes Flash-Next's sizes --
/// the failures it exists to catch are refusals, traps and non-finite output.
///
/// Two shapes: the leaked Qwen4-35B-A3B's ratios (256 experts top-8, 16
/// heads) and Flash-Next's at a width that is not a multiple of 128. Each
/// also runs with a small indexer budget, so the sparse-attention selection
/// is live within the test's few dozen tokens rather than keeping everything.
@Suite("Qwen4-Exp synthetic model end to end", .serialized)
struct Qwen4ExpEndToEndTests {
    static let shapes: [(String, Qwen4ExpSyntheticModel)] = [
        ("qwen4-35b-ratios", .qwen4At35BRatios()),
        ("qwen4-35b-ratios-qsa8", .qwen4At35BRatios(indexerBudget: 8)),
        ("flash-ratios-320", .flashNextRatios()),
        ("flash-ratios-320-qsa8", .flashNextRatios(indexerBudget: 8)),
        // The GGUF install's IQ4_NL table: rows are 18 bytes a block on disk
        // and decoded to fp16 by the gather, so a prefill that strides by the
        // stored row overwrites its own tokens (seen on Qwen4, 2026-12-03).
        ("qwen4-35b-ratios-iq4nl-table", {
            var shape = Qwen4ExpSyntheticModel.qwen4At35BRatios()
            shape.hidden = 512
            shape.iq4NLTable = true
            return shape
        }()),
    ]

    static func root(_ tag: String) -> String {
        let path = FileManager.default.currentDirectoryPath + "/.build/test-artifacts/qwen4exp-e2e-" + tag
        try? FileManager.default.removeItem(atPath: path)
        try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
        return path
    }

    /// Snapshot -> repack -> verify; returns the install directory.
    static func install(_ shape: Qwen4ExpSyntheticModel, tag: String) async throws -> URL {
        let root = Self.root(tag)
        let snapshot = root + "/snapshot", output = root + "/model.gturbo"
        try shape.write(to: snapshot)
        _ = try await RemoteStreamingRepacker.runLocalSnapshot(
            options: LocalSnapshotRepackOptions(inputSnapshotDir: snapshot, outputDir: output,
                                                modelID: "synthetic-qwen4exp-\(tag)",
                                                minFreeReserveBytes: 0))
        _ = try VerifiedInstallTool.run(options: VerifyInstallOptions(inputGTurbo: output))
        return URL(fileURLWithPath: output)
    }

    /// Token-by-token logits after each of `tokens`, then the same sequence as
    /// one chunked prefill; returns (decode logits at the end, prefill logits).
    static func run(_ dir: URL, arch: ArchConfig, tokens: [Int32]) async throws -> ([Float], [Float]) {
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: dir, device: ctx.device, expecting: arch)
        let runner = try RealForwardRunner(model: model, context: ctx, maxContext: 128, slots: 1,
                                           runtimeConfiguration: try RuntimeConfiguration(forceLogitsHead: true))
        let logits = try #require(ctx.device.makeBuffer(length: arch.vocabSize * 2,
                                                        options: .storageModeShared))
        for (position, token) in tokens.enumerated() {
            try await runner.produce(token: token, position: position, into: logits)
        }
        let decoded = Fp16Buffer.read(logits, count: arch.vocabSize).map { Float($0) }
        runner.reset()
        _ = try await runner.prefillChunked(tokens: tokens[...], startPosition: 0, outputMode: .logits,
                                            config: .production(chunkTokens: 64), into: logits,
                                            onProgress: { _ in })
        let prefilled = Fp16Buffer.read(logits, count: arch.vocabSize).map { Float($0) }
        return (decoded, prefilled)
    }

    static let tokens: [Int32] = (0..<40).map { Int32(($0 * 37 + 11) % 1000 + 1) }

    @Test(arguments: shapes.map(\.0))
    func repacksVerifiesLoadsAndRuns(tag: String) async throws {
        let shape = try #require(Self.shapes.first { $0.0 == tag }?.1)
        let dir = try await Self.install(shape, tag: tag)
        defer { try? FileManager.default.removeItem(atPath: dir.deletingLastPathComponent().path) }

        let arch = try ArchConfig.resolved(forFamily: .qwen38flash, directoryURL: dir)
        #expect(arch.hiddenSize == shape.hidden && arch.numHeads == shape.heads)
        #expect(arch.numExperts == shape.experts && arch.topKExperts == shape.topK)
        #expect(arch.linearAttention.numVHeads == shape.gdnVHeads)
        #expect(arch.hyperConnections.lowRank == shape.hcLowRank)
        #expect(arch.sparseIndexer.budget == shape.indexerBudget)
        #expect(arch.ple.embedDim == shape.hidden && arch.ple.layerIndices == [1])

        let (decoded, prefilled) = try await Self.run(dir, arch: arch, tokens: Self.tokens)
        #expect(decoded.allSatisfy { $0.isFinite }, "decode logits not finite")
        #expect(prefilled.allSatisfy { $0.isFinite }, "prefill logits not finite")
        #expect(decoded.contains { $0 != 0 }, "decode wrote no logits")
        // Prefill and decode are different kernels over the same model; on
        // random weights they agree to fp16 noise or something is mis-shaped.
        let worst = zip(decoded, prefilled).map { abs($0 - $1) }.max() ?? 0
        let scale = decoded.map(abs).max() ?? 1
        #expect(worst <= max(0.05, scale * 0.02), "prefill vs decode differ by \(worst) (scale \(scale))")
    }

    /// The same install with its n-gram table moved out and named by
    /// `ngram_table.location`: it re-verifies, loads, and gives the logits it
    /// gave with the table in place, bit for bit.
    @Test func aTableKeptElsewhereGivesTheSameOutput() async throws {
        let tag = "table-elsewhere"
        let shape = Qwen4ExpSyntheticModel.qwen4At35BRatios(indexerBudget: 8)
        let dir = try await Self.install(shape, tag: tag)
        let root = dir.deletingLastPathComponent().path
        defer { try? FileManager.default.removeItem(atPath: root) }
        let arch = try ArchConfig.resolved(forFamily: .qwen38flash, directoryURL: dir)
        let tokens = Array(Self.tokens.prefix(16))
        let (inPlace, _) = try await Self.run(dir, arch: arch, tokens: tokens)

        let elsewhere = root + "/other-drive"
        try FileManager.default.createDirectory(atPath: elsewhere, withIntermediateDirectories: true)
        try FileManager.default.moveItem(atPath: dir.path + "/ngram_table.bin",
                                         toPath: elsewhere + "/synthetic.ngram_table.bin")
        try (elsewhere + "/synthetic.ngram_table.bin\n")
            .write(toFile: dir.path + "/ngram_table.location", atomically: true, encoding: .utf8)
        let verified = try VerifiedInstallTool.run(options: VerifyInstallOptions(inputGTurbo: dir.path))
        #expect(verified.unexpectedEntries.isEmpty)

        let (moved, _) = try await Self.run(dir, arch: arch, tokens: tokens)
        #expect(moved == inPlace)

        // And the moved table is what is read: different rows, different
        // logits. (The receipt pins the table's digest for --verify-install,
        // not at load, so the edited table loads.) Without this, the equality
        // above would also pass for a runner that skipped the PLE block.
        let handle = try FileHandle(forUpdating: URL(fileURLWithPath: elsewhere + "/synthetic.ngram_table.bin"))
        let size = try handle.seekToEnd()
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: Data(repeating: 0x3C, count: Int(size)))   // every row 1.0
        try handle.close()
        let (edited, _) = try await Self.run(dir, arch: arch, tokens: tokens)
        #expect(edited != inPlace)
    }
}
