import Foundation
import Metal
import Testing
import TinyTitanFormat
import TinyTitanValidationSupport

@testable import TinyTitan

/// DFlash phase 4's exit test (docs/plan-dflash.md): a block of five rows
/// verified on the synthetic Qwen4 and rolled back to `n` kept rows leaves
/// the runner exactly where `n + 1` plain decode steps leave it. "Exactly"
/// is bitwise, measured on the logits of the steps that follow: enough of
/// them to carry through every piece of state a rejected row touches (the
/// GDN state and convolution tails, the K/V cursor, the n-gram window of
/// (kernel - 1) * dilation = 9 rows and its hashed context, and the sparse
/// indexer's raw keys and pooled blocks, live at budget 8 and ratio 4).
@Suite("DFlash block rollback", .serialized)
struct DFlashRollbackTests {
    static let prompt: [Int32] = (0..<21).map { Int32(($0 * 53 + 7) % 1000 + 1) }
    static let block: [Int32] = [17, 401, 233, 902, 65]
    static let after: [Int32] = (0..<12).map { Int32(($0 * 29 + 300) % 1000 + 1) }

    /// Logits after each of `Self.after`, fed from `position`, bit patterns.
    static func follow(_ runner: RealForwardRunner, from position: Int,
                       logits: MTLBuffer, vocab: Int) async throws -> [[UInt32]] {
        var out: [[UInt32]] = []
        for (i, token) in after.enumerated() {
            try await runner.produce(token: token, position: position + i, into: logits)
            out.append(Fp16Buffer.read(logits, count: vocab).map(\.bitPattern))
        }
        return out
    }

    static func prefill(_ runner: RealForwardRunner, logits: MTLBuffer) async throws {
        runner.reset()
        _ = try await runner.prefillChunked(tokens: prompt[...], startPosition: 0, outputMode: .logits,
                                            config: .production(chunkTokens: 16), into: logits,
                                            onProgress: { _ in })
    }

    @Test func aRolledBackBlockMatchesThePlainSteps() async throws {
        let shape = Qwen4ExpSyntheticModel.qwen4At35BRatios(indexerBudget: 8)
        let dir = try await Qwen4ExpEndToEndTests.install(shape, tag: "dflash-rollback")
        defer { try? FileManager.default.removeItem(atPath: dir.deletingLastPathComponent().path) }
        let arch = try ArchConfig.resolved(forFamily: .qwen38flash, directoryURL: dir)
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: dir, device: ctx.device, expecting: arch)
        let runner = try RealForwardRunner(model: model, context: ctx, maxContext: 128, slots: 1,
                                           runtimeConfiguration: try RuntimeConfiguration(forceLogitsHead: true),
                                           enableSpeculativeGDN: true)
        let logits = try #require(ctx.device.makeBuffer(length: arch.vocabSize * 2,
                                                        options: .storageModeShared))
        let start = Self.prompt.count
        var previous: [[UInt32]]?
        for n in 0..<Self.block.count {
            // The plain steps: rows 0...n, then what follows.
            try await Self.prefill(runner, logits: logits)
            for j in 0...n {
                try await runner.produce(token: Self.block[j], position: start + j, into: logits)
            }
            let expected = try await Self.follow(runner, from: start + n + 1,
                                                 logits: logits, vocab: arch.vocabSize)

            // The block: all five rows, n kept, rolled back.
            try await Self.prefill(runner, logits: logits)
            let (targets, kept) = try await runner.verifyRows(
                Self.block, position: start, into: logits,
                keep: { j, _ in j < n }, target: { _ in 0 })
            #expect(kept == n)
            #expect(targets.count == Self.block.count, "every row runs, the rejected ones too")
            let got = try await Self.follow(runner, from: start + n + 1,
                                            logits: logits, vocab: arch.vocabSize)
            for (i, (g, e)) in zip(got, expected).enumerated() {
                let differing = zip(g, e).filter { $0 != $1 }.count
                #expect(differing == 0, "n=\(n): step \(i) after the block differs in \(differing) logits")
            }
            // Different prefixes give different continuations, or the
            // comparison above could not see a wrong rollback.
            if let previous { #expect(previous != expected, "n=\(n) gave n-1's logits") }
            previous = expected
        }
    }

    /// Phase 5's multi-row pass against phase 4's row-by-row verify: every
    /// row's logits and the 12 following steps', bit for bit, for each kept
    /// count. With the test above, the pass equals plain decode. At 8-bit
    /// residents (the UD installs' layout) the linear layers run staged, with
    /// N-row projections; at 4 bits row by row.
    @Test(arguments: [4, 8])
    func theMultiRowPassMatchesRowByRowVerify(residentBits: Int) async throws {
        var shape = Qwen4ExpSyntheticModel.qwen4At35BRatios(indexerBudget: 8)
        shape.residentBits = residentBits
        let dir = try await Qwen4ExpEndToEndTests.install(shape, tag: "dflash-pass-\(residentBits)")
        defer { try? FileManager.default.removeItem(atPath: dir.deletingLastPathComponent().path) }
        let arch = try ArchConfig.resolved(forFamily: .qwen38flash, directoryURL: dir)
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: dir, device: ctx.device, expecting: arch)
        let runner = try RealForwardRunner(model: model, context: ctx, maxContext: 128, slots: 1,
                                           runtimeConfiguration: try RuntimeConfiguration(forceLogitsHead: true),
                                           enableSpeculativeGDN: true)
        #expect(runner.dflashPassUnsupportedReason == nil, "\(runner.dflashPassUnsupportedReason ?? "")")
        runner.dflashPassStagedGDN = true
        #expect(try runner.dflashPassStagesGDN(layer: 0) == (residentBits == 8))
        let logits = try #require(ctx.device.makeBuffer(length: arch.vocabSize * 2,
                                                        options: .storageModeShared))
        let start = Self.prompt.count
        let vocab = arch.vocabSize
        func rowLogits() -> [UInt32] { Fp16Buffer.read(logits, count: vocab).map(\.bitPattern) }
        for n in 0..<Self.block.count {
            try await Self.prefill(runner, logits: logits)
            var seqRows: [[UInt32]] = []
            let seq = try await runner.verifyRows(Self.block, position: start, into: logits,
                                                  keep: { j, _ in j < n },
                                                  target: { _ in seqRows.append(rowLogits()); return 0 })
            let seqAfter = try await Self.follow(runner, from: start + n + 1, logits: logits, vocab: vocab)

            try await Self.prefill(runner, logits: logits)
            var passRows: [[UInt32]] = []
            let pass = try await runner.verifyRowsPass(Self.block, position: start, into: logits,
                                                       keep: { j, _ in j < n },
                                                       target: { _ in passRows.append(rowLogits()); return 0 })
            let passAfter = try await Self.follow(runner, from: start + n + 1, logits: logits, vocab: vocab)

            #expect(pass.kept == seq.kept && pass.kept == n)
            for (r, (a, b)) in zip(passRows, seqRows).enumerated() {
                let differing = zip(a, b).filter { $0 != $1 }.count
                #expect(differing == 0, "n=\(n): row \(r) of the pass differs in \(differing) logits")
            }
            for (i, (a, b)) in zip(passAfter, seqAfter).enumerated() {
                let differing = zip(a, b).filter { $0 != $1 }.count
                #expect(differing == 0, "n=\(n): step \(i) after the pass differs in \(differing) logits")
            }
        }
    }
}
