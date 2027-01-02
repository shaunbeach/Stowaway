import Foundation
import Metal
import Stowaway

/// Teacher-forced comparison of two runs of one install that differ only in
/// how they store the KV cache (or any other runtime setting), at the end of a
/// long context: the question a KV-precision change has to answer.
///
///   StowawayBench kvdump <model> <text> <context> <scored> <out> <kvbits> [options]
///     reads the first `context` tokens of `text`, prefills all but the last
///     `scored`, then steps through those one at a time, and writes the
///     log-probabilities the model gave every next token at those positions.
///     `<kvbits>` accepts `4`, `8`, `16`, or `8/4` (`k8v4`); optional flags
///     `--kv-k-bits <N>`, `--kv-v-bits <N>`, `--gdn-snapshot-bits <32|8>`,
///     `--snapshot-restore`, and `--snapshot-prefix <tokens>` support
///     asymmetric KV and GDN snapshot round-trip validation gates.
///   StowawayBench kvscore <reference> <test>
///     mean KL(reference || test), its percentiles, how often the top token
///     agrees, and the mean log-probability each run gave the actual token.
///
/// The two runs are separate processes on purpose: nothing is shared between
/// them but the install. A dump row is the full log-softmax over the
/// unpadded vocabulary as Float16 (about 400 KB a row for Inkling 2).
enum KVCompare {
    private static let magic = "KVCMP001"

    /// Handles `kvdump` / `kvscore`; false for any other command.
    static func runCommand(_ arguments: [String]) throws -> Bool {
        guard arguments.count > 1, ["kvdump", "kvscore"].contains(arguments[1]) else { return false }
        let rest = Array(arguments.dropFirst(2))
        if arguments[1] == "kvdump" {
            try runBlocking { try await dump(arguments: rest) }
        } else {
            try score(arguments: rest)
        }
        return true
    }

    /// Runs `body` to completion from the synchronous `main`.
    static func runBlocking(_ body: @escaping @Sendable () async throws -> Void) throws {
        let done = DispatchSemaphore(value: 0)
        let outcome = Outcome()
        Task.detached {
            do { try await body() } catch { outcome.error = error }
            done.signal()
        }
        done.wait()
        if let error = outcome.error { throw error }
    }

    /// unchecked-invariant: written once by the task before it signals, read
    /// by the waiter only after the signal.
    private final class Outcome: @unchecked Sendable {
        var error: Error?
    }

    private struct DumpOptions {
        let modelURL: URL
        let textPath: String
        let context: Int
        let scored: Int
        let outURL: URL
        let kvPair: KVCachePrecisionPair
        let gdnSnapshotPrecision: GDNSnapshotPrecision
        let snapshotRestore: Bool
        let snapshotPrefix: Int?
    }

    private static func parseDumpOptions(_ arguments: [String]) throws -> DumpOptions {
        guard arguments.count >= 6,
              let context = Int(arguments[2]), let scored = Int(arguments[3]),
              scored > 0, context > scored + 1 else {
            throw CompareError.usage
        }
        var keyPrecision: KVCachePrecision
        var valuePrecision: KVCachePrecision
        switch arguments[5].lowercased() {
        case "4": (keyPrecision, valuePrecision) = (.int4, .int4)
        case "8": (keyPrecision, valuePrecision) = (.int8, .int8)
        case "16": (keyPrecision, valuePrecision) = (.fp16, .fp16)
        case "16/8", "k16v8", "k16-v8": (keyPrecision, valuePrecision) = (.fp16, .int8)
        case "8/4", "k8v4", "k8-v4": (keyPrecision, valuePrecision) = (.int8, .int4)
        default: throw CompareError.usage
        }
        var gdnSnapshotPrecision: GDNSnapshotPrecision = .fp32
        var snapshotRestore = false
        var snapshotPrefix: Int?
        var idx = 6
        while idx < arguments.count {
            let flag = arguments[idx]
            switch flag {
            case "--snapshot-restore":
                snapshotRestore = true
                idx += 1
            case "--kv-k-bits":
                guard idx + 1 < arguments.count, let bits = Int(arguments[idx + 1]),
                      let parsed = KVCachePrecision(rawValue: bits) else {
                    throw CompareError.usage
                }
                keyPrecision = parsed
                idx += 2
            case "--kv-v-bits":
                guard idx + 1 < arguments.count, let bits = Int(arguments[idx + 1]),
                      let parsed = KVCachePrecision(rawValue: bits) else {
                    throw CompareError.usage
                }
                valuePrecision = parsed
                idx += 2
            case "--gdn-snapshot-bits":
                guard idx + 1 < arguments.count, let bits = Int(arguments[idx + 1]),
                      let parsed = GDNSnapshotPrecision(rawValue: bits) else {
                    throw CompareError.usage
                }
                gdnSnapshotPrecision = parsed
                idx += 2
            case "--snapshot-prefix":
                guard idx + 1 < arguments.count, let prefix = Int(arguments[idx + 1]),
                      prefix > 0, prefix <= context - scored else {
                    throw CompareError.usage
                }
                snapshotPrefix = prefix
                idx += 2
            default:
                throw CompareError.usage
            }
        }
        let kvPair = try KVCachePrecisionPair(key: keyPrecision, value: valuePrecision)
        return DumpOptions(
            modelURL: URL(fileURLWithPath: arguments[0]),
            textPath: arguments[1],
            context: context,
            scored: scored,
            outURL: URL(fileURLWithPath: arguments[4]),
            kvPair: kvPair,
            gdnSnapshotPrecision: gdnSnapshotPrecision,
            snapshotRestore: snapshotRestore,
            snapshotPrefix: snapshotPrefix)
    }

    static func dump(arguments: [String]) async throws {
        let options = try parseDumpOptions(arguments)
        let text = try String(contentsOfFile: options.textPath, encoding: .utf8)
        // Inkling 2 stores symmetric 8-bit K/V only on the opt-in; explicit
        // K16/V8 is honored directly by KVCachePrecisionPair.effective.
        if options.kvPair.key.isQuantized { setenv("STOWAWAY_INKLING_KV8", "1", 1) }

        let tokenizer = try await GFTokenizer.load(forModelDirectory: options.modelURL)
        let all = tokenizer.encode(text, addBOS: false)
        guard all.count >= options.context else {
            throw CompareError.tooShort(all.count, options.context)
        }
        let tokens = Array(all.prefix(options.context))
        let (runner, vocab, logitRows, prefillConfig) = try loadRunner(
            modelURL: options.modelURL,
            maxContext: options.context,
            kvPair: options.kvPair,
            gdnSnapshotPrecision: options.gdnSnapshotPrecision)
        let logits = try makeLogits(rows: logitRows)
        FileManager.default.createFile(atPath: options.outURL.path, contents: nil)
        let out = try FileHandle(forWritingTo: options.outURL)
        defer { try? out.close() }
        var header = Data(magic.utf8)
        for value in [options.context, options.scored, vocab] { header.append(contentsOf: le32(value)) }
        for token in tokens { header.append(contentsOf: le32(Int(token))) }
        out.write(header)

        let first = options.context - options.scored
        let started = Date()
        await runner.resetSequence(slot: 0)
        var snapshotSummary = ""
        if options.snapshotRestore {
            let cut = options.snapshotPrefix ?? first
            let head = try await runner.prefillChunked(
                tokens: tokens[0..<cut], startPosition: 0, outputMode: .logits,
                config: prefillConfig, into: logits) { _ in }
            guard head.seed == .logitsWritten else { throw CompareError.noLogits }
            let snapshot = try runner.captureInferenceState()
            let gdnFormat = snapshot.descriptor.gdnStateFormat ?? "fp32"
            snapshotSummary = String(
                format: " snapshot_cut=%d snapshot_mib=%.2f gdn_format=%@",
                cut, Double(snapshot.payload.count) / 1_048_576.0, gdnFormat)
            await runner.resetSequence(slot: 0)
            try runner.restoreInferenceState(snapshot)
            if cut < first {
                let tail = try await runner.prefillChunked(
                    tokens: tokens[cut..<first], startPosition: cut, outputMode: .logits,
                    config: prefillConfig, into: logits) { _ in }
                guard tail.seed == .logitsWritten else { throw CompareError.noLogits }
            }
        } else {
            let prefill = try await runner.prefillChunked(
                tokens: tokens[0..<first], startPosition: 0, outputMode: .logits,
                config: prefillConfig, into: logits) { _ in }
            guard prefill.seed == .logitsWritten else { throw CompareError.noLogits }
        }
        let prefillSeconds = Date().timeIntervalSince(started)
        let softcap = runner.finalLogitSoftcap
        out.write(logSoftmaxRow(logits, vocab: vocab, softcap: softcap))
        for position in first..<(options.context - 1) {
            let tok = tokens[position]
            try await runner.produce(token: tok, position: position, into: logits)
            if runner.isTempoRollbackActive, runner.lastTokenTempoSubstitutions > 0 {
                let pTop1 = top1Prob(logits, vocab: vocab, softcap: softcap)
                if runner.shouldRollbackLastTempoToken(top1Prob: pTop1) {
                    try await runner.rollbackAndReproduceExact(
                        token: tok, position: position, slot: 0, into: logits)
                }
            }
            out.write(logSoftmaxRow(logits, vocab: vocab, softcap: softcap))
        }
        var rbSummary = ""
        if runner.isTempoRollbackActive {
            rbSummary = String(
                format: " tempo_rb=%llu/%llu stand_ins=%llu",
                runner.totalTempoRollbacks, runner.totalTempoRollbackCandidates,
                runner.totalTempoSubstitutions)
        } else if runner.isTempoActive {
            rbSummary = String(format: " stand_ins=%llu", runner.totalTempoSubstitutions)
        }
        print(String(format: "kvdump kv=%@ gdn_snap=%@ context=%d scored=%d vocab=%d prefill=%.1fs total=%.1fs%@%@ -> %@",
                     options.kvPair.label, options.gdnSnapshotPrecision.label,
                     options.context, options.scored, vocab, prefillSeconds,
                     Date().timeIntervalSince(started), snapshotSummary, rbSummary, options.outURL.path))
    }

    static func score(arguments: [String]) throws {
        guard arguments.count == 2 else { throw CompareError.usage }
        let reference = try Data(contentsOf: URL(fileURLWithPath: arguments[0]), options: .alwaysMapped)
        let test = try Data(contentsOf: URL(fileURLWithPath: arguments[1]), options: .alwaysMapped)
        let a = try Dump(reference), b = try Dump(test)
        guard a.context == b.context, a.scored == b.scored, a.vocab == b.vocab,
              a.tokens == b.tokens else {
            throw CompareError.mismatch
        }
        var kls: [Double] = []
        var sameTop = 0
        var refTarget = 0.0, testTarget = 0.0
        let first = a.context - a.scored
        for row in 0..<a.scored {
            let target = Int(a.tokens[first + row])
            var kl = 0.0
            var topA = (index: 0, value: -Float.infinity), topB = topA
            a.withRow(row) { pa in
                b.withRow(row) { pb in
                    for i in 0..<a.vocab {
                        let la = Float(pa[i]), lb = Float(pb[i])
                        if la > topA.value { topA = (i, la) }
                        if lb > topB.value { topB = (i, lb) }
                        let p = Double(exp(la))
                        if p > 0 { kl += p * Double(la - lb) }
                    }
                    refTarget += Double(Float(pa[target]))
                    testTarget += Double(Float(pb[target]))
                }
            }
            kls.append(max(0, kl))
            if topA.index == topB.index { sameTop += 1 }
        }
        let sorted = kls.sorted()
        func quantile(_ q: Double) -> Double { sorted[min(sorted.count - 1, Int(q * Double(sorted.count)))] }
        let mean = kls.reduce(0, +) / Double(kls.count)
        let variance = kls.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(max(1, kls.count - 1))
        print(String(format: "positions %d (context %d, last %d scored)", a.scored, a.context, a.scored))
        print(String(format: "mean KLD     %.6f ± %.6f", mean, (variance / Double(kls.count)).squareRoot()))
        print(String(format: "median KLD   %.6f", quantile(0.5)))
        print(String(format: "p99 KLD      %.6f", quantile(0.99)))
        print(String(format: "max KLD      %.6f", sorted.last ?? 0))
        print(String(format: "same top     %.2f%%", 100 * Double(sameTop) / Double(a.scored)))
        print(String(format: "mean logp(target)  reference %.5f  test %.5f",
                     refTarget / Double(a.scored), testTarget / Double(a.scored)))
    }

    // MARK: -

    private struct Dump {
        let context: Int, scored: Int, vocab: Int
        let tokens: [Int32]
        let data: Data
        let rowsOffset: Int

        init(_ data: Data) throws {
            guard data.count > 20, String(decoding: data.prefix(8), as: UTF8.self) == KVCompare.magic else {
                throw CompareError.malformed
            }
            func i32(_ offset: Int) -> Int {
                data.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: offset, as: Int32.self)) }
            }
            context = i32(8); scored = i32(12); vocab = i32(16)
            tokens = (0..<context).map { Int32(i32(20 + 4 * $0)) }
            rowsOffset = 20 + 4 * context
            guard data.count == rowsOffset + scored * vocab * 2 else { throw CompareError.malformed }
            self.data = data
        }

        func withRow(_ row: Int, _ body: (UnsafeBufferPointer<Float16>) -> Void) {
            data.withUnsafeBytes { raw in
                let base = raw.baseAddress!.advanced(by: rowsOffset + row * vocab * 2)
                body(UnsafeBufferPointer(start: base.assumingMemoryBound(to: Float16.self), count: vocab))
            }
        }
    }

    private enum CompareError: Error, CustomStringConvertible {
        case usage, noLogits, mismatch, malformed
        case tooShort(Int, Int)
        var description: String {
            switch self {
            case .usage:
                return "usage: kvdump <model> <text> <context> <scored> <out> <4|8|16|16/8|8/4> "
                    + "[--kv-k-bits <N>] [--kv-v-bits <N>] [--gdn-snapshot-bits <32|8>] "
                    + "[--snapshot-restore] [--snapshot-prefix <tokens>] | "
                    + "kvscore <reference> <test>"
            case .noLogits: return "prefill did not write logits"
            case .mismatch: return "the two dumps are not of the same tokens and shape"
            case .malformed: return "not a kvdump file"
            case .tooShort(let have, let want): return "text has \(have) tokens, \(want) wanted"
            }
        }
    }

    private static func le32(_ value: Int) -> [UInt8] {
        withUnsafeBytes(of: Int32(truncatingIfNeeded: value).littleEndian, Array.init)
    }

    static func makeLogits(rows: Int) throws -> MTLBuffer {
        guard let buffer = MTLCreateSystemDefaultDevice()?.makeBuffer(
            length: rows * MemoryLayout<Float16>.size, options: .storageModeShared) else {
            throw CompareError.noLogits
        }
        return buffer
    }

    /// The row's log-softmax over the first `vocab` logits, as Float16.
    private static func logSoftmaxRow(_ logits: MTLBuffer, vocab: Int, softcap: Float = 0) -> Data {
        let half = logits.contents().bindMemory(to: Float16.self, capacity: vocab)
        var maxValue = -Float.infinity
        for i in 0..<vocab {
            var z = Float(half[i])
            if softcap > 0 { z = softcap * tanhf(z / softcap) }
            maxValue = max(maxValue, z)
        }
        var sum = 0.0
        for i in 0..<vocab {
            var z = Float(half[i])
            if softcap > 0 { z = softcap * tanhf(z / softcap) }
            sum += Double(exp(z - maxValue))
        }
        let logSum = Float(log(sum)) + maxValue
        var row = [Float16](repeating: 0, count: vocab)
        for i in 0..<vocab {
            var z = Float(half[i])
            if softcap > 0 { z = softcap * tanhf(z / softcap) }
            row[i] = Float16(z - logSum)
        }
        return row.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    private static func top1Prob(_ logits: MTLBuffer, vocab: Int, softcap: Float = 0) -> Float {
        let half = logits.contents().bindMemory(to: Float16.self, capacity: vocab)
        var maxValue = -Float.infinity
        for i in 0..<vocab {
            var z = Float(half[i])
            if softcap > 0 { z = softcap * tanhf(z / softcap) }
            maxValue = max(maxValue, z)
        }
        var sum = 0.0
        for i in 0..<vocab {
            var z = Float(half[i])
            if softcap > 0 { z = softcap * tanhf(z / softcap) }
            sum += Double(exp(z - maxValue))
        }
        return sum > 0 ? Float(1.0 / sum) : 0
    }

    /// Symmetric convenience overload (used by `ParityCompare`).
    static func loadRunner(modelURL: URL, maxContext: Int, precision: KVCachePrecision) throws
        -> (RealForwardRunner, Int, Int, PrefillRuntimeConfig) {
        try loadRunner(modelURL: modelURL, maxContext: maxContext,
                       kvPair: KVCachePrecisionPair(symmetric: precision))
    }

    /// The install loaded as the CLI's KL tool loads it, logits head forced,
    /// Tempo off, at `kvPair` and `gdnSnapshotPrecision`.
    static func loadRunner(modelURL: URL,
                           maxContext: Int,
                           kvPair: KVCachePrecisionPair,
                           gdnSnapshotPrecision: GDNSnapshotPrecision = .fp32) throws
        -> (RealForwardRunner, Int, Int, PrefillRuntimeConfig) {
        let identity = try ManifestReader.peekIdentity(directoryURL: modelURL)
        let arch = try ArchConfig.resolved(forFamily: identity.family, directoryURL: modelURL)
        let manifest = try ManifestReader.load(directoryURL: modelURL, expecting: arch)
        let profile = ModelProfile.resolve(identity: identity)
        let slotOverride = ProcessInfo.processInfo.environment["STOWAWAY_EXPERT_CACHE_SLOTS"]
            .flatMap(Int.init)
        let slots = slotOverride ?? RuntimeConfiguration.expertCacheSlots(
            expertStrideBytes: manifest.expertStride,
            layers: manifest.arch.numLayers,
            budgetBytes: RuntimeConfiguration.affordableExpertCacheBudget(profile.expertCacheBudgetBytes))
        let loadRuntime = try RuntimeConfiguration(expertCacheSlots: slots, forceLogitsHead: true)
        let context = try MetalContext()
        let model = try Model.load(
            directoryURL: modelURL, device: context.device, expecting: arch,
            streamingMode: .pread(slotCount: loadRuntime.expertCacheSlots),
            expertCachePolicy: loadRuntime.modelExpertCachePolicy,
            integrityPolicy: .resolved(directoryURL: modelURL))
        let runtime = try RuntimeConfiguration(
            expertCacheSlots: loadRuntime.expertCacheSlots,
            expertCachePolicy: loadRuntime.expertCachePolicy,
            prefillChunkTokens: profile.prefillChunkTokens ?? RuntimeConfiguration.qwenLongPrefillChunkTokens,
            prefillAttentionPath: loadRuntime.prefillAttentionPath,
            forceLogitsHead: true,
            kvCacheKeyPrecision: kvPair.key,
            kvCacheValuePrecision: kvPair.value,
            gdnSnapshotPrecision: gdnSnapshotPrecision)
        let runner = try RealForwardRunner(model: model, context: context,
                                           maxContext: max(maxContext, 4096),
                                           runtimeConfiguration: runtime)
        return (runner, model.config.unpaddedVocabSize, model.config.vocabSize, runtime.prefillConfig)
    }
}
