import Foundation
import Metal
import TinyTitan

/// Teacher-forced comparison of two runs of one install that differ only in
/// how they store the KV cache (or any other runtime setting), at the end of a
/// long context: the question a KV-precision change has to answer.
///
///   TinyTitanBench kvdump <model> <text> <context> <scored> <out> <kvbits>
///     reads the first `context` tokens of `text`, prefills all but the last
///     `scored`, then steps through those one at a time, and writes the
///     log-probabilities the model gave every next token at those positions.
///   TinyTitanBench kvscore <reference> <test>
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

    static func dump(arguments: [String]) async throws {
        guard arguments.count == 6,
              let context = Int(arguments[2]), let scored = Int(arguments[3]),
              let bits = Int(arguments[5]), [4, 8, 16].contains(bits),
              scored > 0, context > scored + 1 else {
            throw CompareError.usage
        }
        let modelURL = URL(fileURLWithPath: arguments[0])
        let text = try String(contentsOfFile: arguments[1], encoding: .utf8)
        let outURL = URL(fileURLWithPath: arguments[4])
        // Inkling 2 stores 8-bit K/V only on the opt-in.
        if bits != 16 { setenv("TINYTITAN_INKLING_KV8", "1", 1) }
        let precision: KVCachePrecision = bits == 16 ? .fp16 : (bits == 8 ? .int8 : .int4)

        let tokenizer = try await GFTokenizer.load(forModelDirectory: modelURL)
        let all = tokenizer.encode(text, addBOS: false)
        guard all.count >= context else {
            throw CompareError.tooShort(all.count, context)
        }
        let tokens = Array(all.prefix(context))
        let (runner, vocab, logitRows, prefillConfig) = try loadRunner(modelURL: modelURL,
                                                                       maxContext: context,
                                                                       precision: precision)
        let logits = try makeLogits(rows: logitRows)
        FileManager.default.createFile(atPath: outURL.path, contents: nil)
        let out = try FileHandle(forWritingTo: outURL)
        defer { try? out.close() }
        var header = Data(magic.utf8)
        for value in [context, scored, vocab] { header.append(contentsOf: le32(value)) }
        for token in tokens { header.append(contentsOf: le32(Int(token))) }
        out.write(header)

        let first = context - scored
        let started = Date()
        await runner.resetSequence(slot: 0)
        let prefill = try await runner.prefillChunked(
            tokens: tokens[0..<first], startPosition: 0, outputMode: .logits,
            config: prefillConfig, into: logits) { _ in }
        guard prefill.seed == .logitsWritten else { throw CompareError.noLogits }
        let prefillSeconds = Date().timeIntervalSince(started)
        out.write(logSoftmaxRow(logits, vocab: vocab))
        for position in first..<(context - 1) {
            try await runner.produce(token: tokens[position], position: position, into: logits)
            out.write(logSoftmaxRow(logits, vocab: vocab))
        }
        print(String(format: "kvdump bits=%d context=%d scored=%d vocab=%d prefill=%.1fs total=%.1fs -> %@",
                     bits, context, scored, vocab, prefillSeconds,
                     Date().timeIntervalSince(started), outURL.path))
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
                return "usage: kvdump <model> <text> <context> <scored> <out> <4|8|16> | "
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

    private static func makeLogits(rows: Int) throws -> MTLBuffer {
        guard let buffer = MTLCreateSystemDefaultDevice()?.makeBuffer(
            length: rows * MemoryLayout<Float16>.size, options: .storageModeShared) else {
            throw CompareError.noLogits
        }
        return buffer
    }

    /// The row's log-softmax over the first `vocab` logits, as Float16.
    private static func logSoftmaxRow(_ logits: MTLBuffer, vocab: Int) -> Data {
        let half = logits.contents().bindMemory(to: Float16.self, capacity: vocab)
        var maxValue = -Float.infinity
        for i in 0..<vocab { maxValue = max(maxValue, Float(half[i])) }
        var sum = 0.0
        for i in 0..<vocab { sum += Double(exp(Float(half[i]) - maxValue)) }
        let logSum = Float(log(sum)) + maxValue
        var row = [Float16](repeating: 0, count: vocab)
        for i in 0..<vocab { row[i] = Float16(Float(half[i]) - logSum) }
        return row.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    /// The install loaded as the CLI's KL tool loads it, logits head forced,
    /// HotRod off, at `precision`.
    private static func loadRunner(modelURL: URL, maxContext: Int, precision: KVCachePrecision) throws
        -> (RealForwardRunner, Int, Int, PrefillRuntimeConfig) {
        let identity = try ManifestReader.peekIdentity(directoryURL: modelURL)
        let arch = try ArchConfig.resolved(forFamily: identity.family, directoryURL: modelURL)
        let manifest = try ManifestReader.load(directoryURL: modelURL, expecting: arch)
        let profile = ModelProfile.resolve(identity: identity)
        let slots = RuntimeConfiguration.expertCacheSlots(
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
            kvCachePrecision: precision)
        let runner = try RealForwardRunner(model: model, context: context,
                                           maxContext: max(maxContext, 4096),
                                           runtimeConfiguration: runtime)
        return (runner, model.config.unpaddedVocabSize, model.config.vocabSize, runtime.prefillConfig)
    }
}
