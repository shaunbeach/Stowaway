import Foundation
import Testing
@testable import TinyTitanCLICore

/// The reference file and the KLD arithmetic, against llama.cpp's own writer
/// (`log_softmax` in tools/perplexity/perplexity.cpp) re-implemented here.
@Suite struct KLDivergenceTests {
    /// llama.cpp's row encoding: two floats, then each logit's offset above
    /// `max - 16` quantized to 16 bits.
    static func encodeRow(_ logits: [Float]) -> [UInt16] {
        let maxLogit = logits.max()!
        let minLogit = max(logits.min()!, maxLogit - 16)
        let logSumExp = Float(log(logits.reduce(0.0) { $0 + Double(expf($1 - maxLogit)) }))
        let minLogProb = minLogit - maxLogit - logSumExp
        let scale = (maxLogit - minLogit) / 65535
        var row = [UInt16](repeating: 0, count: 2 * ((logits.count + 1) / 2) + 4)
        withUnsafeBytes(of: scale) { row[0] = $0.load(as: UInt16.self); row[1] = $0.load(fromByteOffset: 2, as: UInt16.self) }
        withUnsafeBytes(of: minLogProb) { row[2] = $0.load(as: UInt16.self); row[3] = $0.load(fromByteOffset: 2, as: UInt16.self) }
        for (i, l) in logits.enumerated() where l > minLogit {
            row[4 + i] = UInt16((( l - minLogit) / scale).rounded())
        }
        return row
    }

    static func baseFile(nCtx: Int, tokens: [Int32], rows: [[Float]]) -> Data {
        var data = Data("_logits_".utf8)
        for v in [Int32(nCtx), Int32(rows[0].count), Int32(tokens.count / nCtx)] {
            withUnsafeBytes(of: v) { data.append(contentsOf: $0) }
        }
        tokens.forEach { t in withUnsafeBytes(of: t) { data.append(contentsOf: $0) } }
        for r in rows { encodeRow(r).forEach { v in withUnsafeBytes(of: v) { data.append(contentsOf: $0) } } }
        return data
    }

    /// Exact KL(P || Q) for two logit vectors.
    static func exactKLD(_ p: [Float], _ q: [Float]) -> Double {
        func logSoftmax(_ x: [Float]) -> [Double] {
            let m = Double(x.max()!)
            let lse = m + log(x.reduce(0.0) { $0 + exp(Double($1) - m) })
            return x.map { Double($0) - lse }
        }
        let lp = logSoftmax(p), lq = logSoftmax(q)
        return zip(lp, lq).reduce(0.0) { $0 + exp($1.0) * ($1.0 - $1.1) }
    }

    @Test func parsesHeaderTokensAndRows() throws {
        // n_ctx 4 scores rows for positions 2 (one row: 4 - 1 - 2).
        let rows: [[Float]] = [[1, 2, 3], [0, 0, 5]]
        let base = try LlamaLogitsBase(data: Self.baseFile(
            nCtx: 4, tokens: [10, 11, 12, 13, 20, 21, 22, 23], rows: rows))
        #expect(base.nCtx == 4 && base.nVocab == 3 && base.nChunk == 2)
        #expect(base.rowsPerChunk == 1 && base.firstScored == 2 && base.rowStride == 8)
        #expect(base.tokens == [10, 11, 12, 13, 20, 21, 22, 23])
        base.withRow(chunk: 1, row: 0) { #expect(Array($0) == Self.encodeRow(rows[1])) }
    }

    @Test func rejectsTruncatedAndForeignFiles() {
        var data = Self.baseFile(nCtx: 4, tokens: [1, 2, 3, 4], rows: [[1, 2, 3]])
        data.removeLast()
        #expect(throws: KLDError.self) { try LlamaLogitsBase(data: data) }
        #expect(throws: KLDError.self) { try LlamaLogitsBase(data: Data("GGUF....".utf8)) }
    }

    @Test func identicalLogitsScoreZeroAndAgreeOnTop() {
        let logits: [Float] = (0..<64).map { Float(($0 * 37) % 64) / 8 }
        var acc = KLDAccumulator()
        let row = Self.encodeRow(logits)
        row.withUnsafeBufferPointer { b in
            logits.withUnsafeBufferPointer { acc.add(logits: $0, baseRow: b, target: 5) }
        }
        let s = acc.summary()
        // Not zero: the reference's 16-bit rounding (16 nats / 65535 a step)
        // leaves a floor of order 1e-4, in llama.cpp's own numbers too.
        #expect(abs(s.meanKLD) < 2e-4)
        #expect(s.sameTopFraction == 1)
        #expect(abs(s.perplexity - s.basePerplexity) / s.perplexity < 1e-3)
    }

    @Test func matchesExactKLDForAShiftedDistribution() {
        let p: [Float] = (0..<64).map { Float(($0 * 37) % 64) / 8 }
        let q: [Float] = p.enumerated().map { $1 + Float($0 % 5) * 0.3 }
        var acc = KLDAccumulator()
        Self.encodeRow(p).withUnsafeBufferPointer { b in
            q.withUnsafeBufferPointer { acc.add(logits: $0, baseRow: b, target: 0) }
        }
        let exact = Self.exactKLD(p, q)
        #expect(exact > 0.05)
        // 16-bit quantization of the reference over a 16-nat range.
        #expect(abs(acc.summary().meanKLD - exact) < 1e-3)
    }

    @Test func kldFlagsParseWithoutAPrompt() throws {
        let args = try Args.parse(["--model", "m", "--kld-base", "ref.bin", "--kld-chunks", "3"])
        #expect(args.kldBase == "ref.bin" && args.kldChunks == 3 && args.prompt == nil)
        #expect(throws: ArgsError.self) { try Args.parse(["--model", "m", "--kld-chunks", "0", "--kld-base", "r"]) }
        #expect(throws: ArgsError.modeMissing) { try Args.parse(["--model", "m"]) }
    }
}
