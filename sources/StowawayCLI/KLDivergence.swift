import Foundation
import Metal
import Stowaway

/// A reference file written by llama.cpp's `llama-perplexity
/// --kl-divergence-base <file>`: the evaluation tokens and, for every scored
/// position, the reference model's log-probabilities over the whole
/// vocabulary, quantized to 16 bits a row.
///
/// Layout (all little-endian): `_logits_`, n_ctx (u32), n_vocab (i32),
/// n_chunk (i32), n_ctx*n_chunk token ids (i32), then per chunk
/// `n_ctx - 1 - n_ctx/2` rows of `nv = 2*((n_vocab+1)/2) + 4` u16 values. A
/// row's first four u16 are two floats, scale and min_log_prob; value `q` at
/// vocabulary index `i` decodes to `scale*q + min_log_prob`. Row `r` of a
/// chunk holds the distribution after position `n_ctx/2 + r`.
public struct LlamaLogitsBase {
    public let nCtx: Int
    public let nVocab: Int
    public let nChunk: Int
    public let tokens: [Int32]
    let data: Data
    let payloadOffset: Int

    /// Positions scored per chunk: llama.cpp skips the first half of each
    /// window so every scored token has at least `n_ctx/2` of context.
    public var firstScored: Int { nCtx / 2 }
    public var rowsPerChunk: Int { nCtx - 1 - nCtx / 2 }
    /// u16 values per row: the padded vocabulary plus the two-float header.
    public var rowStride: Int { 2 * ((nVocab + 1) / 2) + 4 }

    public init(data: Data) throws {
        let headerBytes = 8 + 4 * 3
        guard data.count >= headerBytes,
              String(decoding: data.prefix(8), as: UTF8.self) == "_logits_" else {
            throw KLDError.malformedBase("missing the _logits_ header")
        }
        func readI32(_ offset: Int) -> Int {
            data.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: offset, as: Int32.self)) }
        }
        nCtx = readI32(8)
        nVocab = readI32(12)
        nChunk = readI32(16)
        guard nCtx >= 4, nVocab > 0, nChunk > 0 else {
            throw KLDError.malformedBase("n_ctx \(nCtx), n_vocab \(nVocab), n_chunk \(nChunk)")
        }
        let tokenCount = nCtx * nChunk
        payloadOffset = headerBytes + tokenCount * 4
        let rowStride = 2 * ((nVocab + 1) / 2) + 4
        let expected = payloadOffset + nChunk * (nCtx - 1 - nCtx / 2) * rowStride * 2
        guard data.count == expected else {
            throw KLDError.malformedBase("\(data.count) bytes, expected \(expected)")
        }
        tokens = data.withUnsafeBytes { raw in
            (0..<tokenCount).map {
                raw.loadUnaligned(fromByteOffset: headerBytes + $0 * 4, as: Int32.self)
            }
        }
        self.data = data
    }

    /// Calls `body` with row `row` of chunk `chunk` (header floats included).
    public func withRow<R>(chunk: Int, row: Int,
                           _ body: (UnsafeBufferPointer<UInt16>) throws -> R) rethrows -> R {
        let offset = payloadOffset + ((chunk * rowsPerChunk) + row) * rowStride * 2
        return try data.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: offset)
                .assumingMemoryBound(to: UInt16.self)
            return try body(UnsafeBufferPointer(start: base, count: rowStride))
        }
    }
}

public enum KLDError: Error, CustomStringConvertible {
    case malformedBase(String)
    case mismatch(String)

    public var description: String {
        switch self {
        case .malformedBase(let detail): return "not a llama.cpp logits file: \(detail)"
        case .mismatch(let detail): return detail
        }
    }
}

/// Accumulates the statistics `llama-perplexity --kl-divergence` reports,
/// with the same arithmetic, so a number from here and one from llama.cpp
/// measure the same thing against the same reference file.
public struct KLDAccumulator {
    public private(set) var kldValues: [Float] = []
    /// The model's negative log-likelihood of the target at each position,
    /// in scoring order (`STOWAWAY_KLD_NLL_OUT` writes them out).
    public private(set) var nllValues: [Float] = []
    /// The model's top token and its log-probability at each position.
    public private(set) var topIDs: [Int32] = []
    public private(set) var topLogProbs: [Float] = []
    /// Tempo stand-ins in the forward pass that produced each position's
    /// logits (filled by the scorer, not by `add`).
    public var standIns: [UInt32] = []
    var sumNLL = 0.0
    var sumNLLBase = 0.0
    var sameTop = 0

    public init() {}

    /// Scores one position: `logits` are the model's raw logits over the
    /// vocabulary, `baseRow` the reference row, `target` the next token.
    public mutating func add(logits: UnsafeBufferPointer<Float>,
                             baseRow: UnsafeBufferPointer<UInt16>,
                             target: Int) {
        let nVocab = logits.count
        var maxLogit = logits[0]
        var imax = 0
        for i in 1..<nVocab where logits[i] > maxLogit {
            maxLogit = logits[i]
            imax = i
        }
        var sumExp = 0.0
        for i in 0..<nVocab { sumExp += Double(expf(logits[i] - maxLogit)) }
        let logSumExp = Float(log(sumExp))
        let (scale, minLogProb) = UnsafeRawPointer(baseRow.baseAddress!).withMemoryRebound(
            to: Float.self, capacity: 2) { ($0[0], $0[1]) }
        let q = UnsafeBufferPointer(rebasing: baseRow[4...])

        let nll = maxLogit + logSumExp - logits[target]
        nllValues.append(nll)
        topIDs.append(Int32(imax))
        topLogProbs.append(-logSumExp)
        sumNLL += Double(nll)
        sumNLLBase += Double(-(scale * Float(q[target]) + minLogProb))

        let logNorm = maxLogit + logSumExp
        var kld = 0.0
        var imaxBase = 0
        var baseMax = -Float.infinity
        for i in 0..<nVocab {
            let pLogBase = scale * Float(q[i]) + minLogProb
            if pLogBase > baseMax {
                baseMax = pLogBase
                imaxBase = i
            }
            if pLogBase > -16 {
                kld += Double(expf(pLogBase) * (pLogBase - logits[i] + logNorm))
            }
        }
        kldValues.append(Float(kld))
        if imax == imaxBase { sameTop += 1 }
    }

    public struct Summary: Equatable {
        public let count: Int
        public let meanKLD: Double
        public let meanKLDUncertainty: Double
        public let medianKLD: Double
        public let p90KLD: Double
        public let p99KLD: Double
        public let p999KLD: Double
        public let maxKLD: Double
        public let sameTopFraction: Double
        public let perplexity: Double
        public let basePerplexity: Double
    }

    public func summary() -> Summary {
        let n = kldValues.count
        let sorted = kldValues.sorted()
        func quantile(_ q: Double) -> Double {
            n == 0 ? 0 : Double(sorted[min(n - 1, Int((Double(n - 1) * q).rounded()))])
        }
        let mean = n == 0 ? 0 : kldValues.reduce(0.0) { $0 + Double($1) } / Double(n)
        let meanSquare = n == 0 ? 0 : kldValues.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(n)
        let variance = meanSquare - mean * mean
        let uncertainty = n > 10 && variance > 0 ? (variance / Double(n - 1)).squareRoot() : 0
        return Summary(count: n, meanKLD: mean, meanKLDUncertainty: uncertainty,
                       medianKLD: quantile(0.5), p90KLD: quantile(0.9),
                       p99KLD: quantile(0.99), p999KLD: quantile(0.999),
                       maxKLD: sorted.last.map(Double.init) ?? 0,
                       sameTopFraction: n == 0 ? 0 : Double(sameTop) / Double(n),
                       perplexity: n == 0 ? 0 : exp(sumNLL / Double(n)),
                       basePerplexity: n == 0 ? 0 : exp(sumNLLBase / Double(n)))
    }
}

/// `--kld-base`: scores this install against a llama.cpp reference file.
/// Each chunk starts from a clean sequence like llama.cpp's: the first half
/// plus one token goes through chunked prefill (the logits it leaves are the
/// first scored row), and every later position through the single-token
/// decode step, the path generation runs. The logits head is forced, so this
/// measures what the sampler sees.
public func runKLDivergence(args: Args, basePath: String, chunkLimit: Int?,
                            stdout: FileHandle = .standardOutput,
                            stderr: FileHandle = .standardError) async -> RunResult {
    do {
        let base = try LlamaLogitsBase(
            data: try Data(contentsOf: URL(fileURLWithPath: basePath), options: [.alwaysMapped]))
        let (runner, vocab, prefillConfig, softcap) = try loadKLDRunner(args: args, nCtx: base.nCtx)
        // An install may pad its head past the checkpoint's vocabulary (the
        // qwen36 family is 248,320 rows; MiniCPM-V 4.7 ships 248,144 and is
        // padded with zero rows). The padded ids are not tokens, so only the
        // reference's own rows are compared.
        guard vocab >= base.nVocab else {
            throw KLDError.mismatch("vocabulary differs: install \(vocab), reference \(base.nVocab)")
        }
        let chunks = min(base.nChunk, chunkLimit ?? base.nChunk)
        // llama.cpp replaces each chunk's first token with BOS when its
        // tokenizer adds one (`tokens[batch_start] = bos`), but the file keeps
        // the raw tokens. Its tokenizer added one exactly when the stream
        // begins with the model's BOS id, so do the same then (LFM2 does,
        // Qwen does not).
        let tokenizer = try await GFTokenizer.load(
            forModelDirectory: URL(fileURLWithPath: args.model))
        let chunkBOS: Int32? = base.tokens.first == tokenizer.bosID ? tokenizer.bosID : nil
        stdout.write(Data(("reference: \(base.nChunk) chunks of \(base.nCtx), vocab \(base.nVocab); "
                           + "scoring \(chunks) chunks, \(base.rowsPerChunk) positions each\n").utf8))
        let logitsBuffer = try makeLogitsBuffer(vocab: vocab)
        var acc = KLDAccumulator()
        for chunk in 0..<chunks {
            try Task.checkCancellation()
            let started = Date()
            try await scoreChunk(base: base, chunk: chunk, runner: runner,
                                 chunkBOS: chunkBOS, softcap: softcap,
                                 prefillConfig: prefillConfig,
                                 logitsBuffer: logitsBuffer, into: &acc)
            let s = acc.summary()
            stdout.write(Data(String(format: "chunk %3d/%d  %.1fs  mean KLD %.5f ± %.5f  same top %.2f%%\n",
                                     chunk + 1, chunks, Date().timeIntervalSince(started),
                                     s.meanKLD, s.meanKLDUncertainty,
                                     100 * s.sameTopFraction).utf8))
        }
        stdout.write(Data(formatKLDSummary(acc.summary()).utf8))
        // Per-position NLL and KLD as raw little-endian float32, for paired
        // comparisons of two runs over the same reference.
        if let path = ProcessInfo.processInfo.environment["STOWAWAY_KLD_NLL_OUT"], !path.isEmpty {
            let nll = acc.nllValues.withUnsafeBytes { Data($0) }
            let kld = acc.kldValues.withUnsafeBytes { Data($0) }
            try nll.write(to: URL(fileURLWithPath: path))
            try kld.write(to: URL(fileURLWithPath: path + ".kld"))
            // Per position: the model's top token (int32), its log-probability
            // (float32) and the Tempo stand-ins behind it (uint32).
            try acc.topIDs.withUnsafeBytes { Data($0) }
                .write(to: URL(fileURLWithPath: path + ".top"))
            try acc.topLogProbs.withUnsafeBytes { Data($0) }
                .write(to: URL(fileURLWithPath: path + ".toplp"))
            try acc.standIns.withUnsafeBytes { Data($0) }
                .write(to: URL(fileURLWithPath: path + ".standins"))
        }
        if runner.totalTempoSubstitutions > 0 || runner.isTempoRollbackActive {
            let ranks = runner.tempoSubstitutionsByRank.enumerated()
                .map { "r\($0.offset)=\($0.element)" }.joined(separator: " ")
            stdout.write(Data(("tempo stand-ins \(runner.totalTempoSubstitutions) by router rank: "
                               + ranks + "\n").utf8))
            if runner.isTempoRollbackActive {
                let pct = acc.kldValues.isEmpty ? 0.0
                    : 100.0 * Double(runner.totalTempoRollbacks) / Double(acc.kldValues.count)
                stdout.write(Data(String(
                    format: "tempo rollbacks %llu / %d (%.2f%%, candidates %llu)\n",
                    runner.totalTempoRollbacks, acc.kldValues.count,
                    pct, runner.totalTempoRollbackCandidates).utf8))
            }
        }
        return RunResult(exitCode: 0)
    } catch is CancellationError {
        return RunResult(exitCode: 130)
    } catch {
        stderr.write(Data("error: \(error)\n".utf8))
        return RunResult(exitCode: 1)
    }
}

private func scoreChunk(base: LlamaLogitsBase, chunk: Int, runner: RealForwardRunner,
                        chunkBOS: Int32?, softcap: Float,
                        prefillConfig: PrefillRuntimeConfig, logitsBuffer: MTLBuffer,
                        into acc: inout KLDAccumulator) async throws {
    var tokens = base.tokens[(chunk * base.nCtx)..<((chunk + 1) * base.nCtx)]
    if let chunkBOS { tokens[tokens.startIndex] = chunkBOS }
    let first = tokens.startIndex + base.firstScored
    var row = [Float](repeating: 0, count: base.nVocab)
    func loadSoftcappedRow() {
        let half = logitsBuffer.contents().bindMemory(to: Float16.self, capacity: base.nVocab)
        for i in 0..<base.nVocab { row[i] = Float(half[i]) }
        // The head writes raw logits; the sampler folds them through the
        // family's final softcap, and so does llama.cpp's graph, so the
        // scored distribution is the capped one.
        if softcap > 0 {
            for i in 0..<base.nVocab { row[i] = softcap * tanhf(row[i] / softcap) }
        }
    }
    func top1ProbOfLoadedRow() -> Float {
        var maxLogit = row[0]
        for i in 1..<base.nVocab where row[i] > maxLogit { maxLogit = row[i] }
        var sumExp = 0.0
        for i in 0..<base.nVocab { sumExp += Double(expf(row[i] - maxLogit)) }
        return sumExp > 0 ? Float(1.0 / sumExp) : 0
    }
    func score(_ r: Int, rowAlreadyLoaded: Bool = false) {
        if !rowAlreadyLoaded { loadSoftcappedRow() }
        let target = Int(tokens[first + r + 1])
        base.withRow(chunk: chunk, row: r) { baseRow in
            row.withUnsafeBufferPointer { acc.add(logits: $0, baseRow: baseRow, target: target) }
        }
    }
    await runner.resetSequence(slot: 0)
    let result = try await runner.prefillChunked(
        tokens: tokens[tokens.startIndex...first], startPosition: 0,
        outputMode: .logits, config: prefillConfig, into: logitsBuffer) { _ in }
    guard result.seed == .logitsWritten else {
        throw KLDError.mismatch("prefill returned \(result.seed) instead of logits")
    }
    acc.standIns.append(0)
    score(0)
    for r in 1..<base.rowsPerChunk {
        let position = base.firstScored + r
        let token = tokens[tokens.startIndex + position]
        let before = runner.totalTempoSubstitutions
        try await runner.produce(token: token, position: position, into: logitsBuffer)
        var loaded = false
        if runner.isTempoRollbackActive, runner.lastTokenTempoSubstitutions > 0 {
            loadSoftcappedRow()
            loaded = true
            let pTop1 = top1ProbOfLoadedRow()
            if runner.shouldRollbackLastTempoToken(top1Prob: pTop1) {
                try await runner.rollbackAndReproduceExact(
                    token: token, position: position, slot: 0, into: logitsBuffer)
                loaded = false
            }
        }
        acc.standIns.append(UInt32(clamping: runner.totalTempoSubstitutions &- before))
        score(r, rowAlreadyLoaded: loaded)
    }
}

private func makeLogitsBuffer(vocab: Int) throws -> MTLBuffer {
    guard let buffer = MTLCreateSystemDefaultDevice()?.makeBuffer(
        length: vocab * MemoryLayout<Float16>.size, options: .storageModeShared) else {
        throw KLDError.mismatch("could not allocate the logits buffer")
    }
    return buffer
}

/// Loads the install the way `run` does, with the logits head forced. Also
/// returns the family's final logit softcap (0: none), which the scorer
/// applies to the head's raw logits as the sampler does.
private func loadKLDRunner(args: Args, nCtx: Int) throws
    -> (RealForwardRunner, Int, PrefillRuntimeConfig, Float) {
    let modelURL = URL(fileURLWithPath: args.model)
    let identity = try ManifestReader.peekIdentity(directoryURL: modelURL)
    let expectedArch = try ArchConfig.resolved(forFamily: identity.family, directoryURL: modelURL)
    let manifest = try ManifestReader.load(directoryURL: modelURL, expecting: expectedArch)
    let slots = args.expertCacheSlots ?? RuntimeConfiguration.expertCacheSlots(
        expertStrideBytes: manifest.cacheExpertStride,
        layers: manifest.arch.numLayers,
        budgetBytes: RuntimeConfiguration.affordableExpertCacheBudget(
            ModelProfile.resolve(identity: identity).expertCacheBudgetBytes))
    let loadRuntime = try RuntimeConfiguration(
        expertCacheSlots: slots,
        rdadvisePolicy: RDAdvicePolicyMode.parse(args.rdadvise),
        forceLogitsHead: true)
    let context = try MetalContext()
    let model = try Model.load(
        directoryURL: modelURL, device: context.device, expecting: expectedArch,
        streamingMode: .pread(slotCount: loadRuntime.expertCacheSlots),
        expertCachePolicy: loadRuntime.modelExpertCachePolicy,
        integrityPolicy: .resolved(directoryURL: modelURL),
        slotLayoutOverride: args.slotLayout)
    let runtime = try RuntimeConfiguration(
        expertCacheSlots: loadRuntime.expertCacheSlots,
        expertCachePolicy: loadRuntime.expertCachePolicy,
        rdadvisePolicy: loadRuntime.rdadvisePolicy,
        prefillChunkTokens: ModelProfile.resolve(identity: identity).prefillChunkTokens
            ?? RuntimeConfiguration.qwenLongPrefillChunkTokens,
        prefillAttentionPath: loadRuntime.prefillAttentionPath,
        forceLogitsHead: true,
        kvCacheKeyPrecision: args.kvCacheKeyPrecision,
        kvCacheValuePrecision: args.kvCacheValuePrecision,
        gdnSnapshotPrecision: args.gdnSnapshotPrecision,
        // --tempo and its knobs were dropped here, so a scored run with the
        // flag silently measured Tempo off (only STOWAWAY_TEMPO=1 worked).
        tempoMode: args.tempo ? true : nil,
        tempoMinRank: args.tempoMinRank,
        tempoBudget: args.tempoBudget,
        tempoRollback: args.tempoRollback ? true : nil,
        tempoRollbackP: args.tempoRollbackP)
    let runner = try RealForwardRunner(model: model, context: context,
                                       maxContext: max(nCtx, 4096),
                                       runtimeConfiguration: runtime)
    return (runner, model.config.vocabSize, runtime.prefillConfig, Float(model.config.finalLogitSoftcap))
}

public func formatKLDSummary(_ s: KLDAccumulator.Summary) -> String {
    var out = "\n[kl-divergence over \(s.count) positions]\n"
    out += String(format: "  mean KLD     %.6f ± %.6f\n", s.meanKLD, s.meanKLDUncertainty)
    out += String(format: "  median KLD   %.6f\n", s.medianKLD)
    out += String(format: "  90%% KLD      %.6f\n", s.p90KLD)
    out += String(format: "  99%% KLD      %.6f\n", s.p99KLD)
    out += String(format: "  99.9%% KLD    %.6f\n", s.p999KLD)
    out += String(format: "  max KLD      %.6f\n", s.maxKLD)
    out += String(format: "  same top     %.3f%%\n", 100 * s.sameTopFraction)
    out += String(format: "  PPL(Q) %.4f   PPL(base) %.4f\n", s.perplexity, s.basePerplexity)
    return out
}
