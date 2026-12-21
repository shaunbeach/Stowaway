import Foundation
import Metal
import TinyTitan

/// `dflash-replay`: the Metal drafter over an activation dump, the same input
/// `benchmark/dflash/dflash_reference.py` reads, so the two can be compared anchor
/// by anchor (docs/studies/qwen4-dflash.md, phase 3). The target model is loaded only
/// for its embedding and head; no target layer runs.
///
///   TinyTitanBench dflash-replay --model <target> --drafter <drafter dir>
///       --dump <dir> [--first-anchor N] [--last-anchor N]
///       [--trace-anchor N --trace-out <file.f16>] --out <file.json>
///
/// For every anchor `p` (default 1 … n-1-S, as the reference) it commits the
/// context through `p - 1`, drafts at `p`, and records the drafts, the
/// selector's confidence and the head's 16 candidates with their logits.
/// `--trace-anchor` also writes that anchor's final-normed block rows.
enum DFlashReplay {
    static func runCommand(_ arguments: [String]) throws -> Bool {
        guard arguments.count > 1, arguments[1] == "dflash-replay" else { return false }
        var options: [String: String] = [:]
        var i = 2
        while i + 1 < arguments.count {
            options[arguments[i]] = arguments[i + 1]
            i += 2
        }
        guard let model = options["--model"], let drafter = options["--drafter"],
              let dump = options["--dump"], let out = options["--out"] else {
            throw ReplayError("usage: dflash-replay --model <dir> --drafter <dir> --dump <dir> --out <json>")
        }
        try run(modelURL: URL(fileURLWithPath: model), drafterURL: URL(fileURLWithPath: drafter),
                dumpURL: URL(fileURLWithPath: dump), outURL: URL(fileURLWithPath: out),
                firstAnchor: options["--first-anchor"].flatMap(Int.init) ?? 1,
                lastAnchor: options["--last-anchor"].flatMap(Int.init),
                traceAnchor: options["--trace-anchor"].flatMap(Int.init),
                traceOut: options["--trace-out"])
        return true
    }

    struct ReplayError: Error, CustomStringConvertible {
        let description: String
        init(_ text: String) { description = text }
    }

    struct AnchorRecord: Codable {
        let anchor: Int
        let drafts: [Int32]
        let confidence: [Float]
        let headTop1: [Int32]
        let candidates: [Int32]
        let logits: [Float]
        let accepted: Int
        let gpuMs: Double
        let walkMs: Double
    }

    struct Report: Codable {
        let model: String
        let drafter: String
        let dump: String
        let positions: Int
        let anchors: [AnchorRecord]
        let commitMs: Double
    }

    /// lint:allow-long one replay: load, read the dump, then the anchor loop.
    static func run(modelURL: URL, drafterURL: URL, dumpURL: URL, outURL: URL,
                    firstAnchor: Int, lastAnchor: Int?, traceAnchor: Int?, traceOut: String?) throws {
        let identity = try ManifestReader.peekIdentity(directoryURL: modelURL)
        let arch = try ArchConfig.resolved(forFamily: identity.family, directoryURL: modelURL)
        let context = try MetalContext()
        let model = try Model.load(directoryURL: modelURL, device: context.device, expecting: arch,
                                   streamingMode: .pread(slotCount: 16),
                                   integrityPolicy: .resolved(directoryURL: modelURL))
        let weights = try DFlashDrafterWeights.load(directoryURL: drafterURL, device: context.device)
        try weights.checkPairing(targetFamily: model.config.family.rawValue, hiddenSize: model.config.hiddenSize,
                                 vocabSize: model.config.vocabSize, numLayers: model.config.numLayers)
        let drafter = try DFlashDrafter(weights: weights, context: context,
                                        embedding: model.embedding(), embeddingBits: model.embeddingWeightBits,
                                        head: model.lmHead(), headBits: model.lmHeadWeightBits,
                                        vocab: model.config.vocabSize)
        let (tokens, taps) = try readDump(dumpURL, layers: drafter.targetLayers, hidden: drafter.hiddenSize)
        let n = tokens.count, S = drafter.blockSize - 1
        let width = drafter.targetLayers.count * drafter.hiddenSize
        let last = min(lastAnchor ?? (n - 1 - S), n - 1 - S)
        guard max(firstAnchor, 1) <= last else { throw ReplayError("no anchors in a dump of \(n) positions") }
        print("dflash-replay: \(n) positions, anchors \(max(firstAnchor, 1))…\(last)")

        var records: [AnchorRecord] = []
        var uncommitted = 0
        var commitNanos: UInt64 = 0
        for p in max(firstAnchor, 1)...last {
            // Context through p - 1, at most a ring's worth of taps at a time.
            while uncommitted < p {
                let stop = min(p, uncommitted + 1024)
                for t in uncommitted..<stop {
                    taps.withUnsafeBufferPointer {
                        drafter.writeTaps(position: t, UnsafeBufferPointer(rebasing: $0[(t * width)..<((t + 1) * width)]))
                    }
                }
                guard let cb = context.queue.makeCommandBuffer() else { throw ReplayError("no command buffer") }
                let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                try drafter.encodeCommit(cb, range: uncommitted..<stop)
                cb.commit()
                cb.waitUntilCompleted()
                if let error = cb.error { throw error }
                commitNanos += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started
                uncommitted = stop
            }
            guard drafter.canDraft(at: p) else { throw ReplayError("context does not reach anchor \(p)") }
            guard let cb = context.queue.makeCommandBuffer() else { throw ReplayError("no command buffer") }
            try drafter.encodeDraft(cb, anchor: tokens[p], position: p)
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            let walkStart = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let draft = try drafter.readDraft(anchor: tokens[p])
            let walkMs = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - walkStart) / 1e6
            var accepted = 0
            while accepted < S, draft.tokens[accepted] == tokens[p + 1 + accepted] { accepted += 1 }
            records.append(AnchorRecord(anchor: p, drafts: draft.tokens, confidence: draft.confidence,
                                        headTop1: draft.headTop1, candidates: draft.candidates,
                                        logits: draft.candidateLogits, accepted: accepted,
                                        gpuMs: (cb.gpuEndTime - cb.gpuStartTime) * 1e3, walkMs: walkMs))
            if p == last, ProcessInfo.processInfo.environment["TINYTITAN_DFLASH_PROFILE"] == "1" {
                let parts = try drafter.profile(anchor: tokens[p], position: p)
                print("profile at anchor \(p) (GPU ms): " + parts.sorted { $0.key < $1.key }
                    .map { "\($0.key) \(String(format: "%.2f", $0.value))" }.joined(separator: ", "))
            }
            if p == traceAnchor, let traceOut {
                let rows = drafter.finalHiddenRows()
                try rows.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: traceOut)) }
            }
        }
        let report = Report(model: modelURL.path, drafter: drafterURL.path, dump: dumpURL.path,
                            positions: n, anchors: records, commitMs: Double(commitNanos) / 1e6)
        let encoder = JSONEncoder()
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        try encoder.encode(report).write(to: outURL)
        let gpu = records.map(\.gpuMs).sorted()
        let tokensPerPass = (1...S).map { k in
            Double(records.map { 1 + min($0.accepted, k) }.reduce(0, +)) / Double(records.count)
        }
        print("dflash-replay: \(records.count) anchors; draft pass GPU median "
              + String(format: "%.2f ms (p90 %.2f)", gpu[gpu.count / 2], gpu[gpu.count * 9 / 10])
              + "; commit total " + String(format: "%.0f ms", Double(commitNanos) / 1e6))
        print("tokens a pass at k = 1…\(S): " + tokensPerPass.map { String(format: "%.2f", $0) }.joined(separator: " "))
        print("wrote \(outURL.path)")
    }

    /// `pos{p}/token.txt` and `pos{p}/L{L}_attn_in.f16` for p = 0…n-1, as the
    /// reference reads them: taps flattened position-major, tap order.
    static func readDump(_ url: URL, layers: [Int], hidden: Int) throws -> ([Int32], [Float16]) {
        let names = try FileManager.default.contentsOfDirectory(atPath: url.path)
        let positions = names.compactMap { $0.hasPrefix("pos") ? Int($0.dropFirst(3)) : nil }.sorted()
        guard !positions.isEmpty, positions == Array(0..<positions.count) else {
            throw ReplayError("\(url.path): positions are not contiguous from 0")
        }
        var tokens: [Int32] = []
        var taps: [Float16] = []
        taps.reserveCapacity(positions.count * layers.count * hidden)
        for p in positions {
            let dir = url.appendingPathComponent("pos\(p)")
            let text = try String(contentsOf: dir.appendingPathComponent("token.txt"), encoding: .utf8)
            guard let token = text.split(whereSeparator: \.isWhitespace).first.flatMap({ Int32($0) }) else {
                throw ReplayError("\(dir.path)/token.txt is not a token")
            }
            tokens.append(token)
            for layer in layers {
                let data = try Data(contentsOf: dir.appendingPathComponent("L\(layer)_attn_in.f16"))
                guard data.count == hidden * 2 else { throw ReplayError("\(dir.path): L\(layer) has \(data.count) bytes") }
                data.withUnsafeBytes { taps.append(contentsOf: $0.bindMemory(to: Float16.self)) }
            }
        }
        return (tokens, taps)
    }
}
