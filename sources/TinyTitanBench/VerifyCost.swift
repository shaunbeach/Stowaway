import Foundation
import Metal
import TinyTitan

/// `verify-cost`: the GPU cost of reading a token's resident 8-bit weights for
/// N rows at once, against the decode kernel for one (docs/studies/qwen4-dflash.md,
/// "Cost model": the f(N) in `resident x f(N)`).
///
///   TinyTitanBench verify-cost --model <install> [--rounds 12] [--rows-per-simdgroup 1|2|4] [--split 2|4]
///       [--out <file.json>]
///
/// Every 8-bit affine matrix one decode token reads, in layer order, from the
/// install's own resident buffer: the hyper-connection read gates, the GDN
/// and QSA projections, the router, the shared expert and the LM head. One
/// command buffer a configuration, one serial encoder, as decode runs them:
/// `dequant_int8_gemv_vec` (decode's kernel) once, then `verify_int8_gemv_t<N>`
/// for N = 1…8. Configurations are interleaved within each round and the
/// median GPU time a configuration is reported, in total and by group.
///
/// Before timing, every row of every N is compared with the decode kernel on
/// that row's input: the verify kernel must be bit-identical, or the run fails.
/// No expert is read and no layer runs, so no SSD I/O is involved.
enum VerifyCost {
    static func runCommand(_ arguments: [String]) throws -> Bool {
        guard arguments.count > 1, arguments[1] == "verify-cost" else { return false }
        var options: [String: String] = [:]
        var i = 2
        while i + 1 < arguments.count {
            options[arguments[i]] = arguments[i + 1]
            i += 2
        }
        guard let model = options["--model"] else {
            throw CostError("usage: verify-cost --model <dir> [--rounds N] [--out <json>]")
        }
        try run(modelURL: URL(fileURLWithPath: model),
                rounds: options["--rounds"].flatMap(Int.init) ?? 12,
                rowsPerSimdgroup: options["--rows-per-simdgroup"].flatMap(Int.init) ?? 2,
                split: options["--split"].flatMap(Int.init) ?? 1,
                outPath: options["--out"])
        return true
    }

    struct CostError: Error, CustomStringConvertible {
        let description: String
        init(_ text: String) { description = text }
    }

    /// One 8-bit matrix as the kernels take it.
    struct Matrix {
        let name: String
        let group: String
        let view: TensorView
        let rows: Int
        let cols: Int
    }

    /// The rows and columns of an 8-bit affine view, or nil for any other
    /// storage (bf16 gates, 4-bit tensors).
    static func matrix(_ name: String, group: String, _ view: TensorView?) -> Matrix? {
        guard let view, view.dtype == 0 else { return nil }
        let rows = Int(view.shape.0)
        guard rows > 0, view.scaleLength > 0 else { return nil }
        let cols = Int(view.scaleLength) / 2 / rows * 64
        guard cols > 0, Int(view.length) == rows * cols, cols % 64 == 0 else { return nil }
        return Matrix(name: name, group: group, view: view, rows: rows, cols: cols)
    }

    /// The matrices of one decode token, in the order decode reads them.
    static func tokenMatrices(_ model: Model) -> [Matrix] {
        let cfg = model.config
        var out: [Matrix] = []
        func add(_ name: String, _ group: String, _ view: TensorView?) {
            if let m = matrix(name, group: group, view) { out.append(m) }
        }
        for L in 0..<cfg.numLayers {
            add("L\(L).hc_attn.down", "hyper-connection", try? model.hcAttnMixDown(layer: L))
            add("L\(L).hc_attn.up", "hyper-connection", try? model.hcAttnMixUp(layer: L))
            if cfg.fullAttentionLayerMask[L] == 1 {
                add("L\(L).indexer.q", "qsa", try? model.indexerQProj(layer: L))
                add("L\(L).indexer.k", "qsa", try? model.indexerKProj(layer: L))
                add("L\(L).q", "qsa", try? model.qProj(layer: L))
                add("L\(L).k", "qsa", try? model.kProj(layer: L))
                add("L\(L).v", "qsa", try? model.vProj(layer: L))
                add("L\(L).o", "qsa", try? model.oProj(layer: L))
            } else {
                add("L\(L).gdn.qkv", "gdn", try? model.linearInProjQKV(layer: L))
                add("L\(L).gdn.z", "gdn", try? model.linearInProjZ(layer: L))
                add("L\(L).gdn.a", "gdn", try? model.linearInProjA(layer: L))
                add("L\(L).gdn.b", "gdn", try? model.linearInProjB(layer: L))
                add("L\(L).gdn.out", "gdn", try? model.linearOutProj(layer: L))
            }
            add("L\(L).ple.key", "other", try? model.pleKeyProj(layer: L))
            add("L\(L).ple.value", "other", try? model.pleValueProj(layer: L))
            add("L\(L).hc_mlp.down", "hyper-connection", try? model.hcMlpMixDown(layer: L))
            add("L\(L).hc_mlp.up", "hyper-connection", try? model.hcMlpMixUp(layer: L))
            add("L\(L).router", "router", try? model.router(layer: L))
            add("L\(L).shared.gate", "shared expert", try? model.sharedExpertGate(layer: L))
            add("L\(L).shared.up", "shared expert", try? model.sharedExpertUp(layer: L))
            add("L\(L).shared.down", "shared expert", try? model.sharedExpertDown(layer: L))
            add("L\(L).shared.scalar", "shared expert", try? model.sharedExpertScalarGate(layer: L))
        }
        add("lm_head", "lm head", try? model.lmHead())
        return out
    }

    final class Kernels {
        let decode: MTLComputePipelineState
        let verify: [MTLComputePipelineState]
        /// Output rows a simdgroup in the verify kernel.
        let rowsPerSimdgroup: Int
        /// Simdgroups sharing a weight row (`verify_int8_gemv_split_*`), 1 for the others.
        let split: Int
        init(context: MetalContext, rowsPerSimdgroup r: Int, split: Int) throws {
            decode = try context.pipeline("dequant_int8_gemv_vec")
            rowsPerSimdgroup = r
            let library = try MetalContext.moduleLibrary(device: context.device, module: "verify")
            func make(_ name: String) throws -> MTLComputePipelineState {
                guard let f = library.makeFunction(name: name) else { throw CostError("verify.metal has no \(name)") }
                return try context.device.makeComputePipelineState(function: f)
            }
            self.split = split
            if split > 1 {
                // Index n - 1 serves n input rows: ceil(n / split) a simdgroup.
                verify = try (1...8).map { n in try make("verify_int8_gemv_split_t\((n + split - 1) / split)_r\(r)_s\(split)") }
            } else {
                verify = try (1...8).map { try make("verify_int8_gemv_t\($0)_r\(r)") }
            }
        }
    }

    struct Buffers {
        let x: MTLBuffer, y: MTLBuffer, yRef: MTLBuffer
        let xStride: Int, yStride: Int
    }

    /// The decode kernel on input row `t` (nil) or the verify kernel over
    /// rows 0..<n, into `y` at row stride `yStride`.
    static func encode(_ enc: MTLComputeCommandEncoder, _ m: Matrix, kernels: Kernels, buffers b: Buffers,
                       rows n: Int?, inputRow t: Int = 0, into y: MTLBuffer) {
        let v = m.view
        enc.setBuffer(v.buffer, offset: Int(v.offset), index: 0)
        enc.setBuffer(v.buffer, offset: Int(v.scaleOffset), index: 1)
        enc.setBuffer(v.buffer, offset: Int(v.biasOffset), index: 2)
        var M = UInt32(m.rows), N = UInt32(m.cols)
        if let n {
            enc.setComputePipelineState(kernels.verify[n - 1])
            enc.setBuffer(b.x, offset: 0, index: 3)
            enc.setBuffer(y, offset: 0, index: 4)
            var xs = UInt32(b.xStride), ys = UInt32(b.yStride), total = UInt32(n)
            enc.setBytes(&xs, length: 4, index: 7)
            enc.setBytes(&ys, length: 4, index: 8)
            if kernels.split > 1 { enc.setBytes(&total, length: 4, index: 9) }
        } else {
            enc.setComputePipelineState(kernels.decode)
            enc.setBuffer(b.x, offset: t * b.xStride * 2, index: 3)
            enc.setBuffer(y, offset: t * b.yStride * 2, index: 4)
        }
        enc.setBytes(&M, length: 4, index: 5)
        enc.setBytes(&N, length: 4, index: 6)
        let perGroup = n == nil ? 8 : 8 / kernels.split * kernels.rowsPerSimdgroup
        enc.dispatchThreadgroups(MTLSize(width: (m.rows + perGroup - 1) / perGroup, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Every row of the verify kernel at every N against the decode kernel.
    static func checkIdentity(_ matrices: [Matrix], context: MetalContext, kernels: Kernels,
                              buffers b: Buffers) throws -> Int {
        var compared = 0
        for m in matrices {
            guard let cb = context.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
                throw CostError("no command buffer")
            }
            for t in 0..<8 { encode(enc, m, kernels: kernels, buffers: b, rows: nil, inputRow: t, into: b.yRef) }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            let ref = b.yRef.contents().assumingMemoryBound(to: UInt16.self)
            for n in 1...8 {
                guard let cb2 = context.queue.makeCommandBuffer(), let enc2 = cb2.makeComputeCommandEncoder() else {
                    throw CostError("no command buffer")
                }
                encode(enc2, m, kernels: kernels, buffers: b, rows: n, into: b.y)
                enc2.endEncoding()
                cb2.commit()
                cb2.waitUntilCompleted()
                if let error = cb2.error { throw CostError("\(m.name) N=\(n): \(error)") }
                let out = b.y.contents().assumingMemoryBound(to: UInt16.self)
                for t in 0..<n {
                    for r in 0..<m.rows where out[t * b.yStride + r] != ref[t * b.yStride + r] {
                        throw CostError("\(m.name) N=\(n) row \(t) output \(r) differs from the decode kernel")
                    }
                }
                compared += n * m.rows
            }
        }
        return compared
    }

    /// GPU milliseconds of one command buffer running `matrices` at `rows`
    /// (nil: the decode kernel, input row 0).
    static func time(_ matrices: [Matrix], rows: Int?, context: MetalContext, kernels: Kernels,
                     buffers b: Buffers) throws -> Double {
        guard let cb = context.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw CostError("no command buffer")
        }
        for m in matrices { encode(enc, m, kernels: kernels, buffers: b, rows: rows, into: b.y) }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw CostError("timing run: \(error)") }
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000
    }

    struct Report: Codable {
        let model: String
        let matrices: Int
        let megabytes: Double
        let rounds: Int
        let rowsPerSimdgroup: Int
        let split: Int
        let rowsComparedBitIdentical: Int
        /// "decode" then "1"…"8"; per group and "total"; median GPU ms.
        let medianMs: [String: [String: Double]]
        let allMs: [String: [Double]]
    }

    /// lint:allow-long one benchmark: load, build buffers, check, time, report.
    static func run(modelURL: URL, rounds: Int, rowsPerSimdgroup: Int, split: Int, outPath: String?) throws {
        let identity = try ManifestReader.peekIdentity(directoryURL: modelURL)
        let arch = try ArchConfig.resolved(forFamily: identity.family, directoryURL: modelURL)
        let context = try MetalContext()
        let model = try Model.load(directoryURL: modelURL, device: context.device, expecting: arch,
                                   streamingMode: .pread(slotCount: 16),
                                   integrityPolicy: .resolved(directoryURL: modelURL))
        let matrices = tokenMatrices(model)
        guard !matrices.isEmpty else { throw CostError("no 8-bit resident matrices found") }
        let maxCols = matrices.map(\.cols).max()!, maxRows = matrices.map(\.rows).max()!
        let xStride = (maxCols + 3) / 4 * 4, yStride = (maxRows + 3) / 4 * 4
        guard let x = context.device.makeBuffer(length: 8 * xStride * 2, options: .storageModeShared),
              let y = context.device.makeBuffer(length: 8 * yStride * 2, options: .storageModeShared),
              let yRef = context.device.makeBuffer(length: 8 * yStride * 2, options: .storageModeShared) else {
            throw CostError("buffer allocation failed")
        }
        var state: UInt64 = 0x5EED
        let xp = x.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<(8 * xStride) {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            xp[i] = Float16(Float(Int64(state >> 40) - (1 << 23)) / Float(1 << 23))
        }
        let buffers = Buffers(x: x, y: y, yRef: yRef, xStride: xStride, yStride: yStride)
        let kernels = try Kernels(context: context, rowsPerSimdgroup: rowsPerSimdgroup, split: split)
        let bytes = matrices.reduce(0) { $0 + Double($1.view.length + $1.view.scaleLength + $1.view.biasLength) }
        var groups: [String] = []
        for m in matrices where !groups.contains(m.group) { groups.append(m.group) }
        print("[verify-cost] \(matrices.count) matrices, \(String(format: "%.1f", bytes / 1e6)) MB a token; "
              + "groups: " + groups.map { g in
                  let mb = matrices.filter { $0.group == g }
                      .reduce(0) { $0 + Double($1.view.length + $1.view.scaleLength + $1.view.biasLength) } / 1e6
                  return "\(g) \(String(format: "%.0f", mb)) MB"
              }.joined(separator: ", "))

        let compared = try checkIdentity(matrices, context: context, kernels: kernels, buffers: buffers)
        print("[verify-cost] bit-identical to dequant_int8_gemv_vec: \(compared) outputs over N = 1…8")

        let configs: [Int?] = [nil] + (1...8).map { Optional($0) }
        func key(_ c: Int?) -> String { c.map(String.init) ?? "decode" }
        var samples: [String: [String: [Double]]] = [:]
        let sets: [(String, [Matrix])] = [("total", matrices)] + groups.map { g in (g, matrices.filter { $0.group == g }) }
        for round in -2..<rounds {
            // Rotate the order each round so no configuration always follows another.
            let shift = (round + 2) % configs.count
            let order = Array(configs[shift...] + configs[..<shift])
            for c in order {
                for (name, set) in sets {
                    let ms = try time(set, rows: c, context: context, kernels: kernels, buffers: buffers)
                    if round >= 0 { samples[key(c), default: [:]][name, default: []].append(ms) }
                }
            }
        }
        func median(_ v: [Double]) -> Double {
            let s = v.sorted()
            return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
        }
        var medians: [String: [String: Double]] = [:]
        for (c, bySet) in samples { medians[c] = bySet.mapValues(median) }
        let base = medians["decode"]!
        print(String(format: "[verify-cost] decode kernel, 1 row: %.2f ms GPU a token; verify kernel %d rows a simdgroup%@",
                     base["total"]!, rowsPerSimdgroup, split > 1 ? ", inputs split over \(split) simdgroups" : ""))
        let header = ["rows", "total ms", "x decode"] + groups
        print("  " + header.joined(separator: " | "))
        for n in 1...8 {
            let m = medians[String(n)]!
            var cells = ["\(n)", String(format: "%.2f", m["total"]!), String(format: "%.3f", m["total"]! / base["total"]!)]
            cells += groups.map { String(format: "%.3f", m[$0]! / base[$0]!) }
            print("  " + cells.joined(separator: " | "))
        }
        if let outPath {
            var all: [String: [Double]] = [:]
            for (c, bySet) in samples { all[c] = bySet["total"] }
            let report = Report(model: modelURL.path, matrices: matrices.count, megabytes: bytes / 1e6,
                                rounds: rounds, rowsPerSimdgroup: rowsPerSimdgroup, split: split, rowsComparedBitIdentical: compared, medianMs: medians, allMs: all)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(report).write(to: URL(fileURLWithPath: outPath))
        }
    }
}
