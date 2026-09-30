import Foundation
import Metal
import Testing
@testable import TinyTitan

/// GPU time of the per-layer prefill kernels at the 35B-A3B shapes and a
/// 4096-token chunk. Timing only; runs when TINYTITAN_FLASH_BENCH=1.
@Suite struct PrefillLayerKernelTimingTests {
    @Test func prefillLayerKernelTimings() throws {
        guard ProcessInfo.processInfo.environment["TINYTITAN_FLASH_BENCH"] == "1" else { return }
        let ctx = try MetalContext()
        let cfg = ArchConfig.qwen36_35B_A3B
        let la = cfg.linearAttention
        let t = 4096
        let D = cfg.hiddenSize
        func buf(_ bytes: Int) -> MTLBuffer {
            let b = ctx.device.makeBuffer(length: max(bytes, 16), options: .storageModeShared)!
            let p = b.contents().bindMemory(to: UInt16.self, capacity: b.length / 2)
            // Small positive halves/bf16-ish patterns; values only need to be finite.
            for i in 0..<(b.length / 2) { p[i] = 0x2E00 &+ UInt16(i % 64) }
            return b
        }
        func time(_ label: String, _ encode: (MTLCommandBuffer) throws -> Void) throws {
            var best = Double.infinity
            for _ in 0..<3 {
                let cb = ctx.queue.makeCommandBuffer()!
                try encode(cb)
                cb.commit(); cb.waitUntilCompleted()
                if let e = cb.error { throw e }
                best = min(best, cb.gpuEndTime - cb.gpuStartTime)
            }
            print(String(format: "LAYERBENCH %-28@ %8.2f ms", label as NSString, best * 1000))
        }
        print("LAYERBENCH config D=\(D) experts=\(cfg.numExperts) qkv=\(la.qkvDim) vheads=\(la.numVHeads) kheads=\(la.numKHeads) kdim=\(la.keyHeadDim) vdim=\(la.valueHeadDim) conv=\(la.convKernelSize)")

        let router = try PrefillRouter(context: ctx, weightBits: 8)
        let rW = buf(cfg.numExperts * D), rS = buf(cfg.numExperts * D / 64 * 2)
        let hidden = buf(t * D * 2), eff = buf(D * 2), per = buf(cfg.numExperts * 2)
        let idx = buf(t * cfg.topKExperts * 4), wts = buf(t * cfg.topKExperts * 2)
        try time("router t=4096") { cb in
            try router.encodeBlock(commandBuffer: cb, weights: rW, scales: rS, biases: rS,
                                   hidden: hidden, effectiveScale: eff, perExpertScale: per,
                                   outIndices: idx, outWeights: wts, queryCount: UInt32(t),
                                   numExperts: UInt32(cfg.numExperts), d: UInt32(D),
                                   topK: UInt32(cfg.topKExperts), hiddenStrideElements: UInt32(D))
        }

        let gdn = try GDN(context: ctx, config: la)
        let qkv = buf(t * la.qkvDim * 2), convOut = buf(t * la.qkvDim * 2)
        let tail = buf(la.convKernelSize * la.qkvDim * 2), convW = buf(la.qkvDim * la.convKernelSize * 2)
        try time("gdn conv prefill") { cb in
            try gdn.encodeConvPrefill(commandBuffer: cb, tail: tail, qkvRows: qkv,
                                      convWeight: convW, convWeightOffset: 0, out: convOut, rows: t)
        }
        try time("gdn qk norm") { cb in
            try gdn.encodeQKNorm(commandBuffer: cb, convOut: convOut, rows: t)
        }
        let a = buf(t * la.numVHeads * 2), b = buf(t * la.numVHeads * 2)
        let aLog = buf(la.numVHeads * 4), dt = buf(la.numVHeads * 4)
        let state = ctx.device.makeBuffer(length: la.numVHeads * la.keyHeadDim * la.valueHeadDim * 4,
                                          options: .storageModePrivate)!
        let y = buf(t * la.valueDim * 2), z = buf(t * la.valueDim * 2), out = buf(t * la.valueDim * 2)
        try time("gdn delta step prefill") { cb in
            try gdn.encodeDeltaStepPrefill(commandBuffer: cb, convOut: convOut, aProj: a, bProj: b,
                                           aLog: aLog, aLogOffset: 0, dtBias: dt, dtBiasOffset: 0,
                                           state: state, y: y, rows: t)
        }
        let normW = buf(la.valueHeadDim * 4)
        try time("gdn gated norm") { cb in
            try gdn.encodeGatedNorm(commandBuffer: cb, y: y, z: z, weight: normW, weightOffset: 0,
                                    out: out, rows: t)
        }

        let mpp = MPPPrefillInt4QMM(context: ctx, weightBits: 4)
        for (label, n, k) in [("mpp qkv 8192x2048", la.qkvDim, D), ("mpp z 4096x2048", la.valueDim, D),
                              ("mpp ab 32x2048", la.numVHeads, D), ("mpp out 2048x4096", D, la.valueDim)] {
            let w = buf(n * k / 2), s = buf(n * k / 64 * 2), x = buf(t * k * 2), o = buf(t * n * 2)
            try time(label) { cb in
                _ = try mpp.encode(commandBuffer: cb, weights: w, scales: s, biases: s, x: x, y: o,
                                   m: t, n: n, k: k, required: true)
            }
        }
    }

    /// Gemma 4 26B-A4B at a 4096-token chunk that starts at 8192: the two
    /// attention shapes (sliding 256/16/8 over a 1024 window, full 512/16/2
    /// over 12,288 keys) and every projection a layer runs.
    @Test func gemmaPrefillLayerKernelTimings() throws {
        guard ProcessInfo.processInfo.environment["TINYTITAN_FLASH_BENCH"] == "1" else { return }
        let ctx = try MetalContext()
        let t = 4096, start = 8192, D = 2816
        func buf(_ bytes: Int) -> MTLBuffer {
            let b = ctx.device.makeBuffer(length: max(bytes, 16), options: .storageModeShared)!
            let p = b.contents().bindMemory(to: UInt16.self, capacity: b.length / 2)
            for i in 0..<(b.length / 2) { p[i] = 0x2E00 &+ UInt16(i % 64) }
            return b
        }
        func time(_ label: String, _ encode: (MTLCommandBuffer) throws -> Void) throws {
            var best = Double.infinity
            for _ in 0..<3 {
                let cb = ctx.queue.makeCommandBuffer()!
                try encode(cb)
                cb.commit(); cb.waitUntilCompleted()
                if let e = cb.error { throw e }
                best = min(best, cb.gpuEndTime - cb.gpuStartTime)
            }
            print(String(format: "GEMMABENCH %-30@ %8.2f ms", label as NSString, best * 1000))
        }
        let attention = try PrefillAttention(context: ctx)
        for (label, hd, qh, kvh, window) in [("attn swa 256/16/8 w1024", 256, 16, 8, 1024),
                                             ("attn full 512/16/2", 512, 16, 2, 0)] {
            let keys = start + t
            let q = buf(t * qh * hd * 2), k = buf(keys * kvh * hd * 2), v = buf(keys * kvh * hd * 2)
            let o = buf(t * qh * hd * 2)
            let params = PrefillAttentionParams(
                startPosition: UInt32(start), queryCount: UInt32(t), headDim: UInt32(hd),
                numQHeads: UInt32(qh), numKVHeads: UInt32(kvh), kvValidCount: UInt32(keys),
                slidingWindow: UInt32(window), kvTokenStrideElements: UInt32(kvh * hd),
                qTokenStrideElements: UInt32(qh * hd), oTokenStrideElements: UInt32(qh * hd),
                scale: 1)
            for flash in [true, false] {
                attention.flashAttentionEnabled = flash
                try time("\(label) \(flash ? "flash" : "tiled")") { cb in
                    try attention.encodeCausal(commandBuffer: cb, q: q, qOffset: 0, k: k, kOffset: 0,
                                               v: v, vOffset: 0, out: o, outOffset: 0,
                                               params: params, kvRingCapacity: 0,
                                               path: .causalTiled)
                }
            }
        }
        let mpp = MPPPrefillInt4QMM(context: ctx, weightBits: 4)
        for (label, n, k) in [("q swa 4096x2816", 4096, D), ("k/v swa 2048x2816", 2048, D),
                              ("o swa 2816x4096", D, 4096), ("q full 8192x2816", 8192, D),
                              ("k full 1024x2816", 1024, D), ("o full 2816x8192", D, 8192),
                              ("mlp gate/up 2112x2816", 2112, D), ("mlp down 2816x2112", D, 2112)] {
            let w = buf(n * k / 2), sc = buf(n * k / 64 * 2), x = buf(t * k * 2), o = buf(t * n * 2)
            try time("mpp \(label)") { cb in
                _ = try mpp.encode(commandBuffer: cb, weights: w, scales: sc, biases: sc, x: x, y: o,
                                   m: t, n: n, k: k, required: true)
            }
        }
    }
}
