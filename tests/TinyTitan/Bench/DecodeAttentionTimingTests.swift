import Foundation
import Metal
import Testing
@testable import TinyTitan

/// Decode (one query token) full-attention GPU time at the 35B-A3B shape with
/// an int8 KV cache, serial vs simdgroup pass 1. Runs when TINYTITAN_FLASH_BENCH=1.
@Suite struct DecodeAttentionTimingTests {
    @Test func decodeAttentionTimings() throws {
        guard ProcessInfo.processInfo.environment["TINYTITAN_FLASH_BENCH"] == "1" else { return }
        let ctx = try MetalContext()
        let cfg = ArchConfig.qwen36_35B_A3B
        let maxContext = 65536
        let cache = try KVCacheManager(device: ctx.device, config: cfg,
                                       maxContext: maxContext, precision: .int8)
        let q = ctx.device.makeBuffer(length: cfg.numHeads * cfg.fullHeadDim * 2, options: .storageModeShared)!
        let out = ctx.device.makeBuffer(length: cfg.numHeads * cfg.fullHeadDim * 2, options: .storageModeShared)!
        for seq in [1024, 5000, 20000, 40000, 65000] {
            let kView = cache.keyView(layer: 3, validTokenCount: seq)
            let vView = cache.valueView(layer: 3, validTokenCount: seq)
            var line = "DECODEBENCH seq=\(seq):"
            for mode in ["serial", "simd", "gqa"] {
                let attention = try Attention(context: ctx)
                attention.denseSimdPartial = mode != "serial"
                attention.gqaDecode = mode == "gqa"
                var best = Double.infinity
                for _ in 0..<5 {
                    let cb = ctx.queue.makeCommandBuffer()!
                    try attention.encodeFull(commandBuffer: cb, q: q,
                                             k: kView.buffer, kOffset: kView.offset,
                                             v: vView.buffer, vOffset: vView.offset,
                                             out: out, headDim: UInt32(cfg.fullHeadDim),
                                             numQHeads: UInt32(cfg.numHeads),
                                             numKVHeads: UInt32(cfg.numFullKVHeads),
                                             seqLen: UInt32(seq), kvFormat: kView)
                    cb.commit(); cb.waitUntilCompleted()
                    best = min(best, cb.gpuEndTime - cb.gpuStartTime)
                }
                line += String(format: " %@ %.3f ms", mode, best * 1000)
            }
            print(line)
        }
    }
}
