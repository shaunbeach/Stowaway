import Testing
import Metal
@testable import Stowaway
import StowawayValidationSupport

/// attention_decode_partial_simd (simdgroup-per-key pass 1) against the
/// serial pass 1 and the FP32 reference, under a sparse key selection --
/// the regime the goldens never reach (short prompts stay inside the dense
/// window, where the serial kernel still runs). Qwen3.8's full-attention
/// geometry: 24 Q heads, 2 KV heads, head_dim 256, int8 KV.
@Suite(.serialized) struct SimdPartialAttentionTests {

    private static func run(seqLen: Int, keepFraction: Double, seed: UInt64,
                            dense: Bool = false,
                            config: ArchConfig = .qwen38FlashNext,
                            gqa: Bool = false)
        throws -> (simd: [Float], serial: [Float], reference: [Float])
    {
        let headDim = config.fullHeadDim
        let numQHeads = config.numHeads
        let numKVHeads = config.numFullKVHeads
        let qCount = numQHeads * headDim
        let rowElements = numKVHeads * headDim
        let kvCount = seqLen * rowElements
        var rng = SeedTree(seed).key("simd-partial-\(seqLen)")
        let q = (0..<qCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let k = (0..<kvCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        // V biased positive so the outputs are O(0.5), not a near-zero
        // mean that makes a relative metric meaningless.
        let v = (0..<kvCount).map { _ in Float16(rng.uniform(0.0, 1.0)) }
        var keep = (0..<seqLen).map { _ in rng.uniform(0.0, 1.0) < Float(keepFraction) ? UInt8(1) : UInt8(0) }
        keep[seqLen - 1] = 1   // the query's own position is always kept

        let context = try MetalContext()
        let cache = try KVCacheManager(device: context.device, config: config,
                                       maxContext: seqLen, precision: .int8)
        // The stores start at 8,192 tokens and grow on demand; the long cases
        // fill past that directly, so grow them first. Without this the fill
        // wrote past the buffer's end and the answer depended on which test
        // had allocated what before this one.
        try cache.reserve(tokens: seqLen)
        let quantizer = try KVCacheQuantizer(context: context)
        let attention = try Attention(context: context)
        guard let qBuffer = Fp16Buffer.make(context.device, halves: q),
              let kBuffer = Fp16Buffer.make(context.device, halves: k),
              let vBuffer = Fp16Buffer.make(context.device, halves: v),
              let keepBuffer = context.device.makeBuffer(bytes: keep, length: seqLen,
                                                         options: .storageModeShared),
              let outSimd = Fp16Buffer.make(context.device, count: qCount),
              let outSerial = Fp16Buffer.make(context.device, count: qCount) else {
            throw MetalError.bufferAllocationFailed("test buffers")
        }
        let keyView = cache.keyView(layer: 3, validTokenCount: seqLen)
        let valueView = cache.valueView(layer: 3, validTokenCount: seqLen)
        guard let fill = context.queue.makeCommandBuffer() else {
            throw MetalError.commandEncoderFailed
        }
        try quantizer.encode(commandBuffer: fill, source: kBuffer,
                             sourceTokenStrideElements: rowElements,
                             destination: keyView, tokenCount: seqLen,
                             elementCount: rowElements)
        try quantizer.encode(commandBuffer: fill, source: vBuffer,
                             sourceTokenStrideElements: rowElements,
                             destination: valueView, tokenCount: seqLen,
                             elementCount: rowElements)
        fill.commit(); fill.waitUntilCompleted()

        for (useSimd, out) in [(true, outSimd), (false, outSerial)] {
            attention.simdPartialOverride = useSimd
            // Dense: no selection, so the dense switch alone picks the kernel.
            attention.denseSimdPartial = dense && useSimd
            // The "simd" arm runs the GQA pass 1 when asked; the serial arm never.
            attention.gqaDecode = gqa && useSimd
            // First pass is the correctness run; the timed pass repeats the
            // same encode so the kernel cost is visible in the test log.
            for pass in 0..<2 {
                guard let cb = context.queue.makeCommandBuffer() else {
                    throw MetalError.commandEncoderFailed
                }
                let reps = pass == 0 ? 1 : 10
                for _ in 0..<reps {
                    try attention.encodeFull(commandBuffer: cb, q: qBuffer,
                                             k: keyView.buffer, v: valueView.buffer,
                                             out: out,
                                             headDim: UInt32(headDim),
                                             numQHeads: UInt32(numQHeads),
                                             numKVHeads: UInt32(numKVHeads),
                                             seqLen: UInt32(seqLen),
                                             kvFormat: keyView,
                                             keepMask: dense ? nil : keepBuffer)
                }
                cb.commit(); cb.waitUntilCompleted()
                #expect(cb.error == nil)
                if gqa && useSimd {
                    #expect(attention.gqaDispatchCount > 0, "GQA pass 1 did not run")
                }
                if pass == 1 {
                    let us = (cb.gpuEndTime - cb.gpuStartTime) * 1_000_000 / Double(reps)
                    print("simd_partial_timing seqLen=\(seqLen) simd=\(useSimd) per_call_us=\(Int(us))")
                }
            }
        }

        // Reference over the kept keys only: masking a key out is the same as
        // its absence.
        let kept = (0..<seqLen).filter { keep[$0] == 1 }
        var kc = [Float](); var vc = [Float]()
        kc.reserveCapacity(kept.count * rowElements); vc.reserveCapacity(kept.count * rowElements)
        for p in kept {
            for e in 0..<rowElements {
                kc.append(Float(k[p * rowElements + e]))
                vc.append(Float(v[p * rowElements + e]))
            }
        }
        let reference = AttentionRef.apply(q: q.map(Float.init), k: kc, v: vc,
                                           headDim: headDim, numQHeads: numQHeads,
                                           numKVHeads: numKVHeads, seqLen: kept.count)
        return (Fp16Buffer.read(outSimd, count: qCount),
                Fp16Buffer.read(outSerial, count: qCount),
                reference)
    }

    /// Dense full attention (no selection) on the simdgroup pass 1, the
    /// decode default since the long-context speed-up: Ornith's 16/2 and
    /// Qwen3.8's 24/2 geometry, short and long contexts.
    @Test(arguments: [(1, 37), (1, 4096), (2, 700), (2, 20000)])
    func denseSimdMatchesSerialAndReference(_ c: (model: Int, seqLen: Int)) throws {
        let config: ArchConfig = c.model == 1 ? .qwen36_35B_A3B : .qwen38FlashNext
        let r = try Self.run(seqLen: c.seqLen, keepFraction: 1.0, seed: 0xDE45 + UInt64(c.seqLen),
                             dense: true, config: config)
        let simdRel = RelError.compute(actual: r.simd, reference: r.reference)
        let crossRel = RelError.compute(actual: r.simd, reference: r.serial)
        #expect(simdRel < 0.02, "dense simd vs reference rel=\(simdRel)")
        #expect(crossRel < 0.01, "dense simd vs serial rel=\(crossRel)")
    }

    /// The GQA pass 1 (one threadgroup per KV head and chunk) on Ornith's 16/2
    /// and Qwen3.8's 24/2 geometry, including chunk counts above 16.
    @Test(arguments: [(1, 37), (1, 4096), (1, 30000), (2, 700), (2, 20000)])
    func gqaDecodeMatchesSerialAndReference(_ c: (model: Int, seqLen: Int)) throws {
        let config: ArchConfig = c.model == 1 ? .qwen36_35B_A3B : .qwen38FlashNext
        let r = try Self.run(seqLen: c.seqLen, keepFraction: 1.0, seed: 0x6A45 + UInt64(c.seqLen),
                             dense: true, config: config, gqa: true)
        let rel = RelError.compute(actual: r.simd, reference: r.reference)
        let crossRel = RelError.compute(actual: r.simd, reference: r.serial)
        #expect(rel < 0.02, "gqa vs reference rel=\(rel)")
        #expect(crossRel < 0.01, "gqa vs serial rel=\(crossRel)")
    }

    /// The shared-K/V pass 1 against the one-head kernel it replaces: the same
    /// bits, on Qwen4's 16/2 and Qwen3.8's 24/2 geometry, with few, some and
    /// all keys kept and with chunks that keep none.
    @Test(arguments: [(1, 37, 0.5), (1, 2500, 0.8), (1, 4096, 0.02), (1, 40000, 0.05),
                      (1, 700, 1.0), (2, 2500, 0.8), (2, 20000, 0.1)])
    func sharedKVIsBitIdentical(_ c: (model: Int, seqLen: Int, keep: Double)) throws {
        let config: ArchConfig = c.model == 1 ? .qwen36_35B_A3B : .qwen38FlashNext
        let context = try MetalContext()
        let seqLen = c.seqLen, headDim = config.fullHeadDim
        let heads = config.numHeads, kvHeads = config.numFullKVHeads
        #expect(headDim == 256)
        let row = kvHeads * headDim, stride = row + row / 64 * 4
        var rng = SystemRandomNumberGenerator()
        let q = try #require(Fp16Buffer.make(context.device, halves: (0..<(heads * headDim)).map { _ in
            Float16(Float(Int(rng.next() & 0xFFFF) - 32768) / 16384)
        }))
        let k = try #require(context.device.makeBuffer(length: seqLen * stride, options: .storageModeShared))
        let v = try #require(context.device.makeBuffer(length: seqLen * stride, options: .storageModeShared))
        for buffer in [k, v] {
            for p in 0..<seqLen {
                let base = buffer.contents() + p * stride
                let words = base.bindMemory(to: UInt64.self, capacity: row / 8)
                for i in 0..<(row / 8) { words[i] = rng.next() }
                let affine = (base + row).bindMemory(to: Float16.self, capacity: row / 32)
                for g in 0..<(row / 64) {
                    affine[g] = Float16(Float(1 + rng.next() % 1000) / 60000)
                    affine[row / 64 + g] = Float16(-Float(rng.next() % 1000) / 500)
                }
            }
        }
        // Kept in runs of 16 like the indexer's blocks, the own position always.
        var kept = [UInt8](repeating: 0, count: seqLen)
        for block in Swift.stride(from: 0, to: seqLen, by: 16) where Double(rng.next() % 1000) < c.keep * 1000 {
            for p in block..<min(block + 16, seqLen) { kept[p] = 1 }
        }
        kept[seqLen - 1] = 1
        let keep = try #require(context.device.makeBuffer(bytes: kept, length: seqLen, options: .storageModeShared))
        let view = KVView(buffer: k, offset: 0, stride: stride, validTokenCount: seqLen,
                          precision: .int8, valueBytes: row, groupSize: 64)
        func run(_ shared: Bool) throws -> [UInt16] {
            let attention = try Attention(context: context)
            attention.simdPartialOverride = true
            attention.sharedKVDecode = shared
            let out = try #require(context.device.makeBuffer(length: heads * headDim * 2, options: .storageModeShared))
            var best = Double.infinity
            for _ in 0..<4 {
                let cb = try #require(context.queue.makeCommandBuffer())
                for _ in 0..<10 {
                    try attention.encodeFull(commandBuffer: cb, q: q, k: k, v: v, out: out,
                                             headDim: UInt32(headDim), numQHeads: UInt32(heads),
                                             numKVHeads: UInt32(kvHeads), seqLen: UInt32(seqLen),
                                             kvFormat: view, keepMask: keep)
                }
                cb.commit(); cb.waitUntilCompleted()
                #expect(cb.error == nil)
                best = min(best, (cb.gpuEndTime - cb.gpuStartTime) * 100_000)
            }
            #expect((attention.sharedKVDispatchCount > 0) == shared)
            print("shared_kv_timing heads=\(heads)/\(kvHeads) seqLen=\(seqLen) kept=\(kept.reduce(0) { $0 + Int($1) }) shared=\(shared) per_call_us=\(Int(best))")
            let bits = out.contents().bindMemory(to: UInt16.self, capacity: heads * headDim)
            return Array(UnsafeBufferPointer(start: bits, count: heads * headDim))
        }
        let one = try run(false)
        #expect(one.contains { $0 & 0x7FFF != 0 } && one.allSatisfy { $0 & 0x7C00 != 0x7C00 })
        let differing = zip(one, try run(true)).reduce(0) { $0 + ($1.0 == $1.1 ? 0 : 1) }
        #expect(differing == 0, "\(differing) of \(one.count) differ")
    }

    @Test func sparseSelectionMatchesSerialAndReference() throws {
        let r = try Self.run(seqLen: 4096, keepFraction: 0.55, seed: 0x51AD)
        let simdRel = RelError.compute(actual: r.simd, reference: r.reference)
        let serialRel = RelError.compute(actual: r.serial, reference: r.reference)
        let crossRel = RelError.compute(actual: r.simd, reference: r.serial)
        print("simd_partial_err sparse simdRel=\(simdRel) serialRel=\(serialRel) crossRel=\(crossRel) maxAbs=\(RelError.maxAbsDiff(r.simd, r.reference))")
        #expect(simdRel < 0.02, "simd vs reference rel=\(simdRel)")
        #expect(serialRel < 0.02, "serial vs reference rel=\(serialRel)")
        #expect(crossRel < 0.01, "simd vs serial rel=\(crossRel)")
    }

    @Test func denseMaskMatchesReference() throws {
        let r = try Self.run(seqLen: 700, keepFraction: 1.0, seed: 0x51AE)
        let simdRel = RelError.compute(actual: r.simd, reference: r.reference)
        let crossRel = RelError.compute(actual: r.simd, reference: r.serial)
        #expect(simdRel < 0.02, "simd vs reference rel=\(simdRel)")
        #expect(crossRel < 0.01, "simd vs serial rel=\(crossRel)")
    }

    /// Chunks with no kept key at all must not poison the merge.
    @Test func sparseWithEmptyChunks() throws {
        let r = try Self.run(seqLen: 2048, keepFraction: 0.02, seed: 0x51AF)
        let simdRel = RelError.compute(actual: r.simd, reference: r.reference)
        #expect(simdRel < 0.02, "simd vs reference rel=\(simdRel)")
        #expect(!r.simd.contains { $0.isNaN }, "NaN in simd output")
    }

    /// Phase 4.2 (`STOWAWAY_GEMMA4_FAST_SWA=1`): flag defaults off, and when
    /// enabled dispatches the barrier-free shared-KV SWA kernel across Gemma 4's
    /// SWA geometry (16 Q / 8 KV, head_dim 256, window 1024) for both linear
    /// (`ringCapacity == 0`) and wrapped compact rings (`seqLen > ringCapacity`),
    /// matching `attention_decode_gqa_swa_partial` and the FP32 reference across
    /// 8-bit, 16-bit, and K8/V4 KV layouts.
    @Test(arguments: [
        (seqLen: 64, ringCap: 0, kBits: 8, vBits: 8),
        (seqLen: 1024, ringCap: 0, kBits: 8, vBits: 8),
        (seqLen: 1700, ringCap: 1088, kBits: 8, vBits: 8),
        (seqLen: 1700, ringCap: 1088, kBits: 16, vBits: 16),
        (seqLen: 1700, ringCap: 1088, kBits: 8, vBits: 4),
    ])
    func gemma4FastSWAMatchesDefaultAndReference(
        _ c: (seqLen: Int, ringCap: Int, kBits: Int, vBits: Int)
    ) throws {
        #expect(!Attention.gemma4FastSWAFlag(environment: [:]))
        #expect(!Attention.gemma4FastSWAFlag(environment: ["STOWAWAY_GEMMA4_FAST_SWA": "0"]))
        #expect(Attention.gemma4FastSWAFlag(environment: ["STOWAWAY_GEMMA4_FAST_SWA": "1"]))

        let headDim = 256
        let numQHeads = 16
        let numKVHeads = 8
        let window = 1024
        let qCount = numQHeads * headDim
        let rowElements = numKVHeads * headDim
        let physicalRows = c.ringCap > 0 ? c.ringCap : c.seqLen
        var rng = SeedTree(0x6E44A4 ^ UInt64(c.seqLen * 31 + c.kBits * 7 + c.vBits)).key("fast-swa")
        let q = (0..<qCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let kLogical = (0..<(c.seqLen * rowElements)).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let vLogical = (0..<(c.seqLen * rowElements)).map { _ in Float16(rng.uniform(0.0, 1.0)) }

        // Materialize the physical ring buffer (wrapping logical positions mod ringCap).
        var kPhys = [Float16](repeating: 0, count: physicalRows * rowElements)
        var vPhys = [Float16](repeating: 0, count: physicalRows * rowElements)
        for p in 0..<c.seqLen {
            let phys = c.ringCap > 0 ? (p % c.ringCap) : p
            let srcBase = p * rowElements
            let dstBase = phys * rowElements
            for e in 0..<rowElements {
                kPhys[dstBase + e] = kLogical[srcBase + e]
                vPhys[dstBase + e] = vLogical[srcBase + e]
            }
        }

        let context = try MetalContext()
        let kPrec = try #require(KVCachePrecision(rawValue: c.kBits))
        let vPrec = try #require(KVCachePrecision(rawValue: c.vBits))
        let groupSize = KVCacheManager.quantizationGroupSize
        let groupsPerRow = (rowElements + groupSize - 1) / groupSize
        func makeKVView(_ halves: [Float16], precision: KVCachePrecision) throws -> KVView {
            let srcBuf = try #require(Fp16Buffer.make(context.device, halves: halves))
            if precision == .fp16 {
                return KVView(buffer: srcBuf, offset: 0, stride: rowElements * 2,
                              validTokenCount: c.seqLen, precision: .fp16,
                              valueBytes: rowElements * 2, groupSize: groupSize)
            }
            let valBytes = precision == .int8 ? rowElements : (rowElements / 2)
            let stride = valBytes + groupsPerRow * 4
            let dstBuf = try #require(context.device.makeBuffer(
                length: physicalRows * stride, options: .storageModeShared))
            let view = KVView(buffer: dstBuf, offset: 0, stride: stride,
                              validTokenCount: c.seqLen, precision: precision,
                              valueBytes: valBytes, groupSize: groupSize)
            let quantizer = try KVCacheQuantizer(context: context)
            let cb = try #require(context.queue.makeCommandBuffer())
            try quantizer.encode(commandBuffer: cb, source: srcBuf,
                                 sourceTokenStrideElements: rowElements,
                                 destination: view, tokenCount: physicalRows,
                                 elementCount: rowElements)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.error == nil)
            return view
        }

        let qBuf = try #require(Fp16Buffer.make(context.device, halves: q))
        let kView = try makeKVView(kPhys, precision: kPrec)
        let vView = try makeKVView(vPhys, precision: vPrec)
        let outDefault = try #require(Fp16Buffer.make(context.device, count: qCount))
        let outFast = try #require(Fp16Buffer.make(context.device, count: qCount))

        let attnDefault = try Attention(context: context)
        attnDefault.gemma4FastSWAOverride = false
        let attnFast = try Attention(context: context)
        attnFast.gemma4FastSWAOverride = true

        for (attn, out, expectFast) in [(attnDefault, outDefault, false), (attnFast, outFast, true)] {
            let cb = try #require(context.queue.makeCommandBuffer())
            try attn.encodeSWA(commandBuffer: cb, q: qBuf,
                               k: kView.buffer, v: vView.buffer, out: out,
                               headDim: UInt32(headDim),
                               numQHeads: UInt32(numQHeads),
                               numKVHeads: UInt32(numKVHeads),
                               seqLen: UInt32(c.seqLen),
                               window: UInt32(window),
                               ringCapacity: UInt32(c.ringCap),
                               kvFormat: kView, vFormat: vView)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.error == nil)
            #expect((attn.fastSWADispatchCount > 0) == expectFast)
        }

        let gotDefault = Fp16Buffer.read(outDefault, count: qCount)
        let gotFast = Fp16Buffer.read(outFast, count: qCount)
        let crossRel = RelError.compute(actual: gotFast, reference: gotDefault)
        let maxAbs = RelError.maxAbsDiff(gotFast, gotDefault)
        #expect(crossRel < 2e-3, "fastSWA vs default crossRel=\(crossRel) maxAbs=\(maxAbs)")
        #expect(!gotFast.contains { $0.isNaN })

        // Compare against FP32 CPU reference over the active sliding window.
        let kvStart = max(0, c.seqLen - window)
        let winLen = c.seqLen - kvStart
        var kWin = [Float](); var vWin = [Float]()
        kWin.reserveCapacity(winLen * rowElements); vWin.reserveCapacity(winLen * rowElements)
        for p in kvStart..<c.seqLen {
            let base = p * rowElements
            for e in 0..<rowElements {
                kWin.append(Float(kLogical[base + e]))
                vWin.append(Float(vLogical[base + e]))
            }
        }
        let ref = AttentionRef.apply(q: q.map(Float.init), k: kWin, v: vWin,
                                     headDim: headDim, numQHeads: numQHeads,
                                     numKVHeads: numKVHeads, seqLen: winLen)
        let refRel = RelError.compute(actual: gotFast, reference: ref)
        #expect(refRel < (c.vBits == 4 ? 0.05 : 0.02), "fastSWA vs ref rel=\(refRel)")
    }
}
