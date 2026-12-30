import Testing
import Metal
@testable import Stowaway
import StowawayValidationSupport

@Suite struct KVCacheQuantizedAttentionTests {
    @Test(arguments: [KVCachePrecision.int8, .int4])
    func quantizedDecodeAttentionTracksFP16Reference(_ precision: KVCachePrecision) throws {
        let config = ArchConfig.qwen36_35B_A3B
        let headDim = config.fullHeadDim
        let numQHeads = config.numHeads
        let numKVHeads = config.numFullKVHeads
        let seqLen = 8
        let qCount = numQHeads * headDim
        let rowElements = numKVHeads * headDim
        let kvCount = seqLen * rowElements
        var rng = SeedTree(0x4B56).key("kv-cache-\(precision.rawValue)")
        let q = (0..<qCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let k = (0..<kvCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let v = (0..<kvCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }

        let context = try MetalContext()
        let cache = try KVCacheManager(device: context.device,
                                       config: config,
                                       maxContext: seqLen,
                                       precision: precision)
        let quantizer = try KVCacheQuantizer(context: context)
        let attention = try Attention(context: context)
        guard let qBuffer = Fp16Buffer.make(context.device, halves: q),
              let kBuffer = Fp16Buffer.make(context.device, halves: k),
              let vBuffer = Fp16Buffer.make(context.device, halves: v),
              let output = Fp16Buffer.make(context.device, count: qCount),
              let commandBuffer = context.queue.makeCommandBuffer() else {
            Issue.record("buffer allocation failed")
            return
        }
        let keyView = cache.keyView(layer: 3, validTokenCount: seqLen)
        let valueView = cache.valueView(layer: 3, validTokenCount: seqLen)
        try quantizer.encode(commandBuffer: commandBuffer,
                             source: kBuffer,
                             sourceTokenStrideElements: rowElements,
                             destination: keyView,
                             tokenCount: seqLen,
                             elementCount: rowElements)
        try quantizer.encode(commandBuffer: commandBuffer,
                             source: vBuffer,
                             sourceTokenStrideElements: rowElements,
                             destination: valueView,
                             tokenCount: seqLen,
                             elementCount: rowElements)
        try attention.encodeFull(commandBuffer: commandBuffer,
                                 q: qBuffer,
                                 k: keyView.buffer,
                                 v: valueView.buffer,
                                 out: output,
                                 headDim: UInt32(headDim),
                                 numQHeads: UInt32(numQHeads),
                                 numKVHeads: UInt32(numKVHeads),
                                 seqLen: UInt32(seqLen),
                                 kvFormat: keyView)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        #expect(commandBuffer.error == nil)

        let reference = AttentionRef.apply(
            q: q.map(Float.init), k: k.map(Float.init), v: v.map(Float.init),
            headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads,
            seqLen: seqLen)
        let actual = Fp16Buffer.read(output, count: qCount)
        let relativeError = RelError.compute(actual: actual, reference: reference)
        let tolerance: Float = precision == .int8 ? 0.02 : 0.20
        #expect(relativeError < tolerance,
                "\(precision.label) KV attention rel=\(relativeError)")
    }

    @Test func rowLayoutMatchesExpectedMemoryReduction() throws {
        let context = try MetalContext()
        let config = ArchConfig.qwen36_35B_A3B
        let fp16 = try KVCacheManager(device: context.device, config: config,
                                      maxContext: 1, precision: .fp16)
        let int8 = try KVCacheManager(device: context.device, config: config,
                                      maxContext: 1, precision: .int8)
        let int4 = try KVCacheManager(device: context.device, config: config,
                                      maxContext: 1, precision: .int4)
        #expect(fp16.stride(layer: 3) == 1_024)
        #expect(int8.stride(layer: 3) == 544)
        #expect(int4.stride(layer: 3) == 288)
    }

    @Test(arguments: [KVCachePrecision.int8, .int4])
    func quantizedChunkedPrefillTracksFP16Kernel(_ precision: KVCachePrecision) throws {
        let config = ArchConfig.qwen36_35B_A3B
        let headDim = config.fullHeadDim
        let numQHeads = config.numHeads
        let numKVHeads = config.numFullKVHeads
        let queryCount = 4
        let startPosition = 4
        let sequenceLength = startPosition + queryCount
        let qRow = numQHeads * headDim
        let kvRow = numKVHeads * headDim
        var rng = SeedTree(0x5052).key("prefill-kv-\(precision.rawValue)")
        let q = (0..<(queryCount * qRow)).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let k = (0..<(sequenceLength * kvRow)).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let v = (0..<(sequenceLength * kvRow)).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let context = try MetalContext()
        let cache = try KVCacheManager(device: context.device, config: config,
                                       maxContext: sequenceLength, precision: precision)
        let quantizer = try KVCacheQuantizer(context: context)
        let attention = try PrefillAttention(context: context)
        guard let qBuffer = Fp16Buffer.make(context.device, halves: q),
              let kBuffer = Fp16Buffer.make(context.device, halves: k),
              let vBuffer = Fp16Buffer.make(context.device, halves: v),
              let fp16Output = Fp16Buffer.make(context.device, count: queryCount * qRow),
              let quantizedOutput = Fp16Buffer.make(context.device, count: queryCount * qRow),
              let commandBuffer = context.queue.makeCommandBuffer() else {
            Issue.record("buffer allocation failed")
            return
        }
        let keyView = cache.keyView(layer: 3, validTokenCount: sequenceLength)
        let valueView = cache.valueView(layer: 3, validTokenCount: sequenceLength)
        try quantizer.encode(commandBuffer: commandBuffer, source: kBuffer,
                             sourceTokenStrideElements: kvRow,
                             destination: keyView, tokenCount: sequenceLength,
                             elementCount: kvRow)
        try quantizer.encode(commandBuffer: commandBuffer, source: vBuffer,
                             sourceTokenStrideElements: kvRow,
                             destination: valueView, tokenCount: sequenceLength,
                             elementCount: kvRow)
        let baseParams = PrefillAttentionParams(
            startPosition: UInt32(startPosition), queryCount: UInt32(queryCount),
            headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads), kvValidCount: UInt32(sequenceLength),
            slidingWindow: 0, kvTokenStrideElements: UInt32(kvRow),
            qTokenStrideElements: UInt32(qRow), oTokenStrideElements: UInt32(qRow),
            scale: Attention.defaultScale(headDim: UInt32(headDim)))
        try attention.encodeCausal(commandBuffer: commandBuffer, q: qBuffer,
                                   k: kBuffer, v: vBuffer, out: fp16Output,
                                   params: baseParams, path: .causalTiled)
        var quantizedParams = baseParams
        quantizedParams.kvBits = UInt32(precision.rawValue)
        quantizedParams.kvTokenStrideBytes = UInt32(keyView.stride)
        quantizedParams.kvValueBytes = UInt32(keyView.valueBytes)
        quantizedParams.kvGroupSize = UInt32(keyView.groupSize)
        try attention.encodeCausal(commandBuffer: commandBuffer, q: qBuffer,
                                   k: keyView.buffer, v: valueView.buffer,
                                   out: quantizedOutput, params: quantizedParams,
                                   path: .causalTiled)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        #expect(commandBuffer.error == nil)
        let fp16 = Fp16Buffer.read(fp16Output, count: queryCount * qRow)
        let quantized = Fp16Buffer.read(quantizedOutput, count: queryCount * qRow)
        let relativeError = RelError.compute(actual: quantized, reference: fp16)
        let tolerance: Float = precision == .int8 ? 0.025 : 0.20
        #expect(relativeError < tolerance,
                "\(precision.label) prefill KV rel=\(relativeError)")
    }

    /// Asymmetric K8/V4 decode attention across all pass-1 paths (serial,
    /// simdgroup, GQA, and sparse shared-KV) tracks FP32 reference accurately,
    /// and shared-KV sparse K8/V4 is bit-identical to simd K8/V4.
    @Test func asymmetricK8V4DecodeAttentionCoversAllKernels() throws {
        let config = ArchConfig.qwen36_35B_A3B
        let headDim = config.fullHeadDim
        let numQHeads = config.numHeads
        let numKVHeads = config.numFullKVHeads
        let seqLen = 64
        let qCount = numQHeads * headDim
        let rowElements = numKVHeads * headDim
        let kvCount = seqLen * rowElements
        var rng = SeedTree(0x4B38).key("k8v4-decode")
        let q = (0..<qCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let k = (0..<kvCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let v = (0..<kvCount).map { _ in Float16(rng.uniform(0.0, 1.0)) }
        var keep = (0..<seqLen).map { i in (i % 3 != 0 || i == seqLen - 1) ? UInt8(1) : UInt8(0) }
        keep[seqLen - 1] = 1

        let context = try MetalContext()
        let cache = try KVCacheManager(device: context.device, config: config,
                                       maxContext: seqLen,
                                       keyPrecision: .int8, valuePrecision: .int4)
        let quantizer = try KVCacheQuantizer(context: context)
        let keyView = cache.keyView(layer: 3, validTokenCount: seqLen)
        let valueView = cache.valueView(layer: 3, validTokenCount: seqLen)
        #expect(keyView.precision == .int8 && valueView.precision == .int4)
        guard let qBuffer = Fp16Buffer.make(context.device, halves: q),
              let kBuffer = Fp16Buffer.make(context.device, halves: k),
              let vBuffer = Fp16Buffer.make(context.device, halves: v),
              let keepBuffer = context.device.makeBuffer(bytes: keep, length: seqLen,
                                                         options: .storageModeShared),
              let fillCB = context.queue.makeCommandBuffer() else {
            Issue.record("buffer allocation failed"); return
        }
        try quantizer.encode(commandBuffer: fillCB, source: kBuffer,
                             sourceTokenStrideElements: rowElements,
                             destination: keyView, tokenCount: seqLen,
                             elementCount: rowElements)
        try quantizer.encode(commandBuffer: fillCB, source: vBuffer,
                             sourceTokenStrideElements: rowElements,
                             destination: valueView, tokenCount: seqLen,
                             elementCount: rowElements)
        fillCB.commit(); fillCB.waitUntilCompleted()
        #expect(fillCB.error == nil)

        let denseRef = AttentionRef.apply(
            q: q.map(Float.init), k: k.map(Float.init), v: v.map(Float.init),
            headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads, seqLen: seqLen)

        func runDecode(denseSimd: Bool, gqa: Bool, sharedKV: Bool, sparse: Bool) throws -> (floats: [Float], bits: [UInt16], sharedCount: Int, gqaCount: Int) {
            let attn = try Attention(context: context)
            attn.simdPartialOverride = denseSimd || sparse
            attn.denseSimdPartial = denseSimd
            attn.gqaDecode = gqa
            attn.sharedKVDecode = sharedKV
            let out = try #require(Fp16Buffer.make(context.device, count: qCount))
            let cb = try #require(context.queue.makeCommandBuffer())
            try attn.encodeFull(commandBuffer: cb, q: qBuffer,
                                k: keyView.buffer, v: valueView.buffer, out: out,
                                headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
                                numKVHeads: UInt32(numKVHeads), seqLen: UInt32(seqLen),
                                kvFormat: keyView, vFormat: valueView,
                                keepMask: sparse ? keepBuffer : nil)
            cb.commit(); cb.waitUntilCompleted()
            #expect(cb.error == nil)
            let raw = out.contents().bindMemory(to: UInt16.self, capacity: qCount)
            return (Fp16Buffer.read(out, count: qCount),
                    Array(UnsafeBufferPointer(start: raw, count: qCount)),
                    attn.sharedKVDispatchCount, attn.gqaDispatchCount)
        }

        let serial = try runDecode(denseSimd: false, gqa: false, sharedKV: false, sparse: false)
        let simd = try runDecode(denseSimd: true, gqa: false, sharedKV: false, sparse: false)
        let gqa = try runDecode(denseSimd: false, gqa: true, sharedKV: false, sparse: false)
        #expect(gqa.gqaCount == 1)
        for (name, res) in [("serial", serial), ("simd", simd), ("gqa", gqa)] {
            let rel = RelError.compute(actual: res.floats, reference: denseRef)
            #expect(rel < 0.05, "K8/V4 decode \(name) rel=\(rel)")
        }
        #expect(RelError.compute(actual: simd.floats, reference: serial.floats) < 5e-3)
        #expect(RelError.compute(actual: gqa.floats, reference: serial.floats) < 5e-3)

        // Sparse K8/V4: shared-KV kernel must dispatch and match simd bit-for-bit.
        let sparseSimd = try runDecode(denseSimd: true, gqa: false, sharedKV: false, sparse: true)
        let sparseShared = try runDecode(denseSimd: true, gqa: false, sharedKV: true, sparse: true)
        #expect(sparseShared.sharedCount == 1)
        #expect(sparseSimd.bits == sparseShared.bits,
                "sparse shared-KV K8/V4 must be bit-identical to simd K8/V4")
    }

    /// Asymmetric K8/V4 prefill attention across causal tiled, flash SGMM,
    /// QSA tiled, and QSA shared-KV kernels matches FP16 reference cleanly.
    @Test func asymmetricK8V4PrefillAttentionCoversAllKernels() throws {
        let config = ArchConfig.qwen36_35B_A3B
        let headDim = config.fullHeadDim
        let numQHeads = config.numHeads
        let numKVHeads = config.numFullKVHeads
        let queryCount = 16
        let startPosition = 16
        let seqLen = startPosition + queryCount
        let qRow = numQHeads * headDim
        let kvRow = numKVHeads * headDim
        var rng = SeedTree(0x504B).key("k8v4-prefill")
        let q = (0..<(queryCount * qRow)).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let k = (0..<(seqLen * kvRow)).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let v = (0..<(seqLen * kvRow)).map { _ in Float16(rng.uniform(0.0, 1.0)) }

        let context = try MetalContext()
        let cache = try KVCacheManager(device: context.device, config: config,
                                       maxContext: seqLen,
                                       keyPrecision: .int8, valuePrecision: .int4)
        let quantizer = try KVCacheQuantizer(context: context)
        let keyView = cache.keyView(layer: 3, validTokenCount: seqLen)
        let valueView = cache.valueView(layer: 3, validTokenCount: seqLen)
        guard let qBuffer = Fp16Buffer.make(context.device, halves: q),
              let kBuffer = Fp16Buffer.make(context.device, halves: k),
              let vBuffer = Fp16Buffer.make(context.device, halves: v),
              let fp16Out = Fp16Buffer.make(context.device, count: queryCount * qRow),
              let tiledOut = Fp16Buffer.make(context.device, count: queryCount * qRow),
              let flashOut = Fp16Buffer.make(context.device, count: queryCount * qRow),
              let qsaTiledOut = Fp16Buffer.make(context.device, count: queryCount * qRow),
              let qsaSharedOut = Fp16Buffer.make(context.device, count: queryCount * qRow),
              let cb = context.queue.makeCommandBuffer() else {
            Issue.record("buffer allocation failed"); return
        }
        try quantizer.encode(commandBuffer: cb, source: kBuffer,
                             sourceTokenStrideElements: kvRow,
                             destination: keyView, tokenCount: seqLen, elementCount: kvRow)
        try quantizer.encode(commandBuffer: cb, source: vBuffer,
                             sourceTokenStrideElements: kvRow,
                             destination: valueView, tokenCount: seqLen, elementCount: kvRow)

        let baseParams = PrefillAttentionParams(
            startPosition: UInt32(startPosition), queryCount: UInt32(queryCount),
            headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads), kvValidCount: UInt32(seqLen),
            slidingWindow: 0, kvTokenStrideElements: UInt32(kvRow),
            qTokenStrideElements: UInt32(qRow), oTokenStrideElements: UInt32(qRow),
            scale: Attention.defaultScale(headDim: UInt32(headDim)))
        let k8v4Params = PrefillAttentionParams(
            startPosition: UInt32(startPosition), queryCount: UInt32(queryCount),
            headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads), kvValidCount: UInt32(seqLen),
            slidingWindow: 0, kvTokenStrideElements: UInt32(kvRow),
            qTokenStrideElements: UInt32(qRow), oTokenStrideElements: UInt32(qRow),
            scale: Attention.defaultScale(headDim: UInt32(headDim)),
            kvBits: UInt32(keyView.precision.rawValue),
            kvTokenStrideBytes: UInt32(keyView.stride),
            kvValueBytes: UInt32(keyView.valueBytes),
            kvGroupSize: UInt32(keyView.groupSize),
            vBits: UInt32(valueView.precision.rawValue),
            vTokenStrideBytes: UInt32(valueView.stride),
            vValueBytes: UInt32(valueView.valueBytes))

        let tiled = try PrefillAttention(context: context)
        tiled.flashAttentionEnabled = false
        let flash = try PrefillAttention(context: context)
        flash.flashAttentionEnabled = true
        try tiled.encodeCausal(commandBuffer: cb, q: qBuffer, k: kBuffer, v: vBuffer,
                               out: fp16Out, params: baseParams, path: .causalTiled)
        try tiled.encodeCausal(commandBuffer: cb, q: qBuffer, k: keyView.buffer, v: valueView.buffer,
                               out: tiledOut, params: k8v4Params, path: .causalTiled)
        try flash.encodeCausal(commandBuffer: cb, q: qBuffer, k: keyView.buffer, v: valueView.buffer,
                               out: flashOut, params: k8v4Params, path: .causalTiled)

        // Compacted QSA selection keeping all visible keys per query row.
        var keepIndices = [UInt32](repeating: 0, count: queryCount * seqLen)
        var keepCounts = [UInt32](repeating: 0, count: queryCount)
        for row in 0..<queryCount {
            let visible = startPosition + row + 1
            keepCounts[row] = UInt32(visible)
            for kIdx in 0..<visible { keepIndices[row * seqLen + kIdx] = UInt32(kIdx) }
        }
        let idxBuf = try #require(context.device.makeBuffer(
            bytes: keepIndices, length: keepIndices.count * MemoryLayout<UInt32>.stride,
            options: .storageModeShared))
        let cntBuf = try #require(context.device.makeBuffer(
            bytes: keepCounts, length: keepCounts.count * MemoryLayout<UInt32>.stride,
            options: .storageModeShared))

        let qsaTiled = try PrefillAttention(context: context)
        qsaTiled.qsaSharedKVEnabled = false
        let qsaShared = try PrefillAttention(context: context)
        qsaShared.qsaSharedKVEnabled = true
        try qsaTiled.encodeCausal(commandBuffer: cb, q: qBuffer, k: keyView.buffer, v: valueView.buffer,
                                  out: qsaTiledOut, params: k8v4Params,
                                  keepIndices: idxBuf, keepIndexStride: seqLen, keepCounts: cntBuf,
                                  path: .causalTiled)
        try qsaShared.encodeCausal(commandBuffer: cb, q: qBuffer, k: keyView.buffer, v: valueView.buffer,
                                   out: qsaSharedOut, params: k8v4Params,
                                   keepIndices: idxBuf, keepIndexStride: seqLen, keepCounts: cntBuf,
                                   path: .causalTiled)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.error == nil)
        #expect(flash.flashDispatchCount == 1)
        #expect(qsaShared.qsaSharedKVDispatchCount == 1)

        let ref = Fp16Buffer.read(fp16Out, count: queryCount * qRow)
        let tiledVals = Fp16Buffer.read(tiledOut, count: queryCount * qRow)
        let flashVals = Fp16Buffer.read(flashOut, count: queryCount * qRow)
        let qsaTiledVals = Fp16Buffer.read(qsaTiledOut, count: queryCount * qRow)
        let qsaSharedVals = Fp16Buffer.read(qsaSharedOut, count: queryCount * qRow)

        #expect(RelError.compute(actual: tiledVals, reference: ref) < 0.05)
        #expect(RelError.maxAbsDiff(flashVals, tiledVals) <= 5e-3)
        #expect(RelError.maxAbsDiff(qsaTiledVals, tiledVals) <= 5e-3)
        #expect(RelError.maxAbsDiff(qsaSharedVals, qsaTiledVals) <= 1e-3)
    }

    /// Asymmetric K8/V4 sliding-window decode (`attention_decode_gqa_swa_partial`
    /// fast path on Gemma 4's 256 / 16 / 8 geometry) tracks FP32 reference.
    @Test func asymmetricK8V4SWADecodeAttentionTracksReference() throws {
        let config = ArchConfig.gemma4_26B_A4B
        let headDim = config.headDim
        let numQHeads = config.numHeads
        let numKVHeads = config.numKVHeads
        let seqLen = 32
        let window = 16
        let qCount = numQHeads * headDim
        let rowElements = numKVHeads * headDim
        let kvCount = seqLen * rowElements
        var rng = SeedTree(0x5741).key("k8v4-swa-decode")
        let q = (0..<qCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let k = (0..<kvCount).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let v = (0..<kvCount).map { _ in Float16(rng.uniform(0.0, 1.0)) }

        let context = try MetalContext()
        let cache = try KVCacheManager(device: context.device, config: config,
                                       maxContext: seqLen,
                                       keyPrecision: .int8, valuePrecision: .int4)
        let quantizer = try KVCacheQuantizer(context: context)
        let attn = try Attention(context: context)
        let swaLayer = try #require((0..<config.kvLayersCount).first { cache.layerKind($0) == .swa })
        let keyView = cache.keyView(layer: swaLayer, validTokenCount: seqLen)
        let valueView = cache.valueView(layer: swaLayer, validTokenCount: seqLen)
        guard let qBuffer = Fp16Buffer.make(context.device, halves: q),
              let kBuffer = Fp16Buffer.make(context.device, halves: k),
              let vBuffer = Fp16Buffer.make(context.device, halves: v),
              let output = Fp16Buffer.make(context.device, count: qCount),
              let cb = context.queue.makeCommandBuffer() else {
            Issue.record("buffer allocation failed"); return
        }
        try quantizer.encode(commandBuffer: cb, source: kBuffer,
                             sourceTokenStrideElements: rowElements,
                             destination: keyView, tokenCount: seqLen, elementCount: rowElements)
        try quantizer.encode(commandBuffer: cb, source: vBuffer,
                             sourceTokenStrideElements: rowElements,
                             destination: valueView, tokenCount: seqLen, elementCount: rowElements)
        try attn.encodeSWA(commandBuffer: cb, q: qBuffer,
                           k: keyView.buffer, v: valueView.buffer, out: output,
                           headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
                           numKVHeads: UInt32(numKVHeads), seqLen: UInt32(seqLen),
                           window: UInt32(window), kvFormat: keyView, vFormat: valueView)
        cb.commit(); cb.waitUntilCompleted()
        #expect(cb.error == nil)

        let kWin = Array(k[((seqLen - window) * rowElements)...]).map(Float.init)
        let vWin = Array(v[((seqLen - window) * rowElements)...]).map(Float.init)
        let ref = AttentionRef.apply(
            q: q.map(Float.init), k: kWin, v: vWin,
            headDim: headDim, numQHeads: numQHeads, numKVHeads: numKVHeads, seqLen: window)
        let rel = RelError.compute(actual: Fp16Buffer.read(output, count: qCount), reference: ref)
        #expect(rel < 0.05, "K8/V4 SWA decode rel=\(rel)")
    }
}
