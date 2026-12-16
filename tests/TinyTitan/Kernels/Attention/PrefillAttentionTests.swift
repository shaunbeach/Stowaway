import Testing
import Foundation
import Metal
@testable import TinyTitan
import TinyTitanValidationSupport

@Suite struct PrefillAttentionTests {
    private typealias Fixture = PrefillAttentionRef.Inputs

    @Test func prefillAttentionMatchesCPUReferenceFullAndSWA() throws {
        let cases: [(label: String, start: Int, chunk: Int, window: Int)] = [
            ("full-origin", 0, 3, 0),
            ("full-offset", 4, 3, 0),
            ("swa-inside-window", 2, 4, 16),
            ("swa-truncated", 7, 4, 5),
        ]

        for (index, c) in cases.enumerated() {
            let fixture = Self.makeFixture(start: c.start,
                                           chunk: c.chunk,
                                           window: c.window,
                                           seed: 0xA510 + UInt64(index))
            try Self.runAndCompare(fixture, label: c.label)
        }
    }

    @Test func prefillAttentionRingCapacityMatchesLinearReference() throws {
        let fixture = Self.makeFixture(start: 20,
                                       chunk: 4,
                                       window: 8,
                                       seed: 0xA611,
                                       headDim: 32,
                                       qHeads: 4,
                                       kvHeads: 2)
        let ringCapacity = 16
        var kRing = [Float](repeating: 0, count: ringCapacity * fixture.kvStride)
        var vRing = [Float](repeating: 0, count: ringCapacity * fixture.kvStride)
        for p in 0..<fixture.kvValid {
            let dst = (p % ringCapacity) * fixture.kvStride
            let src = p * fixture.kvStride
            kRing.replaceSubrange(dst..<(dst + fixture.kvStride),
                                  with: fixture.k[src..<(src + fixture.kvStride)])
            vRing.replaceSubrange(dst..<(dst + fixture.kvStride),
                                  with: fixture.v[src..<(src + fixture.kvStride)])
        }

        var ringFixture = fixture
        ringFixture.k = kRing
        ringFixture.v = vRing
        let actual = try Self.runKernel(ringFixture, kvRingCapacity: UInt32(ringCapacity))
        let reference = PrefillAttentionRef.apply(fixture)
        let maxAbs = RelError.maxAbsDiff(actual, reference)
        let rel = RelError.compute(actual: actual, reference: reference)
        #expect(maxAbs <= 2e-2, "ring prefill maxAbs=\(maxAbs) rel=\(rel)")
        #expect(rel <= 2e-2, "ring prefill rel=\(rel) maxAbs=\(maxAbs)")
    }

    @Test func prefillAttentionMasksFutureChunkTokens() throws {
        var fixture = Self.makeFixture(start: 5, chunk: 4, window: 0, seed: 0xA620)
        let qPerKV = fixture.qHeads / fixture.kvHeads
        for row in fixture.start..<fixture.kvValid {
            for kvh in 0..<fixture.kvHeads {
                for d in 0..<fixture.headDim {
                    let base = row * fixture.kvStride + kvh * fixture.headDim + d
                    fixture.k[base] = Float(row - fixture.start + 1) * 2.0 + Float(d) * 0.125
                    fixture.v[base] = Float(row - fixture.start + 1) * -2.0 - Float(d) * 0.125
                }
            }
        }

        let actual = try Self.runKernel(fixture)
        let reference = PrefillAttentionRef.apply(fixture)
        let maxAbs = RelError.maxAbsDiff(actual, reference)
        let rel = RelError.compute(actual: actual, reference: reference)
        #expect(maxAbs <= 2e-2, "future mask maxAbs=\(maxAbs) rel=\(rel) qPerKV=\(qPerKV)")
        #expect(rel <= 2e-2, "future mask rel=\(rel) maxAbs=\(maxAbs)")
    }

    @Test func prefillAttentionProductionDimsBoundedVisibility() throws {
        let cases: [(label: String, start: Int, chunk: Int, window: Int, headDim: Int, qHeads: Int, kvHeads: Int)] = [
            ("swa-current-key-at-1023", 1023, 1, 1, 256, 16, 8),
            ("swa-current-key-at-1024", 1024, 1, 1, 256, 16, 8),
            ("swa-current-key-at-4095", 4095, 1, 1, 256, 16, 8),
            ("full-origin", 0, 1, 0, 512, 16, 2),
            ("full-short-gqa", 3, 1, 0, 512, 16, 2),
        ]

        for (index, c) in cases.enumerated() {
            let fixture = Self.makeFixture(start: c.start,
                                           chunk: c.chunk,
                                           window: c.window,
                                           seed: 0xA730 + UInt64(index),
                                           headDim: c.headDim,
                                           qHeads: c.qHeads,
                                           kvHeads: c.kvHeads)
            try Self.runAndCompare(fixture, label: c.label)
        }
    }

    @Test func prefillAttentionTiledProductionBoundarySmoke() throws {
        let cases: [(label: String, start: Int, chunk: Int, window: Int, headDim: Int, qHeads: Int, kvHeads: Int)] = [
            ("swa-production-window-1024", 1023, 4, 1024, 256, 16, 8),
            ("full-production-gqa", 31, 8, 0, 512, 16, 2),
        ]

        for (index, c) in cases.enumerated() {
            let fixture = Self.makeFixture(start: c.start,
                                           chunk: c.chunk,
                                           window: c.window,
                                           seed: 0xA840 + UInt64(index),
                                           headDim: c.headDim,
                                           qHeads: c.qHeads,
                                           kvHeads: c.kvHeads)
            try Self.runAndCompare(fixture, label: c.label)
        }
    }

    @Test(arguments: [
        1,
        63, 64, 65,
        127, 128, 129,
        255, 256, 257,
        1_023, 1_024, 1_025,
    ])
    func tensorOps2DFullAttentionMatchesReferenceAtTileBoundaries(_ visibleKeys: Int) throws {
        let context = try MetalContext()
        // Hosted CI has no Apple10 GPU, so it returns without dispatching this
        // kernel. Run this suite on Apple10 before changing the TensorOps path.
        guard context.device.supportsFamily(.apple10) else { return }
        let fixture = Self.makeFixture(start: visibleKeys - 1,
                                       chunk: 1,
                                       window: 0,
                                       seed: 0xA870 + UInt64(visibleKeys),
                                       headDim: 512,
                                       qHeads: 16,
                                       kvHeads: 2)
        let candidate = try Self.runKernel(
            fixture,
            path: .fullTensorOps2DValidityV2)
        let repeated = try Self.runKernel(
            fixture,
            path: .fullTensorOps2DValidityV2)
        let reference = PrefillAttentionRef.apply(fixture)
        let maxAbs = RelError.maxAbsDiff(candidate, reference)
        let rel = RelError.compute(actual: candidate, reference: reference)
        #expect(candidate == repeated,
                "TensorOps 2D full attention is not byte-stable at \(visibleKeys) keys")
        #expect(maxAbs <= 2e-2,
                "TensorOps 2D maxAbs=\(maxAbs) rel=\(rel) keys=\(visibleKeys)")
        #expect(rel <= 2e-2,
                "TensorOps 2D rel=\(rel) maxAbs=\(maxAbs) keys=\(visibleKeys)")
    }

    @Test func preferredTensorOpsPathUsesSafeHardwareFallback() throws {
        let context = try MetalContext()
        let fixture = Self.makeFixture(start: 128,
                                       chunk: 1,
                                       window: 0,
                                       seed: 0xA872,
                                       headDim: 512,
                                       qHeads: 16,
                                       kvHeads: 2)
        let preferred = try Self.runKernel(
            fixture,
            path: .fullTensorOps2DPreferred)
        let reference = PrefillAttentionRef.apply(fixture)
        let maxAbs = RelError.maxAbsDiff(preferred, reference)
        let rel = RelError.compute(actual: preferred, reference: reference)
        #expect(maxAbs <= 2e-2,
                "preferred TensorOps maxAbs=\(maxAbs) rel=\(rel)")
        #expect(rel <= 2e-2,
                "preferred TensorOps rel=\(rel) maxAbs=\(maxAbs)")
        if !context.device.supportsFamily(.apple10) {
            let baseline = try Self.runKernel(fixture, path: .causalTiled)
            #expect(preferred == baseline)
        }
    }

    @Test func flashKernelsCompile() throws {
        let ctx = try MetalContext()
        _ = try ctx.pipeline("attention_prefill_causal_flash_sgmm_256")
        _ = try ctx.pipeline("attention_prefill_causal_flash_sgmm_128")
        _ = try ctx.pipeline("attention_prefill_causal_flash_sgmm_512")
    }

    @Test func flashPrefillAttentionMatchesCPUReference() throws {
        let cases: [(label: String, start: Int, chunk: Int, window: Int, headDim: Int, qHeads: Int, kvHeads: Int)] = [
            ("ornith-origin-partial", 0, 5, 0, 256, 16, 2),
            ("ornith-origin-tiles", 0, 40, 0, 256, 16, 2),
            ("ornith-offset", 37, 29, 0, 256, 16, 2),
            ("ornith-single", 100, 1, 0, 256, 16, 2),
            ("mha-like-q2", 3, 17, 0, 256, 16, 8),
            ("swa-window", 50, 23, 19, 256, 16, 8),
            ("swa-window-1", 1023, 9, 1, 256, 16, 8),
            ("hd128-q4", 11, 33, 0, 128, 8, 2),
            ("hd128-q1", 5, 12, 7, 128, 4, 4),
            // Gemma 4 full attention: head dim 512, 16 query heads on 2 KV
            // heads, 8-key tiles.
            ("gemma-full-origin", 0, 21, 0, 512, 16, 2),
            ("gemma-full-offset", 45, 13, 0, 512, 16, 2),
            ("gemma-full-single", 70, 1, 0, 512, 16, 2),
            // And its sliding layers: head dim 256, 16 on 8, a window.
            ("gemma-swa", 60, 17, 24, 256, 16, 8),
        ]
        for (index, c) in cases.enumerated() {
            let fixture = Self.makeFixture(start: c.start, chunk: c.chunk, window: c.window,
                                           seed: 0xF1A5 + UInt64(index),
                                           headDim: c.headDim, qHeads: c.qHeads,
                                           kvHeads: c.kvHeads)
            let actual = try Self.runKernel(fixture, flash: true)
            let reference = PrefillAttentionRef.apply(fixture)
            let tiled = try Self.runKernel(fixture)
            let maxAbs = RelError.maxAbsDiff(actual, reference)
            let rel = RelError.compute(actual: actual, reference: reference)
            let vsTiled = RelError.maxAbsDiff(actual, tiled)
            #expect(maxAbs <= 2e-2, "flash \(c.label) maxAbs=\(maxAbs) rel=\(rel)")
            #expect(rel <= 2e-2, "flash \(c.label) rel=\(rel) maxAbs=\(maxAbs)")
            #expect(vsTiled <= 5e-3, "flash \(c.label) vs tiled maxAbs=\(vsTiled)")
        }
    }

    /// Gemma 4's sliding layers let an image's tokens see the whole image,
    /// later tokens included, while text around it stays causal. The block
    /// sits inside the chunk, at its start, and past the window.
    @Test func bidirectionalImageBlockMatchesReference() throws {
        let cases: [(label: String, start: Int, chunk: Int, window: Int, block: Range<Int>)] = [
            ("inside", 30, 40, 0, 41..<59),
            ("chunk-start", 30, 25, 24, 30..<47),
            ("whole-chunk", 12, 33, 20, 12..<45),
            ("window-narrower", 5, 50, 9, 10..<40),
        ]
        for (index, c) in cases.enumerated() {
            var fixture = Self.makeFixture(start: c.start, chunk: c.chunk, window: c.window,
                                           seed: 0xB1D1 + UInt64(index),
                                           headDim: 256, qHeads: 16, kvHeads: 8)
            fixture.bidirectionalBlock = c.block
            let reference = PrefillAttentionRef.apply(fixture)
            var causal = fixture
            causal.bidirectionalBlock = nil
            #expect(RelError.maxAbsDiff(reference, PrefillAttentionRef.apply(causal)) > 1e-3,
                    "\(c.label): the block must change the reference")
            for flash in [false, true] {
                let actual = try Self.runKernel(fixture, flash: flash)
                let maxAbs = RelError.maxAbsDiff(actual, reference)
                #expect(maxAbs <= 2e-2, "\(c.label) flash=\(flash) maxAbs=\(maxAbs)")
            }
        }
    }

    @Test func flashPrefillAttentionRingMatchesLinearReference() throws {
        let fixture = Self.makeFixture(start: 40, chunk: 12, window: 20, seed: 0xF1B0,
                                       headDim: 256, qHeads: 16, kvHeads: 8)
        let ringCapacity = 32
        var kRing = [Float](repeating: 0, count: ringCapacity * fixture.kvStride)
        var vRing = [Float](repeating: 0, count: ringCapacity * fixture.kvStride)
        for p in 0..<fixture.kvValid {
            let dst = (p % ringCapacity) * fixture.kvStride
            let src = p * fixture.kvStride
            kRing.replaceSubrange(dst..<(dst + fixture.kvStride),
                                  with: fixture.k[src..<(src + fixture.kvStride)])
            vRing.replaceSubrange(dst..<(dst + fixture.kvStride),
                                  with: fixture.v[src..<(src + fixture.kvStride)])
        }
        var ringFixture = fixture
        ringFixture.k = kRing
        ringFixture.v = vRing
        let actual = try Self.runKernel(ringFixture, kvRingCapacity: UInt32(ringCapacity),
                                        flash: true)
        let reference = PrefillAttentionRef.apply(fixture)
        let maxAbs = RelError.maxAbsDiff(actual, reference)
        #expect(maxAbs <= 2e-2, "flash ring maxAbs=\(maxAbs)")
    }

    @Test(arguments: [KVCachePrecision.int8, .int4])
    func flashQuantizedPrefillMatchesTiledKernel(_ precision: KVCachePrecision) throws {
        let config = ArchConfig.qwen36_35B_A3B
        let headDim = config.fullHeadDim
        let numQHeads = config.numHeads
        let numKVHeads = config.numFullKVHeads
        let queryCount = 21
        let startPosition = 13
        let sequenceLength = startPosition + queryCount
        let qRow = numQHeads * headDim
        let kvRow = numKVHeads * headDim
        var rng = SeedTree(0xF1C0).key("flash-kv-\(precision.rawValue)")
        let q = (0..<(queryCount * qRow)).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let k = (0..<(sequenceLength * kvRow)).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let v = (0..<(sequenceLength * kvRow)).map { _ in Float16(rng.uniform(-0.5, 0.5)) }
        let context = try MetalContext()
        let cache = try KVCacheManager(device: context.device, config: config,
                                       maxContext: sequenceLength, precision: precision)
        let quantizer = try KVCacheQuantizer(context: context)
        let tiled = try PrefillAttention(context: context)
        tiled.flashAttentionEnabled = false
        let flash = try PrefillAttention(context: context)
        flash.flashAttentionEnabled = true
        guard let qBuffer = Fp16Buffer.make(context.device, halves: q),
              let kBuffer = Fp16Buffer.make(context.device, halves: k),
              let vBuffer = Fp16Buffer.make(context.device, halves: v),
              let tiledOutput = Fp16Buffer.make(context.device, count: queryCount * qRow),
              let flashOutput = Fp16Buffer.make(context.device, count: queryCount * qRow),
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
        var params = PrefillAttentionParams(
            startPosition: UInt32(startPosition), queryCount: UInt32(queryCount),
            headDim: UInt32(headDim), numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads), kvValidCount: UInt32(sequenceLength),
            slidingWindow: 0, kvTokenStrideElements: UInt32(kvRow),
            qTokenStrideElements: UInt32(qRow), oTokenStrideElements: UInt32(qRow),
            scale: Attention.defaultScale(headDim: UInt32(headDim)))
        params.kvBits = UInt32(precision.rawValue)
        params.kvTokenStrideBytes = UInt32(keyView.stride)
        params.kvValueBytes = UInt32(keyView.valueBytes)
        params.kvGroupSize = UInt32(keyView.groupSize)
        for (attention, output) in [(tiled, tiledOutput), (flash, flashOutput)] {
            try attention.encodeCausal(commandBuffer: commandBuffer, q: qBuffer,
                                       k: keyView.buffer, v: valueView.buffer,
                                       out: output, params: params, path: .causalTiled)
        }
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        #expect(commandBuffer.error == nil)
        #expect(flash.flashDispatchCount == 1 && tiled.flashDispatchCount == 0)
        let a = Fp16Buffer.read(flashOutput, count: queryCount * qRow)
        let b = Fp16Buffer.read(tiledOutput, count: queryCount * qRow)
        let maxAbs = RelError.maxAbsDiff(a, b)
        #expect(maxAbs <= 5e-3, "\(precision.label) flash vs tiled maxAbs=\(maxAbs)")
    }

    /// Timing only; runs when TINYTITAN_FLASH_BENCH=1.
    @Test func flashPrefillAttentionBenchmark() throws {
        guard ProcessInfo.processInfo.environment["TINYTITAN_FLASH_BENCH"] == "1" else { return }
        let ctx = try MetalContext()
        let headDim = 256, qHeads = 16, kvHeads = 2
        for (start, chunk) in [(0, 2048), (8192, 2048), (18432, 2048)] {
            let kvValid = start + chunk
            let qRow = qHeads * headDim, kvRow = kvHeads * headDim
            guard let q = ctx.device.makeBuffer(length: chunk * qRow * 2, options: .storageModeShared),
                  let k = ctx.device.makeBuffer(length: kvValid * kvRow * 2, options: .storageModeShared),
                  let v = ctx.device.makeBuffer(length: kvValid * kvRow * 2, options: .storageModeShared),
                  let o = ctx.device.makeBuffer(length: chunk * qRow * 2, options: .storageModeShared) else {
                Issue.record("alloc"); return
            }
            for buf in [q, k, v] {
                let p = buf.contents().bindMemory(to: Float16.self, capacity: buf.length / 2)
                for i in 0..<(buf.length / 2) { p[i] = Float16(Float((i * 7919) % 1000) / 4000.0 - 0.125) }
            }
            let params = PrefillAttentionParams(
                startPosition: UInt32(start), queryCount: UInt32(chunk), headDim: UInt32(headDim),
                numQHeads: UInt32(qHeads), numKVHeads: UInt32(kvHeads), kvValidCount: UInt32(kvValid),
                slidingWindow: 0, kvTokenStrideElements: UInt32(kvRow),
                qTokenStrideElements: UInt32(qRow), oTokenStrideElements: UInt32(qRow),
                scale: 0.0625)
            var times: [String] = []
            for flash in [false, true] {
                let prefill = try PrefillAttention(context: ctx)
                prefill.flashAttentionEnabled = flash
                var best = Double.infinity
                for _ in 0..<3 {
                    let cb = ctx.queue.makeCommandBuffer()!
                    try prefill.encodeCausal(commandBuffer: cb, q: q, k: k, v: v, out: o, params: params)
                    cb.commit(); cb.waitUntilCompleted()
                    best = min(best, cb.gpuEndTime - cb.gpuStartTime)
                }
                times.append(String(format: "%@ %.1f ms", flash ? "flash" : "tiled", best * 1000))
            }
            print("FLASHBENCH start=\(start) chunk=\(chunk): \(times.joined(separator: ", "))")
        }
    }

    /// Accuracy against the float reference at long context; runs when
    /// TINYTITAN_FLASH_BENCH=1.
    @Test func flashPrefillAttentionLongContextAccuracy() throws {
        guard ProcessInfo.processInfo.environment["TINYTITAN_FLASH_BENCH"] == "1" else { return }
        for (start, scale) in [(4000, Float(1.0)), (4000, Float(4.0)), (9000, Float(2.0))] {
            var fixture = Self.makeFixture(start: start, chunk: 24, window: 0, seed: 0xACC0 + UInt64(start),
                                           headDim: 256, qHeads: 16, kvHeads: 2)
            fixture.scale = scale
            let reference = PrefillAttentionRef.apply(fixture)
            let flash = try Self.runKernel(fixture, flash: true)
            let tiled = try Self.runKernel(fixture)
            print(String(format: "ACCURACY start=%d scale=%.1f flash maxAbs=%.2e rel=%.2e | tiled maxAbs=%.2e rel=%.2e",
                         start, scale,
                         RelError.maxAbsDiff(flash, reference), RelError.compute(actual: flash, reference: reference),
                         RelError.maxAbsDiff(tiled, reference), RelError.compute(actual: tiled, reference: reference)))
        }
    }

    /// One sparse prefill chunk over 8-bit K/V through both kernels; returns
    /// the outputs' bit patterns and each kernel's best GPU time.
    private static func runSelected(start: Int, chunk: Int, window: Int = 0, kvHeads: Int = 2,
                                    scale: Float, rows: [[UInt32]], stride: Int, reps: Int = 1)
        throws -> (old: [UInt16], new: [UInt16], oldMS: Double, newMS: Double) {
        let ctx = try MetalContext()
        let length = start + chunk, kvRow = kvHeads * 256, qRow = kvHeads * 8 * 256
        let kvBytes = kvRow + kvRow / 64 * 4
        let device = ctx.device
        let q = try #require(device.makeBuffer(length: chunk * qRow * 2, options: .storageModeShared))
        let k = try #require(device.makeBuffer(length: length * kvBytes, options: .storageModeShared))
        let v = try #require(device.makeBuffer(length: length * kvBytes, options: .storageModeShared))
        var rng = SystemRandomNumberGenerator()
        let qp = q.contents().bindMemory(to: Float16.self, capacity: chunk * qRow)
        for i in 0..<(chunk * qRow) { qp[i] = Float16(Float(Int(rng.next() & 0xFFFF) - 32768) / 16384) }
        for buffer in [k, v] {
            for row in 0..<length {
                let base = buffer.contents() + row * kvBytes
                let words = base.bindMemory(to: UInt64.self, capacity: kvRow / 8)
                for i in 0..<(kvRow / 8) { words[i] = rng.next() }
                let affine = (base + kvRow).bindMemory(to: Float16.self, capacity: kvRow / 32)
                for g in 0..<(kvRow / 64) {
                    affine[g] = Float16(Float(1 + rng.next() % 1000) / 60000)
                    affine[kvRow / 64 + g] = Float16(-Float(rng.next() % 1000) / 500)
                }
            }
        }
        let indices = try #require(device.makeBuffer(length: max(4, chunk * stride * 4), options: .storageModeShared))
        let counts = try #require(device.makeBuffer(length: chunk * 4, options: .storageModeShared))
        let ip = indices.contents().bindMemory(to: UInt32.self, capacity: chunk * stride)
        let cp = counts.contents().bindMemory(to: UInt32.self, capacity: chunk)
        for t in 0..<chunk {
            let row = rows[t % rows.count]
            cp[t] = UInt32(row.count)
            for (i, key) in row.enumerated() { ip[t * stride + i] = key }
        }
        let params = PrefillAttentionParams(
            startPosition: UInt32(start), queryCount: UInt32(chunk), headDim: 256,
            numQHeads: UInt32(kvHeads * 8), numKVHeads: UInt32(kvHeads), kvValidCount: UInt32(length),
            slidingWindow: UInt32(window), kvTokenStrideElements: UInt32(kvRow),
            qTokenStrideElements: UInt32(qRow), oTokenStrideElements: UInt32(qRow), scale: scale,
            kvBits: 8, kvTokenStrideBytes: UInt32(kvBytes), kvValueBytes: UInt32(kvRow), kvGroupSize: 64)
        func run(shared: Bool) throws -> ([UInt16], Double) {
            let attention = try PrefillAttention(context: ctx)
            attention.qsaSharedKVEnabled = shared
            let out = try #require(device.makeBuffer(length: chunk * qRow * 2, options: .storageModeShared))
            var best = Double.infinity
            for _ in 0..<reps {
                let cb = try #require(ctx.queue.makeCommandBuffer())
                try attention.encodeCausal(commandBuffer: cb, q: q, k: k, v: v, out: out, params: params,
                                           keepIndices: indices, keepIndexStride: stride, keepCounts: counts)
                cb.commit(); cb.waitUntilCompleted()
                #expect(cb.error == nil)
                best = min(best, (cb.gpuEndTime - cb.gpuStartTime) * 1000)
            }
            #expect(attention.qsaSharedKVDispatchCount == (shared ? reps : 0))
            let p = out.contents().bindMemory(to: UInt16.self, capacity: chunk * qRow)
            return (Array(UnsafeBufferPointer(start: p, count: chunk * qRow)), best)
        }
        let old = try run(shared: false), new = try run(shared: true)
        return (old.0, new.0, old.1, new.1)
    }

    @Test(arguments: [Float(0.0625), 1.0, 0.002])
    func sharedKVSelectionIsBitIdentical(scale: Float) throws {
        let start = 700, visible = UInt32(start + 1)
        let rows: [[UInt32]] = [
            [], [0], Array(0..<127), Array(0..<128), Array(0..<129),
            Array(stride(from: 0, to: visible, by: 2)), Array(0..<visible),
            [5, 6, 700, 704, 705],                            // keys past the early queries
            Array(702..<705) + Array(0..<300),                // a run that is hidden at first
        ]
        for (window, kvHeads) in [(0, 2), (256, 2), (0, 1)] {
            let r = try Self.runSelected(start: start, chunk: 27, window: window, kvHeads: kvHeads,
                                         scale: scale, rows: rows, stride: 768)
            let differing = zip(r.old, r.new).reduce(0) { $0 + ($1.0 == $1.1 ? 0 : 1) }
            #expect(differing == 0, "window=\(window) kvHeads=\(kvHeads): \(differing) of \(r.old.count) differ")
            #expect(r.old.contains { $0 & 0x7FFF != 0 })
            #expect(r.old.allSatisfy { $0 & 0x7C00 != 0x7C00 })
        }
    }

    /// Timing only; runs when TINYTITAN_FLASH_BENCH=1.
    @Test func sharedKVSelectionBenchmark() throws {
        guard ProcessInfo.processInfo.environment["TINYTITAN_FLASH_BENCH"] == "1" else { return }
        let keys = (0..<128).flatMap { block in (0..<16).map { UInt32(block * 24 + $0) } }
        let r = try Self.runSelected(start: 3072, chunk: 1024, scale: 0.0625, rows: [keys], stride: 2048, reps: 4)
        let differing = zip(r.old, r.new).reduce(0) { $0 + ($1.0 == $1.1 ? 0 : 1) }
        print(String(format: "SHAREDKV 1024 rows x 2048 keys: old %.1f ms, new %.1f ms, differing %d",
                     r.oldMS, r.newMS, differing))
    }

    private static func makeFixture(start: Int,
                                    chunk: Int,
                                    window: Int,
                                    seed: UInt64,
                                    headDim: Int = 8,
                                    qHeads: Int = 4,
                                    kvHeads: Int = 2) -> Fixture {
        let qStride = qHeads * headDim + 3
        let kvStride = kvHeads * headDim + 5
        let oStride = qHeads * headDim + 7
        let kvValid = start + chunk
        var rng = SeedTree(seed).key("prefill-attn-start\(start)-chunk\(chunk)-window\(window)")
        var q = [Float](repeating: 0, count: chunk * qStride)
        var k = [Float](repeating: 0, count: kvValid * kvStride)
        var v = [Float](repeating: 0, count: kvValid * kvStride)

        for t in 0..<chunk {
            for h in 0..<qHeads {
                for d in 0..<headDim {
                    q[t * qStride + h * headDim + d] = rng.uniform(-0.35, 0.35)
                }
            }
        }
        for pos in 0..<kvValid {
            for h in 0..<kvHeads {
                for d in 0..<headDim {
                    k[pos * kvStride + h * headDim + d] = rng.uniform(-0.35, 0.35)
                    v[pos * kvStride + h * headDim + d] = rng.uniform(-0.35, 0.35)
                }
            }
        }

        return Fixture(q: q, k: k, v: v,
                       qStride: qStride, kvStride: kvStride, oStride: oStride,
                       headDim: headDim, qHeads: qHeads, kvHeads: kvHeads,
                       start: start, chunk: chunk, kvValid: kvValid,
                       window: window, scale: 1.0)
    }

    private static func runAndCompare(_ fixture: Fixture, label: String) throws {
        let actual = try Self.runKernel(fixture)
        let reference = PrefillAttentionRef.apply(fixture)
        let maxAbs = RelError.maxAbsDiff(actual, reference)
        let rel = RelError.compute(actual: actual, reference: reference)
        #expect(maxAbs <= 2e-2, "\(label) maxAbs=\(maxAbs) rel=\(rel)")
        #expect(rel <= 2e-2, "\(label) rel=\(rel) maxAbs=\(maxAbs)")
    }

    private static func runKernel(
        _ fixture: Fixture,
        kvRingCapacity: UInt32 = 0,
        path: RuntimePrefillAttentionPath = .causalTiled,
        flash: Bool = false
    ) throws -> [Float] {
        let ctx = try MetalContext()
        let prefill = try PrefillAttention(context: ctx)
        prefill.flashAttentionEnabled = flash
        let qPrefix = 17
        let kPrefix = 19
        let vPrefix = 23
        let oPrefix = 29
        let outCount = oPrefix + fixture.chunk * fixture.oStride

        guard let qBuf = Fp16Buffer.make(ctx.device,
                                         values: [Float](repeating: 0, count: qPrefix) + fixture.q),
              let kBuf = Fp16Buffer.make(ctx.device,
                                         values: [Float](repeating: 0, count: kPrefix) + fixture.k),
              let vBuf = Fp16Buffer.make(ctx.device,
                                         values: [Float](repeating: 0, count: vPrefix) + fixture.v),
              let outBuf = Fp16Buffer.make(ctx.device, count: outCount) else {
            Issue.record("alloc failed")
            return []
        }

        let params = PrefillAttentionParams(
            startPosition: UInt32(fixture.start),
            queryCount: UInt32(fixture.chunk),
            headDim: UInt32(fixture.headDim),
            numQHeads: UInt32(fixture.qHeads),
            numKVHeads: UInt32(fixture.kvHeads),
            kvValidCount: UInt32(fixture.kvValid),
            slidingWindow: UInt32(fixture.window),
            kvTokenStrideElements: UInt32(fixture.kvStride),
            qTokenStrideElements: UInt32(fixture.qStride),
            oTokenStrideElements: UInt32(fixture.oStride),
            scale: fixture.scale,
            bidirectionalBlock: fixture.bidirectionalBlock.map {
                UInt32($0.lowerBound)..<UInt32($0.upperBound)
            })

        let cb = ctx.queue.makeCommandBuffer()!
        try prefill.encodeCausal(commandBuffer: cb,
                             q: qBuf,
                             qOffset: qPrefix * MemoryLayout<Float16>.size,
                             k: kBuf,
                             kOffset: kPrefix * MemoryLayout<Float16>.size,
                             v: vBuf,
                             vOffset: vPrefix * MemoryLayout<Float16>.size,
                             out: outBuf,
                             outOffset: oPrefix * MemoryLayout<Float16>.size,
                             params: params,
                             kvRingCapacity: kvRingCapacity,
                             path: path)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.error == nil)
        #expect((prefill.flashDispatchCount == 1) == flash,
                "flash=\(flash) but flash dispatches=\(prefill.flashDispatchCount)")

        let out = Fp16Buffer.read(outBuf, count: outCount)
        var compact = [Float](repeating: 0, count: fixture.chunk * fixture.qHeads * fixture.headDim)
        for t in 0..<fixture.chunk {
            for h in 0..<fixture.qHeads {
                for d in 0..<fixture.headDim {
                    compact[(t * fixture.qHeads + h) * fixture.headDim + d] =
                        out[oPrefix + t * fixture.oStride + h * fixture.headDim + d]
                }
            }
        }
        return compact
    }



}
