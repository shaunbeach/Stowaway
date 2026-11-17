import Testing
import Foundation
import Metal
@testable import TinyTitan
import TinyTitanValidationSupport

@Suite("Manifold Hyper-Connections Kernels")
struct MHCKernelsTests {
    private static let streams = 4
    private static let dim = 2048
    private static let wide = streams * dim // 8192
    private static let mixDim = 24

    private static func sigmoid(_ x: Float) -> Float {
        1.0 / (1.0 + expf(-x))
    }

    private static func softmax(_ x: [Float]) -> [Float] {
        guard let maxVal = x.max() else { return x }
        let exps = x.map { expf($0 - maxVal) }
        let sum = exps.reduce(0, +)
        return exps.map { $0 / (sum + 1e-12) }
    }

    private static func sinkhorn(_ MInput: [[Float]], iterations: Int, eps: Float = 1e-6) -> [[Float]] {
        var M = MInput.map { row in row.map { $0 + eps } }
        // Col norm
        for j in 0..<4 {
            var csum: Float = eps
            for i in 0..<4 { csum += M[i][j] }
            for i in 0..<4 { M[i][j] /= csum }
        }
        for _ in 1..<iterations {
            // Row norm
            for i in 0..<4 {
                var rsum: Float = eps
                for j in 0..<4 { rsum += M[i][j] }
                for j in 0..<4 { M[i][j] /= rsum }
            }
            // Col norm
            for j in 0..<4 {
                var csum: Float = eps
                for i in 0..<4 { csum += M[i][j] }
                for i in 0..<4 { M[i][j] /= csum }
            }
        }
        return M
    }

    @Test("computeMappings matches CPU reference and satisfies doubly stochastic property")
    func computeMappingsMatchesReference() throws {
        let ctx = try MetalContext()
        let kernels = try MHCKernels(context: ctx)

        var rng = SeedTree(0x42).key("mhc-mappings")
        let x = (0..<Self.wide).map { _ in Float(rng.uniform(-1.0, 1.0)) }
        let mappingProj = (0..<(Self.mixDim * Self.wide)).map { _ in Float(rng.uniform(-0.1, 0.1)) }
        let alpha = (0..<Self.mixDim).map { _ in Float(0.5) }
        let bias = (0..<Self.mixDim).map { _ in Float(rng.uniform(-0.1, 0.1)) }

        let xBuf = try #require(Fp16Buffer.make(ctx.device, values: x))
        let mapBuf = try #require(Fp16Buffer.make(ctx.device, values: mappingProj))
        let alphaBuf = try #require(ctx.device.makeBuffer(bytes: alpha, length: Self.mixDim * 4, options: .storageModeShared))
        let biasBuf = try #require(ctx.device.makeBuffer(bytes: bias, length: Self.mixDim * 4, options: .storageModeShared))

        let outHPre = try #require(Fp16Buffer.make(ctx.device, count: Self.streams))
        let outHPost = try #require(Fp16Buffer.make(ctx.device, count: Self.streams))
        let outHRes = try #require(Fp16Buffer.make(ctx.device, count: Self.streams * Self.streams))

        let cb = try #require(ctx.queue.makeCommandBuffer())
        try kernels.encodeComputeMappings(
            commandBuffer: cb,
            x: xBuf, mappingProj: mapBuf, isBF16: false,
            alpha: alphaBuf, bias: biasBuf,
            outHPre: outHPre, outHPost: outHPost, outHRes: outHRes,
            tokens: 1, sinkhornIterations: 20, eps: 1e-6)
        cb.commit()
        cb.waitUntilCompleted()

        // CPU reference
        let sumSq = x.reduce(0) { $0 + $1 * $1 }
        let norm = sqrtf(sumSq)
        let r = 1.0 / (norm / sqrtf(Float(Self.wide)) + 1e-6)

        var h = [Float](repeating: 0, count: Self.mixDim)
        for row in 0..<Self.mixDim {
            var acc: Float = 0
            for i in 0..<Self.wide {
                acc += mappingProj[row * Self.wide + i] * x[i]
            }
            h[row] = r * acc * alpha[row] + bias[row]
        }

        var refHPre = [Float](repeating: 0, count: Self.streams)
        var refHPost = [Float](repeating: 0, count: Self.streams)
        for s in 0..<Self.streams {
            refHPre[s] = Self.sigmoid(h[s]) + 1e-6
            refHPost[s] = Self.sigmoid(h[Self.streams + s]) * 2.0
        }

        var logitsM = [[Float]](repeating: [Float](repeating: 0, count: 4), count: 4)
        for i in 0..<4 {
            let rowVals = (0..<4).map { h[8 + i * 4 + $0] }
            logitsM[i] = Self.softmax(rowVals)
        }
        let refHResM = Self.sinkhorn(logitsM, iterations: 20, eps: 1e-6)
        var refHResFlat = [Float]()
        for i in 0..<4 {
            for j in 0..<4 {
                refHResFlat.append(refHResM[i][j])
            }
        }

        let gotHPre = Fp16Buffer.read(outHPre, count: Self.streams)
        let gotHPost = Fp16Buffer.read(outHPost, count: Self.streams)
        let gotHRes = Fp16Buffer.read(outHRes, count: Self.streams * Self.streams)

        #expect(RelError.compute(actual: gotHPre, reference: refHPre) < 1e-2)
        #expect(RelError.compute(actual: gotHPost, reference: refHPost) < 1e-2)
        #expect(RelError.compute(actual: gotHRes, reference: refHResFlat) < 1e-2)

        // Verify column sums converge close to 1
        for j in 0..<4 {
            var csum: Float = 0
            for i in 0..<4 { csum += gotHRes[i * 4 + j] }
            #expect(abs(csum - 1.0) < 5e-3)
        }
    }

    @Test("aggregate contracts 4 streams to 1 vector")
    func aggregateMatchesReference() throws {
        let ctx = try MetalContext()
        let kernels = try MHCKernels(context: ctx)

        var rng = SeedTree(0x55).key("mhc-agg")
        let x = (0..<Self.wide).map { _ in Float(rng.uniform(-2.0, 2.0)) }
        let hPre = (0..<Self.streams).map { _ in Float(rng.uniform(0.1, 0.9)) }

        let xBuf = try #require(Fp16Buffer.make(ctx.device, values: x))
        let hPreBuf = try #require(Fp16Buffer.make(ctx.device, values: hPre))
        let outBuf = try #require(Fp16Buffer.make(ctx.device, count: Self.dim))

        let cb = try #require(ctx.queue.makeCommandBuffer())
        try kernels.encodeAggregate(commandBuffer: cb, x: xBuf, hPre: hPreBuf, out: outBuf, tokens: 1)
        cb.commit()
        cb.waitUntilCompleted()

        var ref = [Float](repeating: 0, count: Self.dim)
        for d in 0..<Self.dim {
            var acc: Float = 0
            for s in 0..<Self.streams {
                acc += x[s * Self.dim + d] * hPre[s]
            }
            ref[d] = acc
        }
        let actual = Fp16Buffer.read(outBuf, count: Self.dim)
        #expect(RelError.compute(actual: actual, reference: ref) < 1e-3)
    }

    @Test("expandAndMix expands and mixes streams correctly")
    func expandAndMixMatchesReference() throws {
        let ctx = try MetalContext()
        let kernels = try MHCKernels(context: ctx)

        var rng = SeedTree(0x77).key("mhc-mix")
        let layerOut = (0..<Self.dim).map { _ in Float(rng.uniform(-1.0, 1.0)) }
        let residual = (0..<Self.wide).map { _ in Float(rng.uniform(-2.0, 2.0)) }
        let hPost = (0..<Self.streams).map { _ in Float(rng.uniform(0.1, 1.5)) }
        let hRes = (0..<(Self.streams * Self.streams)).map { _ in Float(rng.uniform(0.1, 0.4)) }

        let lBuf = try #require(Fp16Buffer.make(ctx.device, values: layerOut))
        let rBuf = try #require(Fp16Buffer.make(ctx.device, values: residual))
        let hpBuf = try #require(Fp16Buffer.make(ctx.device, values: hPost))
        let hrBuf = try #require(Fp16Buffer.make(ctx.device, values: hRes))
        let outBuf = try #require(Fp16Buffer.make(ctx.device, count: Self.wide))

        let cb = try #require(ctx.queue.makeCommandBuffer())
        try kernels.encodeExpandAndMix(
            commandBuffer: cb,
            layerOut: lBuf, residualIn: rBuf,
            hPost: hpBuf, hRes: hrBuf,
            residualOut: outBuf, tokens: 1)
        cb.commit()
        cb.waitUntilCompleted()

        var ref = [Float](repeating: 0, count: Self.wide)
        for d in 0..<Self.dim {
            let l = layerOut[d]
            let r0 = residual[d]
            let r1 = residual[Self.dim + d]
            let r2 = residual[2 * Self.dim + d]
            let r3 = residual[3 * Self.dim + d]

            let m0 = hRes[0] * r0 + hRes[4] * r1 + hRes[8] * r2 + hRes[12] * r3
            let m1 = hRes[1] * r0 + hRes[5] * r1 + hRes[9] * r2 + hRes[13] * r3
            let m2 = hRes[2] * r0 + hRes[6] * r1 + hRes[10] * r2 + hRes[14] * r3
            let m3 = hRes[3] * r0 + hRes[7] * r1 + hRes[11] * r2 + hRes[15] * r3

            ref[d] = m0 + hPost[0] * l
            ref[Self.dim + d] = m1 + hPost[1] * l
            ref[2 * Self.dim + d] = m2 + hPost[2] * l
            ref[3 * Self.dim + d] = m3 + hPost[3] * l
        }

        let actual = Fp16Buffer.read(outBuf, count: Self.wide)
        #expect(RelError.compute(actual: actual, reference: ref) < 1e-3)
    }

    @Test("hcHeadWeights matches reference")
    func hcHeadWeightsMatchesReference() throws {
        let ctx = try MetalContext()
        let kernels = try MHCKernels(context: ctx)

        var rng = SeedTree(0x99).key("mhc-head")
        let x = (0..<Self.wide).map { _ in Float(rng.uniform(-2.0, 2.0)) }
        let headFn = (0..<(Self.streams * Self.wide)).map { _ in Float(rng.uniform(-0.1, 0.1)) }
        let headBase = (0..<Self.streams).map { _ in Float(rng.uniform(-0.5, 0.5)) }
        let headScale: Float = 1.25

        let xBuf = try #require(Fp16Buffer.make(ctx.device, values: x))
        let fnBuf = try #require(Fp16Buffer.make(ctx.device, values: headFn))
        let baseBuf = try #require(ctx.device.makeBuffer(bytes: headBase, length: Self.streams * 4, options: .storageModeShared))
        let outBuf = try #require(Fp16Buffer.make(ctx.device, count: Self.streams))

        let cb = try #require(ctx.queue.makeCommandBuffer())
        try kernels.encodeHCHeadWeights(
            commandBuffer: cb,
            x: xBuf, headFn: fnBuf, isBF16: false,
            headBase: baseBuf, headScale: headScale,
            outWeights: outBuf, tokens: 1, eps: 1e-6)
        cb.commit()
        cb.waitUntilCompleted()

        let meanSq = x.reduce(0) { $0 + $1 * $1 } / Float(Self.wide)
        let rsqrtVal = 1.0 / sqrtf(meanSq + 1e-6)

        var ref = [Float](repeating: 0, count: Self.streams)
        for s in 0..<Self.streams {
            var acc: Float = 0
            for i in 0..<Self.wide {
                acc += headFn[s * Self.wide + i] * x[i]
            }
            let mix = acc * rsqrtVal
            let w = Self.sigmoid(mix * headScale + headBase[s]) + 1e-6
            ref[s] = w
        }

        let actual = Fp16Buffer.read(outBuf, count: Self.streams)
        #expect(RelError.compute(actual: actual, reference: ref) < 1e-3)
    }
}
