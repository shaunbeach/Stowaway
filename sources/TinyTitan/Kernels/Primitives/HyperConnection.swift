import Foundation
import Metal

/// Qwen3.8-Flash-Next's Gated Residual ("hyper-connections").
///
/// The residual is `streams` parallel copies of `dim` (4 x 2560 in
/// production), carried that wide for the whole stack. Every sublayer reads a
/// single `dim`-wide vector out of it through a learned gate and writes its
/// output back into every stream through another:
///
///     normed = groupedRMSNorm(streams, hcNorm)         // per-stream slices
///     mix    = sigmoid(Wup @ silu(Wdown @ normed / S)) // S = stream count
///     input  = mean over streams of mix * normed       // -> dim
///     ... block runs on `input`, producing `blockOut` ...
///     inject = 2 * sigmoid(Winj @ normed / S)          // -> S
///     streams += blockOut (x) inject                   // outer product
///
/// Composition rather than new kernels: the three projections are ordinary
/// INT4 affine GEMVs, and only the two stream-axis steps needed writing. The
/// model-level mixer that collapses the streams before `lm_head` is the same
/// read path with no inject, so `encodeRead` serves both.
///
/// Scratch is owned per instance and sized once; `encodeRead` must complete
/// before `encodeWrite` reuses `normed`, which the caller gets for free by
/// encoding the block between them on the same command buffer.
final class HyperConnection {
    let dim: Int
    let streams: Int
    let lowRank: Int
    /// The gates' slot width. The fused kernels come in int4 and int8 twins
    /// (Qwen4's gates are 8-bit); each mirrors the composed GEMV of its width.
    let weightBits: Int

    private let rms: RMSNorm
    private let gemv: SlotGEMV
    private let elementwise: Elementwise
    /// Fused decode gates: three dispatches for read+write instead of seven.
    /// Optional because a kernel may fail to build; a promoted (bf16) gate
    /// falls back to the composed path. The int8 twins match the composed
    /// path's default 8-bit GEMV (`dequant_int8_gemv_vec`), not the generic
    /// one `TINYTITAN_INT8_GEMV=affine` selects.
    private let psoReadPhase1: MTLComputePipelineState?
    private let psoReadPhase2: MTLComputePipelineState?
    private let psoInject: MTLComputePipelineState?
    private let psoReadPhase1Rows: MTLComputePipelineState?
    private let psoReadPhase2Rows: MTLComputePipelineState?
    private let psoInjectRows: MTLComputePipelineState?
    private let psoInjectBF16: MTLComputePipelineState?

    /// [streams * dim] normalized residual, shared by the read gate, the
    /// stream reduction, and the write gate.
    let normed: MTLBuffer
    /// [lowRank] down-projection, then its silu in place.
    private let lowRankScratch: MTLBuffer
    /// [streams * dim] read gate.
    private let mixScratch: MTLBuffer
    /// [streams] write gate.
    private let injectScratch: MTLBuffer

    /// The 1/S that appears inside both nonlinearities. It cannot be folded
    /// out afterwards: silu(x/S) != silu(x)/S.
    private var gateInputScale: Float { 1.0 / Float(streams) }

    /// Rows the scratch is sized for. One for decode; a prefill chunk needs
    /// the whole chunk resident, because the write gate consumes the
    /// `normed` its matching read produced and the block runs in between.
    let maxRows: Int

    init(context: MetalContext, dim: Int, streams: Int, lowRank: Int,
         maxRows: Int = 1, weightBits: Int = 4) throws {
        precondition(dim > 0 && streams > 0 && lowRank > 0 && maxRows > 0)
        self.maxRows = maxRows
        self.dim = dim
        self.streams = streams
        self.lowRank = lowRank
        self.weightBits = weightBits
        self.rms = try RMSNorm(context: context)
        self.gemv = try SlotGEMV(context: context, weightBits: weightBits)
        self.elementwise = try Elementwise(context: context)
        let width = weightBits == 8 ? "int8" : "int4"
        self.psoReadPhase1 = try? context.pipeline("hc_read_phase1_\(width)")
        self.psoReadPhase2 = try? context.pipeline("hc_read_phase2_\(width)")
        self.psoInject = try? context.pipeline("hc_inject_\(width)")
        if Self.rowsLayout {
            self.psoReadPhase1Rows = try? context.pipeline("hc_read_phase1_rows_\(width)")
            self.psoReadPhase2Rows = try? context.pipeline("hc_read_phase2_rows_\(width)")
            self.psoInjectRows = try? context.pipeline("hc_inject_rows_\(width)")
            self.psoInjectBF16 = try? context.pipeline("hc_inject_rows_bf16")
        } else {
            self.psoReadPhase1Rows = nil
            self.psoReadPhase2Rows = nil
            self.psoInjectRows = nil
            self.psoInjectBF16 = nil
        }
        let wide = dim * streams * maxRows * MemoryLayout<Float16>.stride
        guard let normed = context.device.makeBuffer(
                  length: wide, options: .storageModeShared),
              let mix = context.device.makeBuffer(
                  length: wide, options: .storageModeShared),
              let low = context.device.makeBuffer(
                  length: lowRank * maxRows * MemoryLayout<Float16>.stride,
                  options: .storageModeShared),
              let inject = context.device.makeBuffer(
                  length: max(streams * maxRows, 8) * MemoryLayout<Float16>.stride,
                  options: .storageModeShared) else {
            throw MetalError.bufferAllocationFailed("HyperConnection scratch")
        }
        self.normed = normed
        self.mixScratch = mix
        self.lowRankScratch = low
        self.injectScratch = inject
    }

    /// Weight set for one gate. All three are INT4 affine with the usual
    /// scales/biases companions.
    struct Weights {
        let weights: MTLBuffer
        let weightsOffset: Int
        let scales: MTLBuffer
        let scalesOffset: Int
        let biases: MTLBuffer
        let biasesOffset: Int
        /// The tensor's own dtype, not the slot's. A promoted family is kept
        /// at the checkpoint's bf16 inside an otherwise-quantized slot, and
        /// scales/biases are then absent.
        let isBF16: Bool

        init(weights: MTLBuffer, weightsOffset: Int = 0,
             scales: MTLBuffer, scalesOffset: Int = 0,
             biases: MTLBuffer, biasesOffset: Int = 0,
             isBF16: Bool = false) {
            self.weights = weights
            self.weightsOffset = weightsOffset
            self.scales = scales
            self.scalesOffset = scalesOffset
            self.biases = biases
            self.biasesOffset = biasesOffset
            self.isBF16 = isBF16
        }
    }

    /// Normalize the residual and gate it down to the block's input vector.
    /// Leaves `normed` populated for the matching `encodeWrite`.
    /// A batched GEMM the caller supplies, so this type stays free of the
    /// runner's projection-dispatch policy: `(commandBuffer, weights, x, y,
    /// rows, columns, tokens)`.
    typealias BatchedProjection = (MTLCommandBuffer, Weights, MTLBuffer,
                                   MTLBuffer, Int, Int, Int) throws -> Void

    /// Residual -> block input for a whole prefill chunk.
    ///
    /// Identical arithmetic to `encodeRead`, with every stage taking `tokens`
    /// rows and the three projections going through `project` rather than a
    /// per-row GEMV. The residual is `[tokens, streams, dim]`, so a token's
    /// streams stay contiguous and the grouped norm indexes the same way it
    /// does for one token.
    func encodeReadRows(commandBuffer: MTLCommandBuffer,
                        streamsBuffer: MTLBuffer, streamsOffset: Int = 0,
                        hcNorm: MTLBuffer, hcNormOffset: Int = 0,
                        down: Weights, up: Weights,
                        blockInput: MTLBuffer, blockInputOffset: Int = 0,
                        tokens: Int, eps: Float,
                        project: BatchedProjection) throws {
        precondition(tokens <= maxRows,
                     "HyperConnection scratch holds \(maxRows) rows, asked for \(tokens)")
        let wide = dim * streams
        try rms.encodeBF16WGrouped(commandBuffer: commandBuffer,
                                   x: streamsBuffer, xOffset: streamsOffset,
                                   weight: hcNorm, weightOffset: hcNormOffset,
                                   out: normed,
                                   groupDim: UInt32(dim), numGroups: streams,
                                   eps: eps, tokens: tokens)
        try project(commandBuffer, down, normed, lowRankScratch,
                    lowRank, wide, tokens)
        try elementwise.encodeSilu(commandBuffer: commandBuffer,
                                   x: lowRankScratch, out: lowRankScratch,
                                   count: lowRank * tokens,
                                   inScale: gateInputScale)
        try project(commandBuffer, up, lowRankScratch, mixScratch,
                    wide, lowRank, tokens)
        try elementwise.encodeHCMixReduce(commandBuffer: commandBuffer,
                                          mix: mixScratch, normed: normed,
                                          out: blockInput,
                                          outOffset: blockInputOffset,
                                          dim: dim, streams: streams,
                                          tokens: tokens, inScale: 1)
    }

    /// Block output -> residual for a whole prefill chunk. Consumes the
    /// `normed` the matching `encodeReadRows` left behind, so the two must
    /// bracket exactly one block over the same rows.
    func encodeWriteRows(commandBuffer: MTLCommandBuffer,
                         streamsBuffer: MTLBuffer, streamsOffset: Int = 0,
                         inject: Weights,
                         blockOut: MTLBuffer, blockOutOffset: Int = 0,
                         tokens: Int,
                         project: BatchedProjection) throws {
        precondition(tokens <= maxRows,
                     "HyperConnection scratch holds \(maxRows) rows, asked for \(tokens)")
        try project(commandBuffer, inject, normed, injectScratch,
                    streams, dim * streams, tokens)
        try elementwise.encodeHCInject(commandBuffer: commandBuffer,
                                       streams: streamsBuffer,
                                       streamsOffset: streamsOffset,
                                       blockOut: blockOut,
                                       blockOutOffset: blockOutOffset,
                                       inject: injectScratch,
                                       dim: dim, streamCount: streams,
                                       tokens: tokens, inScale: gateInputScale)
    }

    func encodeRead(commandBuffer: MTLCommandBuffer,
                    streamsBuffer: MTLBuffer, streamsOffset: Int = 0,
                    hcNorm: MTLBuffer, hcNormOffset: Int = 0,
                    down: Weights, up: Weights,
                    blockInput: MTLBuffer, blockInputOffset: Int = 0,
                    eps: Float) throws {
        let wide = dim * streams
        try rms.encodeBF16WGrouped(commandBuffer: commandBuffer,
                                   x: streamsBuffer, xOffset: streamsOffset,
                                   weight: hcNorm, weightOffset: hcNormOffset,
                                   out: normed,
                                   groupDim: UInt32(dim), numGroups: streams,
                                   eps: eps)
        try gemv.encode(commandBuffer: commandBuffer,
                        weights: down.weights, weightsOffset: down.weightsOffset,
                        scales: down.scales, scalesOffset: down.scalesOffset,
                        biases: down.biases, biasesOffset: down.biasesOffset,
                        x: normed, y: lowRankScratch,
                        m: UInt32(lowRank), n: UInt32(wide),
                        isBF16: down.isBF16)
        try elementwise.encodeSilu(commandBuffer: commandBuffer,
                                   x: lowRankScratch, out: lowRankScratch,
                                   count: lowRank, inScale: gateInputScale)
        try gemv.encode(commandBuffer: commandBuffer,
                        weights: up.weights, weightsOffset: up.weightsOffset,
                        scales: up.scales, scalesOffset: up.scalesOffset,
                        biases: up.biases, biasesOffset: up.biasesOffset,
                        x: lowRankScratch, y: mixScratch,
                        m: UInt32(wide), n: UInt32(lowRank),
                        isBF16: up.isBF16)
        // The read gate is applied inside the reduce, which already reads
        // every element of the mix exactly once.
        try elementwise.encodeHCMixReduce(commandBuffer: commandBuffer,
                                          mix: mixScratch, normed: normed,
                                          out: blockInput,
                                          outOffset: blockInputOffset,
                                          dim: dim, streams: streams,
                                          inScale: 1)
    }

    /// Inject the block's output back into every stream. Consumes the `normed`
    /// left by the matching `encodeRead`, so the two must bracket one block.
    func encodeWrite(commandBuffer: MTLCommandBuffer,
                     streamsBuffer: MTLBuffer, streamsOffset: Int = 0,
                     inject: Weights,
                     blockOut: MTLBuffer, blockOutOffset: Int = 0) throws {
        try gemv.encode(commandBuffer: commandBuffer,
                        weights: inject.weights, weightsOffset: inject.weightsOffset,
                        scales: inject.scales, scalesOffset: inject.scalesOffset,
                        biases: inject.biases, biasesOffset: inject.biasesOffset,
                        x: normed, y: injectScratch,
                        m: UInt32(streams), n: UInt32(dim * streams),
                        isBF16: inject.isBF16)
        // The write gate, 2 * sigmoid(...), opens to twice the read gate's
        // range so a stream can amplify a block rather than only attenuate it.
        // It is applied inside the inject rather than in its own dispatch.
        try elementwise.encodeHCInject(commandBuffer: commandBuffer,
                                       streams: streamsBuffer,
                                       streamsOffset: streamsOffset,
                                       blockOut: blockOut,
                                       blockOutOffset: blockOutOffset,
                                       inject: injectScratch,
                                       dim: dim, streamCount: streams,
                                       inScale: gateInputScale)
    }

    /// Whether the fused decode kernels can serve these gates: int4 weights,
    /// a single row, and the threadgroup-memory bound of the phase-1 kernel.
    ///
    /// **The phase-1 half of this is currently never true.**
    /// `hc_read_phase1_int4` declares two simultaneously live threadgroup arrays
    /// of `kHCMaxWide` (10,240) halves — `nrm` and `xs` — which is 40,992 bytes
    /// against Apple's 32,768-byte `maxThreadgroupMemoryLength`.
    /// `makeComputePipelineState` throws at init, `try?` stores nil, and this
    /// returns false, so the composed three-dispatch read path always runs and
    /// the `dim * streams <= 10_240` clause below is unreachable in practice.
    ///
    /// The clause is left as written because it is the correct *bound*; the fix
    /// belongs on the kernel side, where staging one array instead of two
    /// (reading the second vector from device memory) brings the kernel under
    /// the limit and makes the clause live again. Until then, no measurement of
    /// the fused read path has measured anything, and `hc_inject_int4` — 32
    /// bytes of threadgroup memory — is the only one of the two that can build.
    /// Widths with fused kernels. The 8-bit twins read x as half4 like
    /// `dequant_int8_gemv_vec`, the kernel the composed path runs for them.
    static let fusedWidths: Set<Int> = [4, 8]

    func canFuseRead(down: Weights, up: Weights) -> Bool {
        psoReadPhase1 != nil && psoReadPhase2 != nil && Self.fusedWidths.contains(weightBits)
            && !down.isBF16 && !up.isBF16
            && dim * streams <= 10_240 && dim * streams % 64 == 0
            && lowRank % 64 == 0 && 8 % streams == 0
    }

    func canFuseWrite(inject: Weights) -> Bool {
        let kernel = inject.isBF16 ? psoInjectBF16 : (psoInjectRows ?? psoInject)
        return kernel != nil && Self.fusedWidths.contains(weightBits) && streams <= 8
            && dim * streams % 64 == 0 && (dim * streams) % 256 == 0
    }

    /// `TINYTITAN_HC_ROWS=0` dispatches the fused gates one row a simdgroup
    /// per threadgroup, as before 2026-12-04 (and has no bf16 inject, so a
    /// bf16 write gate goes back to the composed path). Same bits either way.
    static let rowsLayout = ProcessInfo.processInfo.environment["TINYTITAN_HC_ROWS"] != "0"
    /// The row-layout factors: rows a phase-1 simdgroup takes
    /// (`TINYTITAN_HC_P1_ROWS`), passes a phase-2 simdgroup makes
    /// (`TINYTITAN_HC_P2_STEPS`, at most 8) and stream elements an inject
    /// thread updates (`TINYTITAN_HC_INJ`). Any value gives the same bits.
    ///
    /// Measured on the Qwen4 GGUF install (M4 Air, warm document, HotRod,
    /// split kernel timing, GPU ms a token for the attention / MLP entry
    /// read): one row a simdgroup as before 3.10-3.23 / 3.30-3.36; rows 1
    /// with the single-pass norm 3.26-3.32 / 3.45-3.55; rows 2 3.04-3.14 /
    /// 3.10-3.22; rows 4 with 8 passes 3.49-3.62 / 3.72-3.84; rows 2 with 2
    /// passes 2.97-3.01 / 3.01-3.06, the default. Inject (bf16 on GGUF, the
    /// composed path before): 1.78-1.83 -> 1.36-1.38 at one element a thread
    /// (32 threadgroups), 1.38-1.42 at four.
    static func layoutFactor(_ name: String, default value: Int, max: Int) -> Int {
        guard let v = ProcessInfo.processInfo.environment[name].flatMap(Int.init), v >= 1 else { return value }
        return min(v, max)
    }
    static let phase1RowsPerSG = layoutFactor("TINYTITAN_HC_P1_ROWS", default: 2, max: 32)
    static let phase2Steps = layoutFactor("TINYTITAN_HC_P2_STEPS", default: 2, max: 8)
    static let injectPerThread = layoutFactor("TINYTITAN_HC_INJ", default: 1, max: 32)
    /// This instance's layout (tests compare several on one instance).
    var layout = (p1Rows: HyperConnection.phase1RowsPerSG, p2Steps: HyperConnection.phase2Steps,
                  injectPerThread: HyperConnection.injectPerThread)

    /// Same result as `encodeRead` in two dispatches. See fused.metal for the
    /// rounding points reproduced.
    func encodeReadFused(commandBuffer: MTLCommandBuffer,
                         streamsBuffer: MTLBuffer, streamsOffset: Int = 0,
                         hcNorm: MTLBuffer, hcNormOffset: Int = 0,
                         down: Weights, up: Weights,
                         blockInput: MTLBuffer, blockInputOffset: Int = 0,
                         eps: Float) throws {
        let rows = psoReadPhase1Rows != nil && psoReadPhase2Rows != nil
        guard let p1 = rows ? psoReadPhase1Rows : psoReadPhase1,
              let p2 = rows ? psoReadPhase2Rows : psoReadPhase2 else {
            throw MetalError.noDevice
        }
        var d = UInt32(dim), s = UInt32(streams), r = UInt32(lowRank)
        var e = eps, inScale = gateInputScale
        guard let enc1 = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.noDevice }
        enc1.setComputePipelineState(p1)
        enc1.setBuffer(streamsBuffer, offset: streamsOffset, index: 0)
        enc1.setBuffer(hcNorm, offset: hcNormOffset, index: 1)
        enc1.setBuffer(down.weights, offset: down.weightsOffset, index: 2)
        enc1.setBuffer(down.scales, offset: down.scalesOffset, index: 3)
        enc1.setBuffer(down.biases, offset: down.biasesOffset, index: 4)
        enc1.setBuffer(normed, offset: 0, index: 5)
        enc1.setBuffer(lowRankScratch, offset: 0, index: 6)
        enc1.setBytes(&d, length: 4, index: 7)
        enc1.setBytes(&s, length: 4, index: 8)
        enc1.setBytes(&r, length: 4, index: 9)
        enc1.setBytes(&e, length: 4, index: 10)
        enc1.setBytes(&inScale, length: 4, index: 11)
        var rowsPerSG = UInt32(layout.p1Rows)
        if rows { enc1.setBytes(&rowsPerSG, length: 4, index: 12) }
        let rowsPerGroup = rows ? 8 * layout.p1Rows : 8
        enc1.dispatchThreadgroups(MTLSize(width: (lowRank + rowsPerGroup - 1) / rowsPerGroup,
                                          height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc1.endEncoding()
        guard let enc2 = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.noDevice }
        enc2.setComputePipelineState(p2)
        enc2.setBuffer(up.weights, offset: up.weightsOffset, index: 0)
        enc2.setBuffer(up.scales, offset: up.scalesOffset, index: 1)
        enc2.setBuffer(up.biases, offset: up.biasesOffset, index: 2)
        enc2.setBuffer(lowRankScratch, offset: 0, index: 3)
        enc2.setBuffer(normed, offset: 0, index: 4)
        enc2.setBuffer(blockInput, offset: blockInputOffset, index: 5)
        enc2.setBytes(&d, length: 4, index: 6)
        enc2.setBytes(&s, length: 4, index: 7)
        enc2.setBytes(&r, length: 4, index: 8)
        var steps = UInt32(min(layout.p2Steps, 8))
        if rows { enc2.setBytes(&steps, length: 4, index: 9) }
        let dPer = (8 / streams) * (rows ? Int(steps) : 1)
        enc2.dispatchThreadgroups(MTLSize(width: (dim + dPer - 1) / dPer, height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc2.endEncoding()
    }

    /// Same result as `encodeWrite` in one dispatch.
    func encodeWriteFused(commandBuffer: MTLCommandBuffer,
                          streamsBuffer: MTLBuffer, streamsOffset: Int = 0,
                          inject: Weights,
                          blockOut: MTLBuffer, blockOutOffset: Int = 0) throws {
        guard let p = inject.isBF16 ? psoInjectBF16 : (psoInjectRows ?? psoInject) else {
            throw MetalError.noDevice
        }
        let rowsKernel = inject.isBF16 || psoInjectRows != nil
        let perGroup = rowsKernel ? 256 * layout.injectPerThread : 256
        var perThread = UInt32(layout.injectPerThread)
        var d = UInt32(dim), s = UInt32(streams), inScale = gateInputScale
        guard let enc = commandBuffer.makeComputeCommandEncoder() else { throw MetalError.noDevice }
        enc.setComputePipelineState(p)
        enc.setBuffer(streamsBuffer, offset: streamsOffset, index: 0)
        enc.setBuffer(normed, offset: 0, index: 1)
        enc.setBuffer(inject.weights, offset: inject.weightsOffset, index: 2)
        enc.setBuffer(inject.scales, offset: inject.scalesOffset, index: 3)
        enc.setBuffer(inject.biases, offset: inject.biasesOffset, index: 4)
        enc.setBuffer(blockOut, offset: blockOutOffset, index: 5)
        enc.setBytes(&d, length: 4, index: 6)
        enc.setBytes(&s, length: 4, index: 7)
        enc.setBytes(&inScale, length: 4, index: 8)
        if rowsKernel { enc.setBytes(&perThread, length: 4, index: 9) }
        enc.dispatchThreadgroups(MTLSize(width: (dim * streams + perGroup - 1) / perGroup,
                                         height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

}
