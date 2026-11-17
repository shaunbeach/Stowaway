import Metal
import Foundation

/// Manifold Hyper-Connections (mHC) kernels for Maxwell-V1-Flash.
///
/// Implements the 4-stream residual geometry:
/// 1. `encodeComputeMappings`: computes Euclidean norm, 24-channel linear projection,
///    sigmoid scalings for `h_pre` and `h_post`, and 20-iteration Sinkhorn-Knopp doubly
///    stochastic projection for `h_res` (4x4).
/// 2. `encodeAggregate`: contracts 4 residual streams down to 1 hidden vector (dim 2048)
///    using `h_pre`.
/// 3. `encodeExpandAndMix`: computes `h_res^T @ residual + h_post * layer_output`, mixing
///    and expanding back into the 4 residual streams (dim 8192).
/// 4. `encodeHCHeadWeights`: computes learned contraction weights for the output HCHead.
public final class MHCKernels {
    private let psoComputeMappingsBF16: MTLComputePipelineState
    private let psoComputeMappingsFP16: MTLComputePipelineState
    private let psoAggregate: MTLComputePipelineState
    private let psoExpandAndMix: MTLComputePipelineState
    private let psoHCHeadWeightsBF16: MTLComputePipelineState
    private let psoHCHeadWeightsFP16: MTLComputePipelineState

    public init(context: MetalContext) throws {
        self.psoComputeMappingsBF16 = try context.pipeline("mhc_compute_mappings_bf16")
        self.psoComputeMappingsFP16 = try context.pipeline("mhc_compute_mappings_fp16")
        self.psoAggregate = try context.pipeline("mhc_aggregate")
        self.psoExpandAndMix = try context.pipeline("mhc_expand_and_mix")
        self.psoHCHeadWeightsBF16 = try context.pipeline("mhc_hc_head_weights_bf16")
        self.psoHCHeadWeightsFP16 = try context.pipeline("mhc_hc_head_weights_fp16")
    }

    /// Computes h_pre [T, 4], h_post [T, 4], h_res [T, 4, 4] from x [T, 8192].
    public func encodeComputeMappings(
        commandBuffer: MTLCommandBuffer,
        x: MTLBuffer, xOffset: Int = 0,
        mappingProj: MTLBuffer, mappingProjOffset: Int = 0, isBF16: Bool = true,
        alpha: MTLBuffer, alphaOffset: Int = 0,
        bias: MTLBuffer, biasOffset: Int = 0,
        outHPre: MTLBuffer, outHPreOffset: Int = 0,
        outHPost: MTLBuffer, outHPostOffset: Int = 0,
        outHRes: MTLBuffer, outHResOffset: Int = 0,
        tokens: Int = 1,
        sinkhornIterations: Int = 20,
        eps: Float = 1e-6
    ) throws {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(isBF16 ? psoComputeMappingsBF16 : psoComputeMappingsFP16)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(mappingProj, offset: mappingProjOffset, index: 1)
        encoder.setBuffer(alpha, offset: alphaOffset, index: 2)
        encoder.setBuffer(bias, offset: biasOffset, index: 3)
        encoder.setBuffer(outHPre, offset: outHPreOffset, index: 4)
        encoder.setBuffer(outHPost, offset: outHPostOffset, index: 5)
        encoder.setBuffer(outHRes, offset: outHResOffset, index: 6)
        var iters = UInt32(sinkhornIterations)
        var epsilon = eps
        encoder.setBytes(&iters, length: MemoryLayout<UInt32>.stride, index: 7)
        encoder.setBytes(&epsilon, length: MemoryLayout<Float>.stride, index: 8)

        encoder.dispatchThreadgroups(
            MTLSize(width: tokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Aggregates x [T, 8192] to out [T, 2048] using h_pre [T, 4].
    public func encodeAggregate(
        commandBuffer: MTLCommandBuffer,
        x: MTLBuffer, xOffset: Int = 0,
        hPre: MTLBuffer, hPreOffset: Int = 0,
        out: MTLBuffer, outOffset: Int = 0,
        tokens: Int = 1
    ) throws {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(psoAggregate)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(hPre, offset: hPreOffset, index: 1)
        encoder.setBuffer(out, offset: outOffset, index: 2)
        var t = UInt32(tokens)
        encoder.setBytes(&t, length: MemoryLayout<UInt32>.stride, index: 3)

        let totalThreads = 2048 * tokens
        let threadsPerGroup = min(totalThreads, 256)
        let groups = (totalThreads + threadsPerGroup - 1) / threadsPerGroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Expands and mixes: layerOut [T, 2048] and residual [T, 8192] -> residualOut [T, 8192].
    public func encodeExpandAndMix(
        commandBuffer: MTLCommandBuffer,
        layerOut: MTLBuffer, layerOutOffset: Int = 0,
        residualIn: MTLBuffer, residualInOffset: Int = 0,
        hPost: MTLBuffer, hPostOffset: Int = 0,
        hRes: MTLBuffer, hResOffset: Int = 0,
        residualOut: MTLBuffer, residualOutOffset: Int = 0,
        tokens: Int = 1
    ) throws {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(psoExpandAndMix)
        encoder.setBuffer(layerOut, offset: layerOutOffset, index: 0)
        encoder.setBuffer(residualIn, offset: residualInOffset, index: 1)
        encoder.setBuffer(hPost, offset: hPostOffset, index: 2)
        encoder.setBuffer(hRes, offset: hResOffset, index: 3)
        encoder.setBuffer(residualOut, offset: residualOutOffset, index: 4)
        var t = UInt32(tokens)
        encoder.setBytes(&t, length: MemoryLayout<UInt32>.stride, index: 5)

        let totalThreads = 2048 * tokens
        let threadsPerGroup = min(totalThreads, 256)
        let groups = (totalThreads + threadsPerGroup - 1) / threadsPerGroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Computes HCHead contraction weights [T, 4] from x [T, 8192].
    public func encodeHCHeadWeights(
        commandBuffer: MTLCommandBuffer,
        x: MTLBuffer, xOffset: Int = 0,
        headFn: MTLBuffer, headFnOffset: Int = 0, isBF16: Bool = true,
        headBase: MTLBuffer, headBaseOffset: Int = 0,
        headScale: Float,
        outWeights: MTLBuffer, outWeightsOffset: Int = 0,
        tokens: Int = 1,
        eps: Float = 1e-6
    ) throws {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        encoder.setComputePipelineState(isBF16 ? psoHCHeadWeightsBF16 : psoHCHeadWeightsFP16)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(headFn, offset: headFnOffset, index: 1)
        encoder.setBuffer(headBase, offset: headBaseOffset, index: 2)
        var scale = headScale
        var epsilon = eps
        encoder.setBytes(&scale, length: MemoryLayout<Float>.stride, index: 3)
        encoder.setBuffer(outWeights, offset: outWeightsOffset, index: 4)
        encoder.setBytes(&epsilon, length: MemoryLayout<Float>.stride, index: 5)

        encoder.dispatchThreadgroups(
            MTLSize(width: tokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }
}
