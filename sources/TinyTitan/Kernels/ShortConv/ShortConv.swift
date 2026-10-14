import Foundation
import Metal

/// LFM2's double-gated short convolution: the gating and the causal
/// depthwise conv between the block's `in_proj` and `out_proj` GEMVs.
/// See `shortconv.metal` for the arithmetic.
final class ShortConv {
    private let decodePSO: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.decodePSO = try context.pipeline("shortconv_decode")
    }

    /// One decode step. `bcx` is the `[3 * d]` in_proj output (B, C, x),
    /// `state` the sequence's `[kernel - 1, d]` fp32 tail, advanced in place.
    func encodeDecode(commandBuffer: MTLCommandBuffer,
                      bcx: MTLBuffer,
                      kernel: TensorView,
                      state: (buffer: MTLBuffer, offset: Int),
                      out: MTLBuffer,
                      d: Int, kernelSize: Int) throws {
        precondition(kernel.dtype == 1, "short-conv kernel must be bf16")
        precondition(bcx.length >= 3 * d * MemoryLayout<Float16>.stride)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        var dim = UInt32(d)
        var k = UInt32(kernelSize)
        encoder.setComputePipelineState(decodePSO)
        encoder.setBuffer(bcx, offset: 0, index: 0)
        encoder.setBuffer(kernel.buffer, offset: Int(kernel.offset), index: 1)
        encoder.setBuffer(state.buffer, offset: state.offset, index: 2)
        encoder.setBuffer(out, offset: 0, index: 3)
        encoder.setBytes(&dim, length: MemoryLayout<UInt32>.stride, index: 4)
        encoder.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: 5)
        let width = min(256, decodePSO.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(MTLSize(width: d, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.endEncoding()
    }
}
