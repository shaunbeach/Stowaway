import Foundation
import Metal

/// LFM2's double-gated short convolution: the gating and the causal
/// depthwise conv between the block's `in_proj` and `out_proj` GEMVs.
/// See `shortconv.metal` for the arithmetic.
final class ShortConv {
    private let decodePSO: MTLComputePipelineState

    private let prefillPSO: MTLComputePipelineState

    init(context: MetalContext) throws {
        self.decodePSO = try context.pipeline("shortconv_decode")
        self.prefillPSO = try context.pipeline("shortconv_prefill")
    }

    /// A chunk of `tokens` rows: `bcx` is `[tokens, 3 * d]`, `out` gets
    /// `[tokens, outStride]`; the state advances by the whole chunk.
    func encodePrefill(commandBuffer: MTLCommandBuffer,
                       bcx: MTLBuffer,
                       kernel: TensorView,
                       state: (buffer: MTLBuffer, offset: Int),
                       out: MTLBuffer, outStride: Int,
                       d: Int, kernelSize: Int, tokens: Int) throws {
        precondition(kernel.dtype == 1, "short-conv kernel must be bf16")
        precondition(kernelSize >= 1 && kernelSize <= 8, "kernel size must be 1...8")
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        var dim = UInt32(d), k = UInt32(kernelSize), t = UInt32(tokens), stride = UInt32(outStride)
        encoder.setComputePipelineState(prefillPSO)
        encoder.setBuffer(bcx, offset: 0, index: 0)
        encoder.setBuffer(kernel.buffer, offset: Int(kernel.offset), index: 1)
        encoder.setBuffer(state.buffer, offset: state.offset, index: 2)
        encoder.setBuffer(out, offset: 0, index: 3)
        encoder.setBytes(&dim, length: 4, index: 4)
        encoder.setBytes(&k, length: 4, index: 5)
        encoder.setBytes(&t, length: 4, index: 6)
        encoder.setBytes(&stride, length: 4, index: 7)
        let width = min(256, prefillPSO.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(MTLSize(width: d, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.endEncoding()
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
