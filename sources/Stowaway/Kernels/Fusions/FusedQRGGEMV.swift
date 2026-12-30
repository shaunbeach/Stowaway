import Foundation
import Metal

/// Fused INT4 GEMV for Inkling 2 Mini's query (Q), relative (R), and attention-gate (G)
/// projections, which all share `qInBuf` as input. Dispatches 816 threadgroups in a single
/// kernel launch to maximize GPU occupancy and eliminate redundant input activation reads.
final class FusedQRGGEMV {
    private struct Shape: Hashable {
        var qRows: UInt32
        var rRows: UInt32
        var gRows: UInt32
        var n: UInt32
    }

    private let pso: MTLComputePipelineState
    private let specializedPSOs: [Shape: MTLComputePipelineState]

    private static let realDecodeShapes: [Shape] = [
        Shape(qRows: 3072, rRows: 384, gRows: 3072, n: 2304),
    ]

    init(context: MetalContext) throws {
        self.pso = try context.pipeline("dequant_int4_qrg_gemv_simd",
                                        constants: [],
                                        maxTotalThreadsPerThreadgroup: 512)
        var variants: [Shape: MTLComputePipelineState] = [:]
        for shape in Self.realDecodeShapes {
            variants[shape] = try context.pipeline(
                "dequant_int4_qrg_gemv_simd",
                constants: [
                    MetalFunctionConstant(index: 32, value: .uint32(shape.qRows)),
                    MetalFunctionConstant(index: 33, value: .uint32(shape.rRows)),
                    MetalFunctionConstant(index: 34, value: .uint32(shape.gRows)),
                    MetalFunctionConstant(index: 35, value: .uint32(shape.n)),
                    MetalFunctionConstant(index: 36, value: .bool(true)),
                ],
                maxTotalThreadsPerThreadgroup: 512)
        }
        self.specializedPSOs = variants
    }

    func encode(commandBuffer: MTLCommandBuffer,
                qWeights: MTLBuffer, qWeightsOffset: Int = 0,
                qScales: MTLBuffer, qScalesOffset: Int = 0,
                qBiases: MTLBuffer, qBiasesOffset: Int = 0,
                rWeights: MTLBuffer, rWeightsOffset: Int = 0,
                rScales: MTLBuffer, rScalesOffset: Int = 0,
                rBiases: MTLBuffer, rBiasesOffset: Int = 0,
                gWeights: MTLBuffer, gWeightsOffset: Int = 0,
                gScales: MTLBuffer, gScalesOffset: Int = 0,
                gBiases: MTLBuffer, gBiasesOffset: Int = 0,
                x: MTLBuffer, xOffset: Int = 0,
                qOut: MTLBuffer, qOutOffset: Int = 0,
                rOut: MTLBuffer, rOutOffset: Int = 0,
                gOut: MTLBuffer, gOutOffset: Int = 0,
                qRows: UInt32,
                rRows: UInt32,
                gRows: UInt32,
                n: UInt32) throws {
        precondition(n % UInt32(Quantization.groupSize) == 0,
                     "N must be a multiple of \(Quantization.groupSize)")
        precondition(qWeightsOffset % 2 == 0 &&
                     rWeightsOffset % 2 == 0 &&
                     gWeightsOffset % 2 == 0,
                     "FusedQRGGEMV needs 2-aligned weights offsets")
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandEncoderFailed
        }
        let shape = Shape(qRows: qRows, rRows: rRows, gRows: gRows, n: n)
        enc.setComputePipelineState(specializedPSOs[shape] ?? pso)
        enc.setBuffer(qWeights, offset: qWeightsOffset, index: 0)
        enc.setBuffer(qScales, offset: qScalesOffset, index: 1)
        enc.setBuffer(qBiases, offset: qBiasesOffset, index: 2)
        enc.setBuffer(rWeights, offset: rWeightsOffset, index: 3)
        enc.setBuffer(rScales, offset: rScalesOffset, index: 4)
        enc.setBuffer(rBiases, offset: rBiasesOffset, index: 5)
        enc.setBuffer(gWeights, offset: gWeightsOffset, index: 6)
        enc.setBuffer(gScales, offset: gScalesOffset, index: 7)
        enc.setBuffer(gBiases, offset: gBiasesOffset, index: 8)
        enc.setBuffer(x, offset: xOffset, index: 9)
        enc.setBuffer(qOut, offset: qOutOffset, index: 10)
        enc.setBuffer(rOut, offset: rOutOffset, index: 11)
        enc.setBuffer(gOut, offset: gOutOffset, index: 12)
        var qVar = qRows
        var rVar = rRows
        var gVar = gRows
        var nVar = n
        enc.setBytes(&qVar, length: MemoryLayout<UInt32>.size, index: 13)
        enc.setBytes(&rVar, length: MemoryLayout<UInt32>.size, index: 14)
        enc.setBytes(&gVar, length: MemoryLayout<UInt32>.size, index: 15)
        enc.setBytes(&nVar, length: MemoryLayout<UInt32>.size, index: 16)
        let totalRows = Int(qRows + rRows + gRows)
        enc.dispatchThreadgroups(MTLSize(width: (totalRows + 7) / 8,
                                         height: 1,
                                         depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256,
                                                                 height: 1,
                                                                 depth: 1))
        enc.endEncoding()
    }
}
