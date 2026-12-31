import Darwin
import Foundation
import Metal
import StowawayFormat

/// Model-intrinsic cold-boot expert ranking derived from each layer's router
/// gate weights (`||gate.weight[e]||_2`). Used when no persisted warm-start
/// hotness file exists yet so a fresh server boot prewarms the experts with
/// the largest router weight norms instead of starting from an empty cache.
extension Model {
    /// Computes the L2 norm of every row of a `[rows, columns]` router matrix.
    /// Supports BF16 (`dtype == 1`), affine 8-bit (`dtype == 0, weightBits == 8`),
    /// and affine 4-bit (`dtype == 0, weightBits == 4`) with group size 64.
    public static func routerRowL2Norms(weights: UnsafeRawPointer,
                                        scales: UnsafeRawPointer?,
                                        biases: UnsafeRawPointer?,
                                        rows: Int,
                                        columns: Int,
                                        dtype: UInt8,
                                        weightBits: Int) -> [Double] {
        guard rows > 0, columns > 0 else { return [] }
        if dtype == 1 {
            let ptr = weights.assumingMemoryBound(to: UInt16.self)
            var norms = [Double](repeating: 0, count: rows)
            for r in 0..<rows {
                let rowBase = r * columns
                var sumSq = 0.0
                for c in 0..<columns {
                    let w = Double(Quantization.bf16ToFloat(ptr[rowBase + c]))
                    sumSq += w * w
                }
                norms[r] = sumSq.squareRoot()
            }
            return norms
        }
        let groupSize = Quantization.groupSize
        guard columns.isMultiple(of: groupSize),
              let scales, let biases else { return [] }
        let groupsPerRow = columns / groupSize
        let scalePtr = scales.assumingMemoryBound(to: UInt16.self)
        let biasPtr = biases.assumingMemoryBound(to: UInt16.self)
        var norms = [Double](repeating: 0, count: rows)
        if weightBits == 8 {
            let qPtr = weights.assumingMemoryBound(to: UInt8.self)
            for r in 0..<rows {
                let rowBase = r * columns
                let groupBase = r * groupsPerRow
                var sumSq = 0.0
                for g in 0..<groupsPerRow {
                    let s = Double(Quantization.bf16ToFloat(scalePtr[groupBase + g]))
                    let b = Double(Quantization.bf16ToFloat(biasPtr[groupBase + g]))
                    let colBase = rowBase + g * groupSize
                    for k in 0..<groupSize {
                        let w = Double(qPtr[colBase + k]) * s + b
                        sumSq += w * w
                    }
                }
                norms[r] = sumSq.squareRoot()
            }
            return norms
        }
        if weightBits == 4 {
            let qPtr = weights.assumingMemoryBound(to: UInt8.self)
            let bytesPerRow = columns / 2
            let bytesPerGroup = groupSize / 2
            for r in 0..<rows {
                let rowBase = r * bytesPerRow
                let groupBase = r * groupsPerRow
                var sumSq = 0.0
                for g in 0..<groupsPerRow {
                    let s = Double(Quantization.bf16ToFloat(scalePtr[groupBase + g]))
                    let b = Double(Quantization.bf16ToFloat(biasPtr[groupBase + g]))
                    let byteBase = rowBase + g * bytesPerGroup
                    for k in 0..<bytesPerGroup {
                        let packed = qPtr[byteBase + k]
                        let w0 = Double(packed & 0x0F) * s + b
                        let w1 = Double(packed >> 4) * s + b
                        sumSq += w0 * w0 + w1 * w1
                    }
                }
                norms[r] = sumSq.squareRoot()
            }
            return norms
        }
        return []
    }

    /// Ranks expert indices by descending L2 norm, breaking ties by lower ID.
    public static func rankExpertsByL2Norm(_ norms: [Double], limit: Int? = nil) -> [Int] {
        guard !norms.isEmpty else { return [] }
        var order = Array(0..<norms.count)
        order.sort { a, b in
            let na = norms[a], nb = norms[b]
            if na != nb { return na > nb }
            return a < b
        }
        if let limit {
            return Array(order.prefix(max(0, limit)))
        }
        return order
    }

    /// Computes a per-layer warm-start list ranked by `||gate.weight[e]||_2`
    /// (truncated to each layer's active cache slot count). Dense layers and
    /// models without routed experts produce empty per-layer arrays.
    public func routerNormWarmList() -> [[Int]] {
        guard config.numExperts > 0 else {
            return Array(repeating: [], count: config.numLayers)
        }
        let bits = effectiveRouterWeightBits
        return (0..<config.numLayers).map { layer in
            guard !config.layerHasDenseFFN(layer),
                  let view = try? router(layer: layer) else {
                return []
            }
            let rows = Int(view.shape.0)
            let cols = Int(view.shape.1)
            guard rows > 0, cols > 0 else { return [] }
            let base = UnsafeRawPointer(view.buffer.contents())
            let weightsPtr = base.advanced(by: Int(view.offset))
            let scalesPtr: UnsafeRawPointer? = view.dtype == 1
                ? nil : base.advanced(by: Int(view.scaleOffset))
            let biasesPtr: UnsafeRawPointer? = view.dtype == 1
                ? nil : base.advanced(by: Int(view.biasOffset))
            let norms = Self.routerRowL2Norms(
                weights: weightsPtr,
                scales: scalesPtr,
                biases: biasesPtr,
                rows: rows,
                columns: cols,
                dtype: view.dtype,
                weightBits: bits)
            let cap = routedExpertCacheSlotCount(layer: layer) ?? rows
            return Self.rankExpertsByL2Norm(norms, limit: cap)
        }
    }
}
