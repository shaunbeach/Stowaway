import Foundation

/// Group-64 affine quantization in MLX's layout (`w = q * scale + bias`,
/// bf16 scale and bias per 64 values, codes packed little-endian), the format
/// every resident matrix of a Stowaway install is read in.
///
/// Used for the resident (non-expert) weights of a GGUF import, which the
/// runtime reads only as affine. At 8 bits the requantization adds about 0.6%
/// relative error to whatever the GGUF's own format carried (Q3_K about 15%,
/// Q8_0 about 0.5%), so it is near-lossless rather than exact.
enum GGUFAffineQuantizer {
    static let groupSize = 64

    /// A float's bf16 bits, rounded to nearest even.
    static func bf16Bits(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if value.isNaN { return 0x7FC0 }
        let rounded = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
        return UInt16(truncatingIfNeeded: rounded >> 16)
    }

    static func float(bf16 bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    /// The largest bf16 not above `value`.
    static func bf16AtMost(_ value: Float) -> UInt16 {
        var bits = bf16Bits(value)
        if float(bf16: bits) > value {
            // One step towards negative infinity.
            if bits == 0x0000 { bits = 0x8001 } else if bits & 0x8000 == 0 { bits -= 1 } else { bits += 1 }
        }
        return bits
    }

    /// The smallest bf16 not below `value` (value >= 0).
    static func bf16AtLeast(_ value: Float) -> UInt16 {
        var bits = bf16Bits(value)
        if float(bf16: bits) < value { bits += 1 }
        return bits
    }

    /// Quantizes `rows` x `columns` floats (row-major) at 8 bits. Returns the
    /// codes (one byte per value, i.e. the U32-packed tensor's bytes) and the
    /// bf16 scales and biases (`rows` x `columns / 64`).
    ///
    /// The bias is the group minimum rounded down to bf16 and the scale the
    /// range rounded up, so every value lands inside the 0...255 grid and the
    /// error is at most half a step.
    static func quantize8(_ values: UnsafeBufferPointer<Float>, rows: Int, columns: Int)
        -> (codes: [UInt8], scales: [UInt16], biases: [UInt16]) {
        precondition(columns % groupSize == 0 && values.count == rows * columns)
        let groups = rows * columns / groupSize
        var codes = [UInt8](repeating: 0, count: rows * columns)
        var scales = [UInt16](repeating: 0, count: groups)
        var biases = [UInt16](repeating: 0, count: groups)
        codes.withUnsafeMutableBufferPointer { out in
            scales.withUnsafeMutableBufferPointer { sOut in
                biases.withUnsafeMutableBufferPointer { bOut in
                    // Every chunk writes its own groups and only reads `values`, and
                    // `concurrentPerform` returns before these pointers expire.
                    nonisolated(unsafe) let values = values
                    nonisolated(unsafe) let outBase = out.baseAddress!
                    nonisolated(unsafe) let sBase = sOut.baseAddress!
                    nonisolated(unsafe) let bBase = bOut.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: max(1, groups / 256 + (groups % 256 == 0 ? 0 : 1))) { chunk in
                        let start = chunk * 256, end = min(groups, start + 256)
                        guard start < end else { return }
                        for g in start..<end {
                            let base = g * groupSize
                            var lo = Float.infinity, hi = -Float.infinity
                            for i in 0..<groupSize {
                                let v = values[base + i]
                                lo = min(lo, v)
                                hi = max(hi, v)
                            }
                            let biasBits = bf16AtMost(lo)
                            let bias = float(bf16: biasBits)
                            let range = hi - bias
                            let scaleBits = range > 0 ? bf16AtLeast(range / 255) : bf16Bits(1)
                            let scale = float(bf16: scaleBits)
                            for i in 0..<groupSize {
                                let q = ((values[base + i] - bias) / scale).rounded()
                                outBase[base + i] = UInt8(max(0, min(255, q)))
                            }
                            sBase[g] = scaleBits
                            bBase[g] = biasBits
                        }
                    }
                }
            }
        }
        return (codes, scales, biases)
    }
}
