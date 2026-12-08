import Foundation

/// Host decoders for the low-bit types Unsloth's Inkling2 `UD-Q2_K_XL` uses:
/// IQ1_S, IQ2_XXS, IQ2_XS and Q5_K, each a port of ggml's
/// `dequantize_row_*` (ggml-quants.c), pinned bit-exact by
/// `GGUFDequantVectors.txt`.
extension GGUFDequant {
    /// IQ2_XXS: 66 bytes / 256. d, then per 32 values a 4-byte word of grid
    /// indices and a word of four 7-bit sign indices with a 4-bit scale on top.
    static func decodeIQ2XXS(
        _ bytes: UnsafeRawBufferPointer, offset: Int, into values: inout [Float]
    ) {
        let d = fp16(bytes, offset)
        for ib32 in 0..<8 {
            let base = offset + 2 + ib32 * 8
            let aux = u32(bytes, base + 4)
            let db = d * (0.5 + Float(aux >> 28)) * 0.25
            for l in 0..<4 {
                let grid = GGUFIQTables.iq2xxsGrid[Int(bytes[base + l])]
                let signs = GGUFIQTables.ksigns[Int((aux >> UInt32(7 * l)) & 127)]
                for j in 0..<8 {
                    let quant = Float(UInt8(truncatingIfNeeded: grid >> (8 * j)))
                    values.append(db * quant * (signs & GGUFIQTables.kmask[j] != 0 ? -1 : 1))
                }
            }
        }
    }

    /// IQ2_XS: 74 bytes / 256. d, 32 uint16 (9-bit grid index, 7-bit sign
    /// index), then a byte of two 4-bit scales per 32 values.
    static func decodeIQ2XS(
        _ bytes: UnsafeRawBufferPointer, offset: Int, into values: inout [Float]
    ) {
        let d = fp16(bytes, offset)
        for ib32 in 0..<8 {
            let packed = bytes[offset + 66 + ib32]
            let db = [
                d * (0.5 + Float(packed & 0x0F)) * 0.25, d * (0.5 + Float(packed >> 4)) * 0.25,
            ]
            for l in 0..<4 {
                let q = Int(u16(bytes, offset + 2 + (4 * ib32 + l) * 2))
                let grid = GGUFIQTables.iq2xsGrid[q & 511]
                let signs = GGUFIQTables.ksigns[q >> 9]
                for j in 0..<8 {
                    let quant = Float(UInt8(truncatingIfNeeded: grid >> (8 * j)))
                    values.append(
                        db[l / 2] * quant * (signs & GGUFIQTables.kmask[j] != 0 ? -1 : 1))
                }
            }
        }
    }

    /// IQ1_S: 50 bytes / 256. d, 32 grid-index low bytes, then per 32 values a
    /// uint16 with three high index bits per 8, a 3-bit scale and the delta sign.
    static func decodeIQ1S(
        _ bytes: UnsafeRawBufferPointer, offset: Int, into values: inout [Float]
    ) {
        let d = fp16(bytes, offset)
        for ib in 0..<8 {
            let qh = Int(u16(bytes, offset + 34 + ib * 2))
            let dl = d * Float(2 * ((qh >> 12) & 7) + 1)
            let delta: Float = qh & 0x8000 != 0 ? -0.125 : 0.125
            for l in 0..<4 {
                let index = Int(bytes[offset + 2 + ib * 4 + l]) | (((qh >> (3 * l)) & 7) << 8)
                let grid = GGUFIQTables.iq1sGrid[index]
                for j in 0..<8 {
                    let quant = Float(Int8(truncatingIfNeeded: grid >> (8 * j)))
                    values.append(dl * (quant + delta))
                }
            }
        }
    }

    /// IQ1_M: 56 bytes / 256, IQ1_S's grid without an fp16 field. 32 grid-index
    /// low bytes; per 32 values two bytes, each holding for eight values three
    /// high index bits (bits 0-2, 4-6) and the delta's sign (bits 3, 7); then
    /// four uint16 whose low twelve bits are 3-bit scales, one per sixteen
    /// values, and whose top nibbles together are the block's fp16 scale
    /// (ggml's `dequantize_row_iq1_m`).
    static func decodeIQ1M(
        _ bytes: UnsafeRawBufferPointer, offset: Int, into values: inout [Float]
    ) {
        let s0 = Int(u16(bytes, offset + 48))
        let s1 = Int(u16(bytes, offset + 50))
        let s2 = Int(u16(bytes, offset + 52))
        let s3 = Int(u16(bytes, offset + 54))
        let bits = (s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000)
        let d = Float(Float16(bitPattern: UInt16(bits)))
        for ib in 0..<8 {
            let sc = Int(u16(bytes, offset + 48 + (ib / 2) * 2))
            for hi in 0..<2 {
                let dl = d * Float(2 * ((sc >> (6 * (ib % 2) + 3 * hi)) & 7) + 1)
                let qh = Int(bytes[offset + 32 + ib * 2 + hi])
                for k in 0..<2 {
                    let shift = 4 * k
                    let index = Int(bytes[offset + ib * 4 + hi * 2 + k]) | (((qh >> shift) & 7) << 8)
                    let delta: Float = (qh >> (shift + 3)) & 1 != 0 ? -0.125 : 0.125
                    let grid = GGUFIQTables.iq1sGrid[index]
                    for j in 0..<8 {
                        let quant = Float(Int8(truncatingIfNeeded: grid >> (8 * j)))
                        values.append(dl * (quant + delta))
                    }
                }
            }
        }
    }

    /// Q5_K: 176 bytes / 256. Q4_K's scales plus a 32-byte plane whose bit g of
    /// byte l is the fifth bit of value l of 32-value group g.
    static func decodeQ5K(
        _ bytes: UnsafeRawBufferPointer, offset: Int, into values: inout [Float]
    ) {
        let d = fp16(bytes, offset)
        let dmin = fp16(bytes, offset + 2)
        let qh = offset + 16
        var q = offset + 48
        var group = 0
        for _ in 0..<4 {
            var sc = 0
            var m = 0
            scaleMinK4(bytes, offset: offset, index: group, sc: &sc, m: &m)
            let d1 = d * Float(sc)
            let m1 = dmin * Float(m)
            scaleMinK4(bytes, offset: offset, index: group + 1, sc: &sc, m: &m)
            let d2 = d * Float(sc)
            let m2 = dmin * Float(m)
            for l in 0..<32 {
                let high = (bytes[qh + l] >> UInt8(group)) & 1 != 0 ? 16 : 0
                values.append(d1 * Float(Int(bytes[q + l] & 0x0F) + high) - m1)
            }
            for l in 0..<32 {
                let high = (bytes[qh + l] >> UInt8(group + 1)) & 1 != 0 ? 16 : 0
                values.append(d2 * Float(Int(bytes[q + l] >> 4) + high) - m2)
            }
            q += 32
            group += 2
        }
    }

    /// Q3_K (ggml `block_q3_K`, 110 bytes for 256 values): `hmask[32]` holds
    /// each value's third bit, `qs[64]` its low two, `scales[12]` sixteen 6-bit
    /// scales (offset by 32), then the fp16 `d`. Not in upstream's decoder;
    /// written from ggml's `dequantize_row_q3_K` and checked bit for bit
    /// against gguf-py's decoder, which matches ggml's own vectors on the five
    /// K/0 types they share.
    static func decodeQ3K(
        _ bytes: UnsafeRawBufferPointer, offset: Int, into values: inout [Float]
    ) {
        let hmask = offset
        var q = offset + 32
        let scaleBase = offset + 96
        let dAll = fp16(bytes, offset + 108)
        // Unpack the twelve scale bytes into sixteen 6-bit scales exactly as
        // ggml does with its kmask1/kmask2 word shuffle.
        func word(_ index: Int) -> UInt32 {
            let base = scaleBase + index * 4
            return UInt32(bytes[base]) | UInt32(bytes[base + 1]) << 8
                | UInt32(bytes[base + 2]) << 16 | UInt32(bytes[base + 3]) << 24
        }
        let kmask1: UInt32 = 0x0303_0303
        let kmask2: UInt32 = 0x0f0f_0f0f
        let a0 = word(0), a1 = word(1), tmp = word(2)
        let aux: [UInt32] = [
            (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4),
            (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
            ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
            ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
        ]
        func scale(_ index: Int) -> Float {
            let byte = UInt8(truncatingIfNeeded: aux[index / 4] >> UInt32(8 * (index % 4)))
            return Float(Int(Int8(bitPattern: byte)) - 32)
        }
        var mask: UInt8 = 1
        var scaleIndex = 0
        for _ in 0..<2 {
            var shift: UInt8 = 0
            for _ in 0..<4 {
                for half in 0..<2 {
                    let dl = dAll * scale(scaleIndex)
                    scaleIndex += 1
                    for l in 0..<16 {
                        let at = l + 16 * half
                        let low = Int((bytes[q + at] >> shift) & 3)
                        let high = bytes[hmask + at] & mask != 0 ? 0 : 4
                        values.append(dl * Float(low - high))
                    }
                }
                shift += 2
                mask <<= 1
            }
            q += 32
        }
    }

    /// IQ3_S: 110 bytes / 256. d, 64 grid-index low bytes, 8 high-bit bytes,
    /// 32 sign bytes, 4 scale bytes. Each pair of 32-value sub-blocks shares
    /// a scale byte (low nibble, high nibble) and a pair of `qh` bytes; a grid
    /// entry is four values (ggml's dequantize_row_iq3_s, same order).
    static func decodeIQ3S(
        _ bytes: UnsafeRawBufferPointer, offset: Int, into values: inout [Float]
    ) {
        let d = fp16(bytes, offset)
        var qs = offset + 2
        var qh = offset + 66
        var signs = offset + 74
        let scales = offset + 106
        for ib32 in stride(from: 0, to: 8, by: 2) {
            let packed = bytes[scales + ib32 / 2]
            let db = [d * Float(1 + 2 * Int(packed & 0x0F)), d * Float(1 + 2 * Int(packed >> 4))]
            for half in 0..<2 {
                let high = Int(bytes[qh + half])
                for l in 0..<4 {
                    let first = GGUFIQTables.iq3sGrid[Int(bytes[qs + 2 * l]) | ((high << (8 - 2 * l)) & 256)]
                    let second = GGUFIQTables.iq3sGrid[Int(bytes[qs + 2 * l + 1]) | ((high << (7 - 2 * l)) & 256)]
                    let sign = bytes[signs + l]
                    for j in 0..<4 {
                        let quant = Float(UInt8(truncatingIfNeeded: first >> (8 * j)))
                        values.append(db[half] * quant * (sign & GGUFIQTables.kmask[j] != 0 ? -1 : 1))
                    }
                    for j in 0..<4 {
                        let quant = Float(UInt8(truncatingIfNeeded: second >> (8 * j)))
                        values.append(db[half] * quant * (sign & GGUFIQTables.kmask[j + 4] != 0 ? -1 : 1))
                    }
                }
                qs += 8
                signs += 4
            }
            qh += 2
        }
    }

    /// The legacy 32-value formats: Q4_0 (d, 16 nibble bytes; q - 8), Q4_1
    /// (d, m, nibbles; q * d + m), Q5_0 (d, 32 high bits, nibbles; q - 16) and
    /// Q5_1 (d, m, high bits, nibbles). Values 0-15 are the low nibbles,
    /// 16-31 the high ones (ggml's dequantize_row_q4_0 etc.).
    static func decodeLegacy(
        _ type: GGUFType, _ bytes: UnsafeRawBufferPointer, offset: Int, into values: inout [Float]
    ) {
        let d = fp16(bytes, offset)
        let hasMin = type == .q4_1 || type == .q5_1
        let m: Float = hasMin ? fp16(bytes, offset + 2) : 0
        let fiveBit = type == .q5_0 || type == .q5_1
        let qhOffset = offset + (hasMin ? 4 : 2)
        let qh: UInt32 = fiveBit ? u32(bytes, qhOffset) : 0
        let qs = qhOffset + (fiveBit ? 4 : 0)
        var low = [Float](repeating: 0, count: 16)
        var high = [Float](repeating: 0, count: 16)
        for j in 0..<16 {
            var x0 = Int(bytes[qs + j] & 0x0F)
            var x1 = Int(bytes[qs + j] >> 4)
            if fiveBit {
                x0 |= Int(((qh >> UInt32(j)) << 4) & 0x10)
                x1 |= Int((qh >> UInt32(j + 12)) & 0x10)
            }
            if hasMin {
                low[j] = Float(x0) * d + m
                high[j] = Float(x1) * d + m
            } else {
                let bias = fiveBit ? 16 : 8
                low[j] = Float(x0 - bias) * d
                high[j] = Float(x1 - bias) * d
            }
        }
        values += low
        values += high
    }
}
