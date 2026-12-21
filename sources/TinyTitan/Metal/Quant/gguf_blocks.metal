#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// GGUF K-quant and Q8_0 blocks, decoded sixteen weights at a time.
//
// Routed experts installed from a GGUF keep the file's blocks byte for byte
// (see docs/studies/gguf-import.md). A matrix row is a run of blocks: 256 values
// per block for the K-quants, 32 for Q8_0. Every scale in these formats covers
// a multiple of sixteen consecutive values, so a sixteen-value chunk that
// starts on a multiple of sixteen has exactly one scale (and one min), which
// is the unit both the decode GEMV (one chunk per lane per step) and the
// prefill tile loader (one chunk per thread per 64-wide group) work in.
//
// The arithmetic is ggml's dequantize_row_* for each type, in the same order,
// in float: the CPU decoders in GGUFDequant (checked bit for bit against
// ggml) are the reference the kernel tests compare to.
//
// Format codes are shared with Swift's `GGUFExpertBlockFormat`.
// ---------------------------------------------------------------------------

constant constexpr uint kGGUFFormatQ3K = 1u;
constant constexpr uint kGGUFFormatQ4K = 2u;
constant constexpr uint kGGUFFormatQ5K = 3u;
constant constexpr uint kGGUFFormatQ6K = 4u;
constant constexpr uint kGGUFFormatQ8_0 = 5u;
constant constexpr uint kGGUFFormatIQ2_XXS = 6u;
constant constexpr uint kGGUFFormatIQ2_XS = 7u;
constant constexpr uint kGGUFFormatIQ2_S = 8u;
constant constexpr uint kGGUFFormatIQ3_XXS = 9u;
constant constexpr uint kGGUFFormatIQ3_S = 10u;
constant constexpr uint kGGUFFormatIQ4_NL = 11u;
constant constexpr uint kGGUFFormatIQ4_XS = 12u;
constant constexpr uint kGGUFFormatQ4_0 = 13u;
constant constexpr uint kGGUFFormatQ4_1 = 14u;
constant constexpr uint kGGUFFormatQ5_0 = 15u;
constant constexpr uint kGGUFFormatQ5_1 = 16u;
constant constexpr uint kGGUFFormatQ2_0 = 17u;
// NVFP4 in GGUF's block layout (36 bytes / 64: four UE4M3 scales, then per
// sixteen values eight bytes, value j in the low nibble of byte j and value
// j+8 in its high nibble). Decoded without the matrix's fp32 scale, which
// the kernels apply to the accumulated sum (`*_s_off` points at it).
constant constexpr uint kGGUFFormatNVFP4 = 18u;
constant constexpr uint kGGUFFormatIQ1_S = 19u;
constant constexpr uint kGGUFFormatIQ1_M = 20u;

static inline float gguf_fp16(device const uchar* p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8))));
}

/// Sixteen bytes at `p` as four words: byte l is (q[l / 4] >> 8 (l % 4)).
/// `p` must be 4-byte aligned: the Q4_K, Q5_K and IQ4_XS blocks (144, 176,
/// 136 bytes) keep every 16-byte run they read at a multiple of 4 from the
/// row, and rows start 4-aligned. The values are the bytes, so a decoder that
/// reads them this way computes exactly what the bytewise one did.
static inline void gguf_load16_u32(device const uchar* p, thread uint* q) {
    device const uint* w = (device const uint*)p;
    q[0] = w[0]; q[1] = w[1]; q[2] = w[2]; q[3] = w[3];
}

/// The same from a 2-aligned address (Q6_K's 210-byte blocks), as eight
/// halfwords repacked into four words.
static inline void gguf_load16_u16(device const uchar* p, thread uint* q) {
    device const ushort* h = (device const ushort*)p;
    for (uint k = 0u; k < 4u; ++k) q[k] = uint(h[2u * k]) | (uint(h[2u * k + 1u]) << 16);
}

/// w[l] = scale * v[l] - minimum for sixteen small integers packed as the
/// bytes of `v`, four to a word. Two bytes of a word at a time become a half2
/// by reinterpretation: an integer n below 1024 read as fp16 bits is the
/// subnormal n * 2^-24, exactly, and the 2^24 goes into the scale. This
/// replaces an extract and an integer-to-float conversion per value, which
/// held the expert kernels to about 60 GB/s where the same bytes can be read
/// at 100. Each weight is still one fused multiply-add of the same numbers.
static inline void gguf_scale_bytes16(thread const uint* v, float scale, float minimum, thread float* w) {
    const float s = scale * 16777216.0f;
    for (uint k = 0u; k < 4u; ++k) {
        const half2 even = as_type<half2>(v[k] & 0x00FF00FFu);
        const half2 odd = as_type<half2>((v[k] >> 8) & 0x00FF00FFu);
        w[4u * k] = fma(s, float(even.x), -minimum);
        w[4u * k + 1u] = fma(s, float(odd.x), -minimum);
        w[4u * k + 2u] = fma(s, float(even.y), -minimum);
        w[4u * k + 3u] = fma(s, float(odd.y), -minimum);
    }
}

/// Bytes in one row of `columns` values.
static inline uint gguf_row_bytes(uint format, uint columns) {
    switch (format) {
    case kGGUFFormatQ3K: return columns / 256u * 110u;
    case kGGUFFormatQ4K: return columns / 256u * 144u;
    case kGGUFFormatQ5K: return columns / 256u * 176u;
    case kGGUFFormatQ6K: return columns / 256u * 210u;
    case kGGUFFormatIQ2_XXS: return columns / 256u * 66u;
    case kGGUFFormatIQ2_XS: return columns / 256u * 74u;
    case kGGUFFormatIQ2_S: return columns / 256u * 82u;
    case kGGUFFormatIQ3_XXS: return columns / 256u * 98u;
    case kGGUFFormatIQ3_S: return columns / 256u * 110u;
    case kGGUFFormatIQ4_XS: return columns / 256u * 136u;
    case kGGUFFormatIQ4_NL: case kGGUFFormatQ4_0: return columns / 32u * 18u;
    case kGGUFFormatQ4_1: return columns / 32u * 20u;
    case kGGUFFormatQ5_0: return columns / 32u * 22u;
    case kGGUFFormatQ5_1: return columns / 32u * 24u;
    case kGGUFFormatQ2_0: return columns / 64u * 18u;
    case kGGUFFormatNVFP4: return columns / 64u * 36u;
    case kGGUFFormatIQ1_S: return columns / 256u * 50u;
    case kGGUFFormatIQ1_M: return columns / 256u * 56u;
    default: return columns / 32u * 34u;  // Q8_0
    }
}

/// Q4_K/Q5_K: the 6-bit scale and min of sub-block `is` (0...7) from the
/// twelve packed bytes at `s` (ggml's get_scale_min_k4).
static inline void gguf_scale_min_k4(uint is, device const uchar* s, thread float& sc, thread float& m) {
    if (is < 4u) {
        sc = float(s[is] & 63u);
        m = float(s[is + 4u] & 63u);
    } else {
        sc = float((s[is + 4u] & 0x0Fu) | ((s[is - 4u] >> 6) << 4));
        m = float((s[is + 4u] >> 4) | ((s[is] >> 6) << 4));
    }
}

/// Sixteen weights of a row, starting at column `col` (a multiple of 16).
template <uint FMT>
static inline void gguf_chunk16(device const uchar* row, uint col, thread float* w);

// Q3_K (110 bytes / 256): hmask[32], qs[64], scales[12], d. Chunk c of a
// block is half n = c/8, shift group s = (c%8)/2, sub-block c%2; its 6-bit
// scale is index c of ggml's kmask unpack, its low bits sit at
// qs[32n + 16(c%2) + l] >> 2s and its high bit at hmask[16(c%2) + l], bit 4n+s
// (clear means minus four).
template <>
inline void gguf_chunk16<kGGUFFormatQ3K>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 110u;
    const uint c = (col % 256u) / 16u;
    const uint n = c / 8u, s = (c % 8u) / 2u, sub = c % 2u;
    device const uchar* sc = b + 96u;
    const uint lowByte = sc[c % 8u];
    const uint low4 = c < 8u ? (lowByte & 0x0Fu) : (lowByte >> 4);
    const uint high2 = (sc[8u + c % 4u] >> (2u * (c / 4u))) & 3u;
    const float dl = gguf_fp16(b + 108u) * float(int(low4 | (high2 << 4)) - 32);
    device const uchar* q = b + 32u + n * 32u + sub * 16u;
    device const uchar* hm = b + sub * 16u;
    const uint shift = 2u * s;
    const uint mask = 1u << (4u * n + s);
    for (uint l = 0u; l < 16u; ++l) {
        const int lo = int((q[l] >> shift) & 3u);
        const int hi = (hm[l] & mask) != 0u ? 0 : 4;
        w[l] = dl * float(lo - hi);
    }
}

// Q4_K (144 / 256): d, dmin, scales[12], qs[128]. Chunk c is 64-value group
// j = c/4; its first 32 values are low nibbles of qs[32j...] (sub-block 2j),
// the next 32 high nibbles (sub-block 2j+1).
template <>
inline void gguf_chunk16<kGGUFFormatQ4K>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 144u;
    const uint c = (col % 256u) / 16u;
    const uint j = c / 4u, high = (c % 4u) / 2u, l0 = (c % 2u) * 16u;
    float sc, m;
    gguf_scale_min_k4(2u * j + high, b + 4u, sc, m);
    const float d1 = gguf_fp16(b) * sc;
    const float m1 = gguf_fp16(b + 2u) * m;
    uint q[4];
    gguf_load16_u32(b + 16u + j * 32u + l0, q);
    for (uint k = 0u; k < 4u; ++k) q[k] = (q[k] >> (4u * high)) & 0x0F0F0F0Fu;
    gguf_scale_bytes16(q, d1, m1, w);
}

// Q5_K (176 / 256): Q4_K's layout plus qh[32] after the scales; bit `is` of
// qh[l] adds 16 to value l of sub-block `is`.
template <>
inline void gguf_chunk16<kGGUFFormatQ5K>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 176u;
    const uint c = (col % 256u) / 16u;
    const uint j = c / 4u, high = (c % 4u) / 2u, l0 = (c % 2u) * 16u;
    const uint is = 2u * j + high;
    float sc, m;
    gguf_scale_min_k4(is, b + 4u, sc, m);
    const float d1 = gguf_fp16(b) * sc;
    const float m1 = gguf_fp16(b + 2u) * m;
    uint qh[4], q[4];
    gguf_load16_u32(b + 16u + l0, qh);
    gguf_load16_u32(b + 48u + j * 32u + l0, q);
    for (uint k = 0u; k < 4u; ++k) {
        q[k] = ((q[k] >> (4u * high)) & 0x0F0F0F0Fu) | (((qh[k] >> is) & 0x01010101u) << 4);
    }
    gguf_scale_bytes16(q, d1, m1, w);
}

// Q6_K (210 / 256): ql[128], qh[64], int8 scales[16], d. Chunk c is half
// n = c/8, quarter qd = (c%8)/2 (32 values apart in ggml's loop), lane offset
// l0 = 16(c%2); its scale is scales[c].
template <>
inline void gguf_chunk16<kGGUFFormatQ6K>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 210u;
    const uint c = (col % 256u) / 16u;
    const uint n = c / 8u, qd = (c % 8u) / 2u, l0 = (c % 2u) * 16u;
    const float dl = gguf_fp16(b + 208u) * float(as_type<char>(b[192u + c]));
    uint ql[4], qh[4];
    gguf_load16_u16(b + n * 64u + (qd % 2u) * 32u + l0, ql);
    gguf_load16_u16(b + 128u + n * 32u + l0, qh);
    const uint lowShift = qd >= 2u ? 4u : 0u;
    const uint highShift = 2u * qd;
    for (uint k = 0u; k < 4u; ++k) {
        ql[k] = ((ql[k] >> lowShift) & 0x0F0F0F0Fu) | (((qh[k] >> highShift) & 0x03030303u) << 4);
    }
    // dl * (v - 32): 32 dl is exact, so the fused form rounds once, as the
    // product did.
    gguf_scale_bytes16(ql, dl, 32.0f * dl, w);
}

// Q8_0 (34 / 32): d, int8 qs[32].
template <>
inline void gguf_chunk16<kGGUFFormatQ8_0>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 32u) * 34u;
    const float d = gguf_fp16(b);
    device const uchar* q = b + 2u + (col % 32u);
    for (uint l = 0u; l < 16u; ++l) w[l] = d * float(as_type<char>(q[l]));
}

// ---------------------------------------------------------------------------
// IQ formats: values come from lookup grids (gguf_iq_tables.metal), eight
// (IQ2) or four (IQ3) per entry, one byte each, with a sign mask per eight
// values. A sixteen-value chunk is two grid steps under one scale. Products
// are taken in ggml's order (scale * grid value * sign).
// ---------------------------------------------------------------------------

static inline uint gguf_u16(device const uchar* p) { return uint(p[0]) | (uint(p[1]) << 8); }
static inline uint gguf_u32(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}
/// ksigns_iq2xs[i]: the seven sign bits plus an eighth that makes the parity even.
static inline uint gguf_ksigns(uint i) { return i | ((popcount(i) & 1u) << 7); }

static inline void gguf_grid8(thread float* w, ulong grid, uint signs, float dl) {
    for (uint j = 0u; j < 8u; ++j) {
        const float q = float(uint(grid >> (8u * j)) & 0xFFu);
        w[j] = dl * q * ((signs >> j) & 1u ? -1.0f : 1.0f);
    }
}

// IQ2_XXS (66 / 256): d, then per 32 values 4 grid-index bytes and a word
// of four 7-bit sign indices and a 4-bit scale.
template <>
inline void gguf_chunk16<kGGUFFormatIQ2_XXS>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 66u;
    const uint c = (col % 256u) / 16u;
    device const uchar* base = b + 2u + (c / 2u) * 8u;
    const uint aux = gguf_u32(base + 4u);
    const float db = gguf_fp16(b) * (0.5f + float(aux >> 28)) * 0.25f;
    for (uint k = 0u; k < 2u; ++k) {
        const uint l = (c % 2u) * 2u + k;
        gguf_grid8(w + 8u * k, gguf_iq2xxs_grid[base[l]], gguf_ksigns((aux >> (7u * l)) & 127u), db);
    }
}

// IQ2_XS (74 / 256): d, 32 uint16 (9-bit grid index, 7-bit sign index),
// 8 bytes of two 4-bit scales.
template <>
inline void gguf_chunk16<kGGUFFormatIQ2_XS>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 74u;
    const uint c = (col % 256u) / 16u;
    const uint ib32 = c / 2u;
    const uint packed = b[66u + ib32];
    const float db = gguf_fp16(b) * (0.5f + float(c % 2u == 0u ? (packed & 0x0Fu) : (packed >> 4))) * 0.25f;
    for (uint k = 0u; k < 2u; ++k) {
        const uint l = (c % 2u) * 2u + k;
        const uint q = gguf_u16(b + 2u + (4u * ib32 + l) * 2u);
        gguf_grid8(w + 8u * k, gguf_iq2xs_grid[q & 511u], gguf_ksigns(q >> 9), db);
    }
}

// IQ2_S (82 / 256): d, 32 grid-index low bytes, 32 sign bytes, 8 high-bit
// bytes, 8 bytes of two 4-bit scales.
template <>
inline void gguf_chunk16<kGGUFFormatIQ2_S>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 82u;
    const uint c = (col % 256u) / 16u;
    const uint sub = c / 2u;
    const uint packed = b[74u + sub];
    const float db = gguf_fp16(b) * (0.5f + float(c % 2u == 0u ? (packed & 0x0Fu) : (packed >> 4))) * 0.25f;
    for (uint k = 0u; k < 2u; ++k) {
        const uint l = (c % 2u) * 2u + k;
        const uint index = uint(b[2u + sub * 4u + l]) | ((uint(b[66u + sub]) << (8u - 2u * l)) & 0x300u);
        gguf_grid8(w + 8u * k, gguf_iq2s_grid[index], b[2u + 32u + sub * 4u + l], db);
    }
}

// IQ1_S (50 / 256): d, 32 grid-index low bytes, then per 32 values a uint16
// with three high index bits per 8 values, a 3-bit scale and the delta's sign.
// A grid entry is eight values in {-1, 0, 1}, one signed byte each.
template <>
inline void gguf_chunk16<kGGUFFormatIQ1_S>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 50u;
    const uint c = (col % 256u) / 16u;
    const uint ib = c / 2u;
    const uint qh = gguf_u16(b + 34u + ib * 2u);
    const float dl = gguf_fp16(b) * float(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) != 0u ? -0.125f : 0.125f;
    for (uint k = 0u; k < 2u; ++k) {
        const uint l = (c % 2u) * 2u + k;
        const ulong grid = gguf_iq1s_grid[uint(b[2u + ib * 4u + l]) | (((qh >> (3u * l)) & 7u) << 8)];
        for (uint j = 0u; j < 8u; ++j) {
            const float q = float(char(uchar(grid >> (8u * j))));
            w[8u * k + j] = dl * (q + delta);
        }
    }
}

// IQ1_M (56 / 256), IQ1_S's grid without its fp16 field: 32 grid-index low
// bytes; per 32 values two bytes, each holding for eight values three high
// index bits (bits 0-2, 4-6) and the delta's sign (bits 3, 7); then four
// uint16 whose low twelve bits are 3-bit scales, one per sixteen values, and
// whose top nibbles together are the block's fp16 scale.
template <>
inline void gguf_chunk16<kGGUFFormatIQ1_M>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 56u;
    const uint c = (col % 256u) / 16u;
    const uint ib = c / 2u;
    const uint hi = c % 2u;
    const uint bits = (gguf_u16(b + 48u) >> 12) | ((gguf_u16(b + 50u) >> 8) & 0x00F0u)
        | ((gguf_u16(b + 52u) >> 4) & 0x0F00u) | (gguf_u16(b + 54u) & 0xF000u);
    const float d = float(as_type<half>(ushort(bits)));
    const uint sc = gguf_u16(b + 48u + (ib / 2u) * 2u);
    const float dl = d * float(2u * ((sc >> (6u * (ib % 2u) + 3u * hi)) & 7u) + 1u);
    const uint qh = uint(b[32u + ib * 2u + hi]);
    for (uint k = 0u; k < 2u; ++k) {
        const uint shift = 4u * k;
        const ulong grid = gguf_iq1s_grid[uint(b[ib * 4u + hi * 2u + k]) | (((qh >> shift) & 7u) << 8)];
        const float delta = ((qh >> (shift + 3u)) & 1u) != 0u ? -0.125f : 0.125f;
        for (uint j = 0u; j < 8u; ++j) {
            const float q = float(char(uchar(grid >> (8u * j))));
            w[8u * k + j] = dl * (q + delta);
        }
    }
}

static inline void gguf_grid4(thread float* w, uint grid, uint signs, float dl) {
    for (uint j = 0u; j < 4u; ++j) {
        const float q = float((grid >> (8u * j)) & 0xFFu);
        w[j] = dl * q * ((signs >> j) & 1u ? -1.0f : 1.0f);
    }
}

// IQ3_XXS (98 / 256): d, 64 grid-index bytes, then per 32 values a word of
// four 7-bit sign indices and a 4-bit scale.
template <>
inline void gguf_chunk16<kGGUFFormatIQ3_XXS>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 98u;
    const uint c = (col % 256u) / 16u;
    const uint sub = c / 2u;
    device const uchar* qs = b + 2u;
    const uint aux = gguf_u32(qs + 64u + 4u * sub);
    const float db = gguf_fp16(b) * (0.5f + float(aux >> 28)) * 0.5f;
    for (uint k = 0u; k < 2u; ++k) {
        const uint l = (c % 2u) * 2u + k;
        const uint signs = gguf_ksigns((aux >> (7u * l)) & 127u);
        gguf_grid4(w + 8u * k, gguf_iq3xxs_grid[qs[sub * 8u + 2u * l]], signs, db);
        gguf_grid4(w + 8u * k + 4u, gguf_iq3xxs_grid[qs[sub * 8u + 2u * l + 1u]], signs >> 4, db);
    }
}

// IQ3_S (110 / 256): d, 64 grid-index low bytes, 8 high-bit bytes, 32 sign
// bytes, 4 scale bytes (two 4-bit scales, one per 32 values).
template <>
inline void gguf_chunk16<kGGUFFormatIQ3_S>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 110u;
    const uint c = (col % 256u) / 16u;
    const uint ib32 = c / 2u;
    const uint packed = b[106u + ib32 / 2u];
    const float db = gguf_fp16(b) * float(1u + 2u * (ib32 % 2u == 0u ? (packed & 0x0Fu) : (packed >> 4)));
    device const uchar* qs = b + 2u + ib32 * 8u;
    device const uchar* signs = b + 74u + ib32 * 4u;
    const uint high = b[66u + ib32];
    for (uint k = 0u; k < 2u; ++k) {
        const uint l = (c % 2u) * 2u + k;
        const uint sign = signs[l];
        gguf_grid4(w + 8u * k, gguf_iq3s_grid[uint(qs[2u * l]) | ((high << (8u - 2u * l)) & 256u)], sign, db);
        gguf_grid4(w + 8u * k + 4u, gguf_iq3s_grid[uint(qs[2u * l + 1u]) | ((high << (7u - 2u * l)) & 256u)],
                   sign >> 4, db);
    }
}

// IQ4_NL (18 / 32): d, 16 bytes of nibbles indexing kvalues_iq4nl; values
// 0-15 are the low nibbles, 16-31 the high ones.
template <>
inline void gguf_chunk16<kGGUFFormatIQ4_NL>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 32u) * 18u;
    const float d = gguf_fp16(b);
    const uint shift = (col % 32u) >= 16u ? 4u : 0u;
    for (uint l = 0u; l < 16u; ++l) w[l] = d * gguf_kvalues_iq4nl[(b[2u + l] >> shift) & 0x0Fu];
}

// IQ4_XS (136 / 256): d, high scale bits (uint16), 4 bytes of low scale
// nibbles, 128 bytes of kvalues_iq4nl nibbles (16 a 32-value sub-block).
template <>
inline void gguf_chunk16<kGGUFFormatIQ4_XS>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 256u) * 136u;
    const uint c = (col % 256u) / 16u;
    const uint ib = c / 2u;
    const uint low = (b[4u + ib / 2u] >> (4u * (ib % 2u))) & 0x0Fu;
    const uint high = (gguf_u16(b + 2u) >> (2u * ib)) & 3u;
    const float dl = gguf_fp16(b) * float(int(low | (high << 4)) - 32);
    uint qs[4];
    gguf_load16_u32(b + 8u + ib * 16u, qs);
    const uint shift = 4u * (c % 2u);
    for (uint l = 0u; l < 16u; ++l) w[l] = dl * gguf_kvalues_iq4nl[(qs[l / 4u] >> (8u * (l % 4u) + shift)) & 0x0Fu];
}

// The legacy 32-value formats (values 0-15 low nibbles, 16-31 high).
template <uint FMT>
static inline void gguf_legacy16(device const uchar* row, uint col, thread float* w) {
    constexpr bool hasMin = FMT == kGGUFFormatQ4_1 || FMT == kGGUFFormatQ5_1;
    constexpr bool fiveBit = FMT == kGGUFFormatQ5_0 || FMT == kGGUFFormatQ5_1;
    constexpr uint blockBytes = FMT == kGGUFFormatQ4_0 ? 18u : FMT == kGGUFFormatQ4_1 ? 20u
        : FMT == kGGUFFormatQ5_0 ? 22u : 24u;
    device const uchar* b = row + (col / 32u) * blockBytes;
    const float d = gguf_fp16(b);
    const float m = hasMin ? gguf_fp16(b + 2u) : 0.0f;
    device const uchar* qhp = b + (hasMin ? 4u : 2u);
    const uint qh = fiveBit ? gguf_u32(qhp) : 0u;
    device const uchar* qs = qhp + (fiveBit ? 4u : 0u);
    const bool upper = (col % 32u) >= 16u;
    for (uint j = 0u; j < 16u; ++j) {
        int x = int(upper ? (qs[j] >> 4) : (qs[j] & 0x0Fu));
        if (fiveBit) x |= int(upper ? ((qh >> (j + 12u)) & 0x10u) : (((qh >> j) << 4) & 0x10u));
        if (hasMin) {
            w[j] = float(x) * d + m;
        } else {
            w[j] = float(x - (fiveBit ? 16 : 8)) * d;
        }
    }
}
template <> inline void gguf_chunk16<kGGUFFormatQ4_0>(device const uchar* r, uint c, thread float* w) { gguf_legacy16<kGGUFFormatQ4_0>(r, c, w); }
template <> inline void gguf_chunk16<kGGUFFormatQ4_1>(device const uchar* r, uint c, thread float* w) { gguf_legacy16<kGGUFFormatQ4_1>(r, c, w); }
template <> inline void gguf_chunk16<kGGUFFormatQ5_0>(device const uchar* r, uint c, thread float* w) { gguf_legacy16<kGGUFFormatQ5_0>(r, c, w); }
template <> inline void gguf_chunk16<kGGUFFormatQ5_1>(device const uchar* r, uint c, thread float* w) { gguf_legacy16<kGGUFFormatQ5_1>(r, c, w); }

// Q2_0 (18 / 64): d, 2-bit codes, four per byte, 00 = -1 ... 11 = +2.
template <>
inline void gguf_chunk16<kGGUFFormatQ2_0>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 64u) * 18u;
    const float d = gguf_fp16(b);
    const uint first = col % 64u;
    for (uint l = 0u; l < 16u; ++l) {
        const uint index = first + l;
        const uint q = (b[2u + index / 4u] >> ((index % 4u) * 2u)) & 3u;
        w[l] = float(int(q) - 1) * d;
    }
}

// NVFP4 (GGUF): kvalues_fp4 (E2M1 doubled) x UE4M3 scale x 0.5, ggml's
// ggml_ue4m3_to_fp32 (0x00 and 0x7F are zero, the top bit is ignored).
constant float gguf_kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static inline float gguf_ue4m3_half(uint code) {
    if (code == 0u || code == 0x7Fu) return 0.0f;
    const uint e = (code >> 3) & 0x0Fu;
    const float m = float(code & 7u);
    const float raw = e == 0u ? ldexp(m, -9) : ldexp(1.0f + m / 8.0f, int(e) - 7);
    return raw * 0.5f;
}
template <>
inline void gguf_chunk16<kGGUFFormatNVFP4>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 64u) * 36u;
    const uint sub = (col % 64u) / 16u;
    const float scale = gguf_ue4m3_half(b[sub]);
    device const uchar* q = b + 4u + sub * 8u;
    for (uint j = 0u; j < 8u; ++j) {
        w[j] = gguf_kvalues_fp4[q[j] & 0x0Fu] * scale;
        w[j + 8u] = gguf_kvalues_fp4[q[j] >> 4] * scale;
    }
}

/// The same, choosing the format at run time (for kernels built once with
/// the format in a function constant, where the switch folds away).
static inline void gguf_chunk16_any(uint format, device const uchar* row, uint col, thread float* w) {
    switch (format) {
    case kGGUFFormatQ3K: gguf_chunk16<kGGUFFormatQ3K>(row, col, w); break;
    case kGGUFFormatQ4K: gguf_chunk16<kGGUFFormatQ4K>(row, col, w); break;
    case kGGUFFormatQ5K: gguf_chunk16<kGGUFFormatQ5K>(row, col, w); break;
    case kGGUFFormatQ6K: gguf_chunk16<kGGUFFormatQ6K>(row, col, w); break;
    case kGGUFFormatIQ2_XXS: gguf_chunk16<kGGUFFormatIQ2_XXS>(row, col, w); break;
    case kGGUFFormatIQ2_XS: gguf_chunk16<kGGUFFormatIQ2_XS>(row, col, w); break;
    case kGGUFFormatIQ2_S: gguf_chunk16<kGGUFFormatIQ2_S>(row, col, w); break;
    case kGGUFFormatIQ3_XXS: gguf_chunk16<kGGUFFormatIQ3_XXS>(row, col, w); break;
    case kGGUFFormatIQ3_S: gguf_chunk16<kGGUFFormatIQ3_S>(row, col, w); break;
    case kGGUFFormatIQ4_NL: gguf_chunk16<kGGUFFormatIQ4_NL>(row, col, w); break;
    case kGGUFFormatIQ4_XS: gguf_chunk16<kGGUFFormatIQ4_XS>(row, col, w); break;
    case kGGUFFormatQ4_0: gguf_chunk16<kGGUFFormatQ4_0>(row, col, w); break;
    case kGGUFFormatQ4_1: gguf_chunk16<kGGUFFormatQ4_1>(row, col, w); break;
    case kGGUFFormatQ5_0: gguf_chunk16<kGGUFFormatQ5_0>(row, col, w); break;
    case kGGUFFormatQ5_1: gguf_chunk16<kGGUFFormatQ5_1>(row, col, w); break;
    case kGGUFFormatQ2_0: gguf_chunk16<kGGUFFormatQ2_0>(row, col, w); break;
    case kGGUFFormatNVFP4: gguf_chunk16<kGGUFFormatNVFP4>(row, col, w); break;
    case kGGUFFormatIQ1_S: gguf_chunk16<kGGUFFormatIQ1_S>(row, col, w); break;
    case kGGUFFormatIQ1_M: gguf_chunk16<kGGUFFormatIQ1_M>(row, col, w); break;
    default: gguf_chunk16<kGGUFFormatQ8_0>(row, col, w); break;
    }
}

/// Test hook: decodes `rows` rows of `columns` values from `src` (rows packed
/// back to back) into float, one thread per sixteen-value chunk.
kernel void gguf_decode_rows_f32(
    device const uchar* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& format [[buffer(2)]],
    constant uint& columns [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint chunksPerRow = columns / 16u;
    if (gid >= rows * chunksPerRow) return;
    const uint r = gid / chunksPerRow;
    const uint col = (gid % chunksPerRow) * 16u;
    float w[16];
    gguf_chunk16_any(format, src + r * gguf_row_bytes(format, columns), col, w);
    for (uint l = 0u; l < 16u; ++l) dst[r * columns + col + l] = w[l];
}
