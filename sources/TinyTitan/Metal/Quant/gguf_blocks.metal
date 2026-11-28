#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// GGUF K-quant and Q8_0 blocks, decoded sixteen weights at a time.
//
// Routed experts installed from a GGUF keep the file's blocks byte for byte
// (see docs/gguf-import-plan.md). A matrix row is a run of blocks: 256 values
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

static inline float gguf_fp16(device const uchar* p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8))));
}

/// Bytes in one row of `columns` values.
static inline uint gguf_row_bytes(uint format, uint columns) {
    switch (format) {
    case kGGUFFormatQ3K: return columns / 256u * 110u;
    case kGGUFFormatQ4K: return columns / 256u * 144u;
    case kGGUFFormatQ5K: return columns / 256u * 176u;
    case kGGUFFormatQ6K: return columns / 256u * 210u;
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
    device const uchar* q = b + 16u + j * 32u + l0;
    for (uint l = 0u; l < 16u; ++l) {
        const uint v = high != 0u ? (q[l] >> 4) : (q[l] & 0x0Fu);
        w[l] = d1 * float(v) - m1;
    }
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
    device const uchar* qh = b + 16u + l0;
    device const uchar* q = b + 48u + j * 32u + l0;
    for (uint l = 0u; l < 16u; ++l) {
        const uint v = (high != 0u ? (q[l] >> 4) : (q[l] & 0x0Fu)) + (((qh[l] >> is) & 1u) << 4);
        w[l] = d1 * float(v) - m1;
    }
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
    device const uchar* ql = b + n * 64u + (qd % 2u) * 32u + l0;
    device const uchar* qh = b + 128u + n * 32u + l0;
    const uint lowShift = qd >= 2u ? 4u : 0u;
    const uint highShift = 2u * qd;
    for (uint l = 0u; l < 16u; ++l) {
        const int v = int(((ql[l] >> lowShift) & 0x0Fu) | (((qh[l] >> highShift) & 3u) << 4)) - 32;
        w[l] = dl * float(v);
    }
}

// Q8_0 (34 / 32): d, int8 qs[32].
template <>
inline void gguf_chunk16<kGGUFFormatQ8_0>(device const uchar* row, uint col, thread float* w) {
    device const uchar* b = row + (col / 32u) * 34u;
    const float d = gguf_fp16(b);
    device const uchar* q = b + 2u + (col % 32u);
    for (uint l = 0u; l < 16u; ++l) w[l] = d * float(as_type<char>(q[l]));
}

/// The same, choosing the format at run time (for kernels built once with
/// the format in a function constant, where the switch folds away).
static inline void gguf_chunk16_any(uint format, device const uchar* row, uint col, thread float* w) {
    switch (format) {
    case kGGUFFormatQ3K: gguf_chunk16<kGGUFFormatQ3K>(row, col, w); break;
    case kGGUFFormatQ4K: gguf_chunk16<kGGUFFormatQ4K>(row, col, w); break;
    case kGGUFFormatQ5K: gguf_chunk16<kGGUFFormatQ5K>(row, col, w); break;
    case kGGUFFormatQ6K: gguf_chunk16<kGGUFFormatQ6K>(row, col, w); break;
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
