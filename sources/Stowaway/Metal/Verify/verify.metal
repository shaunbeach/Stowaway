#include <metal_stdlib>
using namespace metal;

// ============================================================================
// verify — decode-style kernels over N rows for speculative verification
// (docs/studies/qwen4-dflash.md, phase 5).
//
// verify_int8_gemv_t<T>: the 8-bit affine GEMV of `dequant_int8_gemv_vec`
// (Quant/dequant_int8.metal) for T input rows at once. Each weight block is
// loaded once and applied to every row; each row keeps its own accumulator and
// performs exactly the decode kernel's operations in the decode kernel's
// order, so row t's output is bit-identical to `dequant_int8_gemv_vec` on
// x[t]. One simdgroup per output row, 8 rows a threadgroup of 256, as there.
//
//   x: [T][xStride] half     y: [T][yStride] half
// ============================================================================

constant constexpr uint kVerifyGroupSize = 64;

// R output rows a simdgroup (8 simdgroups, 8R rows a threadgroup): one load
// and conversion of each input block serves R weight rows, and each output
// row's own operations are unchanged, so R changes speed, not bits.
template <uint T, uint R>
static inline void verify_int8_gemv_body(
    device const uint8_t* W, device const bfloat* scales, device const bfloat* biases,
    device const half* x, device half* y, uint M, uint N, uint xStride, uint yStride,
    uint tg_idx, uint sg_idx, uint lane)
{
    const uint row0 = (tg_idx * 8u + sg_idx) * R;
    if (row0 >= M) return;
    const uint n_groups = N / kVerifyGroupSize;
    // Rows past M repeat the last row (read, never written).
    uint rowOf[R];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) rowOf[r] = min(row0 + r, M - 1u);

    float acc[R][T];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) _Pragma("clang loop unroll(full)") for (uint t = 0; t < T; ++t) acc[r][t] = 0.0f;
    const uint full_blocks = n_groups / 4u;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint base = blk * 256u + lane * 8u;
        const uint g = blk * 4u + (lane >> 3);
        float q[R][8], s[R], b[R];
        _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) {
            device const ushort* wp = (device const ushort*)(W + rowOf[r] * N + base);
            const uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
            q[r][0] = float(w0 & 0xFFu); q[r][1] = float(w0 >> 8);
            q[r][2] = float(w1 & 0xFFu); q[r][3] = float(w1 >> 8);
            q[r][4] = float(w2 & 0xFFu); q[r][5] = float(w2 >> 8);
            q[r][6] = float(w3 & 0xFFu); q[r][7] = float(w3 >> 8);
            s[r] = float(scales[rowOf[r] * n_groups + g]);
            b[r] = float(biases[rowOf[r] * n_groups + g]);
        }
        _Pragma("clang loop unroll(full)") for (uint t = 0; t < T; ++t) {
            device const half* xt = x + t * xStride;
            const half4 xa = *((device const half4*)(xt + base));
            const half4 xb = *((device const half4*)(xt + base + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) {
                float dot = 0.0f;
                dot = fma(q[r][0], e0, dot); dot = fma(q[r][1], e1, dot);
                dot = fma(q[r][2], e2, dot); dot = fma(q[r][3], e3, dot);
                dot = fma(q[r][4], e4, dot); dot = fma(q[r][5], e5, dot);
                dot = fma(q[r][6], e6, dot); dot = fma(q[r][7], e7, dot);
                acc[r][t] = fma(s[r], dot, acc[r][t]);
                acc[r][t] = fma(b[r], sum, acc[r][t]);
            }
        }
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const uint i0 = g * kVerifyGroupSize + lane * 2u;
        _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) {
            device const uint8_t* W_row = W + rowOf[r] * N;
            const float q0 = float(uint(W_row[i0])), q1 = float(uint(W_row[i0 + 1u]));
            const float sg = float(scales[rowOf[r] * n_groups + g]), bg = float(biases[rowOf[r] * n_groups + g]);
            _Pragma("clang loop unroll(full)") for (uint t = 0; t < T; ++t) {
                device const half* xt = x + t * xStride;
                const float x0 = float(xt[i0]);
                const float x1 = float(xt[i0 + 1u]);
                const float dot = q0 * x0 + q1 * x1;
                acc[r][t] = fma(sg, dot, acc[r][t]);
                acc[r][t] = fma(bg, x0 + x1, acc[r][t]);
            }
        }
    }
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) {
        _Pragma("clang loop unroll(full)") for (uint t = 0; t < T; ++t) {
            const float total = simd_sum(acc[r][t]);
            if (lane == 0 && row0 + r < M) y[t * yStride + row0 + r] = half(total);
        }
    }
}

template <uint T, uint R>
[[kernel, max_total_threads_per_threadgroup(256)]]
void verify_int8_gemv(
    device const uint8_t* W       [[buffer(0)]],
    device const bfloat*  scales  [[buffer(1)]],
    device const bfloat*  biases  [[buffer(2)]],
    device const half*    x       [[buffer(3)]],
    device half*          y       [[buffer(4)]],
    constant uint&        M       [[buffer(5)]],
    constant uint&        N       [[buffer(6)]],
    constant uint&        xStride [[buffer(7)]],
    constant uint&        yStride [[buffer(8)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]])
{
    verify_int8_gemv_body<T, R>(W, scales, biases, x, y, M, N, xStride, yStride, tg_idx, sg_idx, lane);
}

#define VERIFY_GEMV(T, R) \
    template [[host_name("verify_int8_gemv_t" #T "_r" #R)]] [[kernel]] void verify_int8_gemv<T, R>( \
        device const uint8_t*, device const bfloat*, device const bfloat*, device const half*, \
        device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
#define VERIFY_GEMV_R(R) \
    VERIFY_GEMV(1, R) VERIFY_GEMV(2, R) VERIFY_GEMV(3, R) VERIFY_GEMV(4, R) \
    VERIFY_GEMV(5, R) VERIFY_GEMV(6, R) VERIFY_GEMV(7, R) VERIFY_GEMV(8, R)
VERIFY_GEMV_R(1) VERIFY_GEMV_R(2) VERIFY_GEMV_R(4)

// ----------------------------------------------------------------------------
// The input rows split across S simdgroups that share the same R weight rows:
// simdgroup (slot, part) of the 8 computes weight rows of `slot` for input
// rows part*Tp … part*Tp + Tp - 1 (those below `rowsTotal`). The S simdgroups
// sit in one threadgroup, so the weight rows come from DRAM once and from
// cache S - 1 times, and each keeps at most Tp accumulators a weight row,
// under the register count where the single-simdgroup kernel loses occupancy
// (past 4 input rows at R = 2). Arithmetic per output row is unchanged.
// ----------------------------------------------------------------------------

template <uint Tp, uint R, uint S>
static inline void verify_int8_gemv_split_body(
    device const uint8_t* W, device const bfloat* scales, device const bfloat* biases,
    device const half* x, device half* y, uint M, uint N, uint xStride, uint yStride, uint rowsTotal,
    uint tg_idx, uint sg_idx, uint lane)
{
    const uint slot = sg_idx / S, part = sg_idx % S;
    const uint row0 = (tg_idx * (8u / S) + slot) * R;
    if (row0 >= M) return;
    const uint t0 = part * Tp;
    if (t0 >= rowsTotal) return;
    const uint tn = min(Tp, rowsTotal - t0);
    const uint n_groups = N / kVerifyGroupSize;
    uint rowOf[R];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) rowOf[r] = min(row0 + r, M - 1u);
    device const half* xbase = x + t0 * xStride;

    float acc[R][Tp];
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r)
        _Pragma("clang loop unroll(full)") for (uint t = 0; t < Tp; ++t) acc[r][t] = 0.0f;
    const uint full_blocks = n_groups / 4u;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint base = blk * 256u + lane * 8u;
        const uint g = blk * 4u + (lane >> 3);
        float q[R][8], s[R], b[R];
        _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) {
            device const ushort* wp = (device const ushort*)(W + rowOf[r] * N + base);
            const uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
            q[r][0] = float(w0 & 0xFFu); q[r][1] = float(w0 >> 8);
            q[r][2] = float(w1 & 0xFFu); q[r][3] = float(w1 >> 8);
            q[r][4] = float(w2 & 0xFFu); q[r][5] = float(w2 >> 8);
            q[r][6] = float(w3 & 0xFFu); q[r][7] = float(w3 >> 8);
            s[r] = float(scales[rowOf[r] * n_groups + g]);
            b[r] = float(biases[rowOf[r] * n_groups + g]);
        }
        _Pragma("clang loop unroll(full)") for (uint t = 0; t < Tp; ++t) {
            // Rows past `tn` read row 0 again and are never stored.
            device const half* xt = xbase + (t < tn ? t : 0u) * xStride;
            const half4 xa = *((device const half4*)(xt + base));
            const half4 xb = *((device const half4*)(xt + base + 4u));
            const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
            const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
            const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
            _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) {
                float dot = 0.0f;
                dot = fma(q[r][0], e0, dot); dot = fma(q[r][1], e1, dot);
                dot = fma(q[r][2], e2, dot); dot = fma(q[r][3], e3, dot);
                dot = fma(q[r][4], e4, dot); dot = fma(q[r][5], e5, dot);
                dot = fma(q[r][6], e6, dot); dot = fma(q[r][7], e7, dot);
                acc[r][t] = fma(s[r], dot, acc[r][t]);
                acc[r][t] = fma(b[r], sum, acc[r][t]);
            }
        }
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const uint i0 = g * kVerifyGroupSize + lane * 2u;
        _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) {
            device const uint8_t* W_row = W + rowOf[r] * N;
            const float q0 = float(uint(W_row[i0])), q1 = float(uint(W_row[i0 + 1u]));
            const float sg = float(scales[rowOf[r] * n_groups + g]), bg = float(biases[rowOf[r] * n_groups + g]);
            _Pragma("clang loop unroll(full)") for (uint t = 0; t < Tp; ++t) {
                device const half* xt = xbase + (t < tn ? t : 0u) * xStride;
                const float x0 = float(xt[i0]);
                const float x1 = float(xt[i0 + 1u]);
                const float dot = q0 * x0 + q1 * x1;
                acc[r][t] = fma(sg, dot, acc[r][t]);
                acc[r][t] = fma(bg, x0 + x1, acc[r][t]);
            }
        }
    }
    _Pragma("clang loop unroll(full)") for (uint r = 0; r < R; ++r) {
        _Pragma("clang loop unroll(full)") for (uint t = 0; t < Tp; ++t) {
            const float total = simd_sum(acc[r][t]);
            if (lane == 0 && row0 + r < M && t < tn) y[(t0 + t) * yStride + row0 + r] = half(total);
        }
    }
}

template <uint Tp, uint R, uint S>
[[kernel, max_total_threads_per_threadgroup(256)]]
void verify_int8_gemv_split(
    device const uint8_t* W         [[buffer(0)]],
    device const bfloat*  scales    [[buffer(1)]],
    device const bfloat*  biases    [[buffer(2)]],
    device const half*    x         [[buffer(3)]],
    device half*          y         [[buffer(4)]],
    constant uint&        M         [[buffer(5)]],
    constant uint&        N         [[buffer(6)]],
    constant uint&        xStride   [[buffer(7)]],
    constant uint&        yStride   [[buffer(8)]],
    constant uint&        rowsTotal [[buffer(9)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]])
{
    verify_int8_gemv_split_body<Tp, R, S>(W, scales, biases, x, y, M, N, xStride, yStride, rowsTotal,
                                          tg_idx, sg_idx, lane);
}

#define VERIFY_GEMV_SPLIT(Tp, R, S) \
    template [[host_name("verify_int8_gemv_split_t" #Tp "_r" #R "_s" #S)]] [[kernel]] \
    void verify_int8_gemv_split<Tp, R, S>( \
        device const uint8_t*, device const bfloat*, device const bfloat*, device const half*, \
        device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, \
        uint, uint, uint);
#define VERIFY_GEMV_SPLIT_RS(R, S) \
    VERIFY_GEMV_SPLIT(1, R, S) VERIFY_GEMV_SPLIT(2, R, S) VERIFY_GEMV_SPLIT(3, R, S) VERIFY_GEMV_SPLIT(4, R, S)
VERIFY_GEMV_SPLIT_RS(1, 2) VERIFY_GEMV_SPLIT_RS(2, 2) VERIFY_GEMV_SPLIT_RS(4, 2)
VERIFY_GEMV_SPLIT_RS(1, 4) VERIFY_GEMV_SPLIT_RS(2, 4) VERIFY_GEMV_SPLIT_RS(4, 4)

// ---------------------------------------------------------------------------
// Copies for the multi-row verify pass

/// Copies `count` 16-bit words. The pass saves and restores small per-row
/// buffers between compute stages; a blit encoder there switches the GPU out
/// of compute and back for a few KiB, so the copies stay compute dispatches.
kernel void verify_copy_u16(
    device const ushort* src   [[buffer(0)]],
    device ushort*       dst   [[buffer(1)]],
    constant uint&       count [[buffer(2)]],
    uint                 i     [[thread_position_in_grid]])
{
    if (i < count) dst[i] = src[i];
}
