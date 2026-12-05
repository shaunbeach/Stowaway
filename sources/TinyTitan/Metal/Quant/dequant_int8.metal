#include <metal_stdlib>
using namespace metal;

// ============================================================================
// dequant_int8 — MLX `affine` 8-bit dequant.
//
// Layout per weight row of length N:
//   q       : N unsigned bytes, range 0..255.
//   scales  : N/64 BF16, one per group of 64.
//   biases  : N/64 BF16, one per group of 64.
//   value   : w[i] = float(q[i]) * scale[i/64] + bias[i/64].
//
// Fused dequant + GEMV for the router and shared expert projections.
// ============================================================================

constant constexpr uint kInt8GroupSize = 64;
constant constexpr uint kRowsPerTGInt8 = 8;
constant uint FC_INT8_M [[function_constant(70)]];
constant uint FC_INT8_N [[function_constant(71)]];
constant bool FC_INT8_USE_FC [[function_constant(72)]];
constant uint FC_SHARED_INT8_ROWS_PER_TG [[function_constant(73)]];
// Unset/false = gelu_pytorch_tanh, true = silu (Qwen 3.6 SwiGLU).
constant bool FC_SHARED_INT8_ACT_SILU [[function_constant(74)]];
// Two weight bytes as one ushort and two x values as one half2, the host
// having checked both are aligned for it. The values are the same bytes and
// halves, and the arithmetic after the loads is untouched, so the result is
// bit-identical to the byte-at-a-time loads.
constant bool FC_INT8_PAIR_LOADS [[function_constant(75)]];

static inline bool int8_pair_loads() {
    return is_function_constant_defined(FC_INT8_PAIR_LOADS) && FC_INT8_PAIR_LOADS;
}
constant constexpr float kInt8GeluSqrt2OverPi = 0.7978845608028654f;
constant constexpr float kInt8GeluCubicCoeff  = 0.044715f;

static inline uint int8_fc_m(constant uint& M) {
    return (is_function_constant_defined(FC_INT8_USE_FC) &&
            FC_INT8_USE_FC &&
            is_function_constant_defined(FC_INT8_M)) ? FC_INT8_M : M;
}

static inline uint int8_fc_n(constant uint& N) {
    return (is_function_constant_defined(FC_INT8_USE_FC) &&
            FC_INT8_USE_FC &&
            is_function_constant_defined(FC_INT8_N)) ? FC_INT8_N : N;
}
static inline uint shared_int8_rows_per_tg() {
    return is_function_constant_defined(FC_SHARED_INT8_ROWS_PER_TG)
        ? FC_SHARED_INT8_ROWS_PER_TG
        : kRowsPerTGInt8;
}

inline float int8_gelu_pytorch_tanh(float x) {
    float x3 = x * x * x;
    float inner = kInt8GeluSqrt2OverPi * (x + kInt8GeluCubicCoeff * x3);
    inner = clamp(inner, -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float int8_hidden_activation(float x) {
    if (is_function_constant_defined(FC_SHARED_INT8_ACT_SILU) &&
        FC_SHARED_INT8_ACT_SILU) {
        return x / (1.0f + exp(-x));
    }
    return int8_gelu_pytorch_tanh(x);
}

// y[m] = sum_{n} W[m, n] * x[n]. One-SIMD-per-row variant: 32 threads
// cooperate on a single output row, each handling 2 elements per group of 64.
// Mirror of `dequant_int4_gemv_simd` but with one byte per element (no nibble
// unpack). Dispatch: threadgroupsPerGrid=(M,1,1), threadsPerThreadgroup=(32,1,1).
// See `dequant_int4_gemv_simd` for the multi-row-per-TG rationale; same trick
// applied here so the M=2112/2816 shared MLP GEMVs and the M=262144 lm_head
// stay in the GPU's preferred 256-thread/TG zone.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int8_gemv_simd(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    x      [[buffer(3)]],
    device half*          y      [[buffer(4)]],
    constant uint&        M      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    uint                  tg_idx [[threadgroup_position_in_grid]],
    uint                  sg_idx [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    const uint MM = int8_fc_m(M);
    const uint NN = int8_fc_n(N);
    const uint row = tg_idx * kRowsPerTGInt8 + sg_idx;
    if (row >= MM) return;
    const uint n_groups = NN / kInt8GroupSize;
    device const uint8_t* W_row = W      + uint(row) * NN;
    device const bfloat*  s_row = scales + uint(row) * n_groups;
    device const bfloat*  b_row = biases + uint(row) * n_groups;

    float acc = 0.0f;
    for (uint g = 0; g < n_groups; ++g) {
        float s = float(s_row[g]);
        float b = float(b_row[g]);
        uint i0 = g * kInt8GroupSize + lane * 2;
        uint i1 = i0 + 1;
        float q0, q1, x0, x1;
        if (int8_pair_loads()) {
            const uint w = *((device const ushort*)(W_row + i0));
            const half2 xx = *((device const half2*)(x + i0));
            q0 = float(w & 0xFFu);
            q1 = float(w >> 8);
            x0 = float(xx.x);
            x1 = float(xx.y);
        } else {
            q0 = float(uint(W_row[i0]));
            q1 = float(uint(W_row[i1]));
            x0 = float(x[i0]);
            x1 = float(x[i1]);
        }
        float dot_qx = q0 * x0 + q1 * x1;
        float sum_x  = x0 + x1;
        acc = fma(s, dot_qx, acc);
        acc = fma(b, sum_x,  acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = half(acc);
    }
}

// Vectorized 8-bit GEMV, the int8 counterpart of `dequant_int4_gemv_simd_body`.
//
// `dequant_int8_gemv_simd` gives each lane 2 bytes of a 64-byte group per
// iteration and reloads the group's scale/bias in every lane; with the
// weights coming from DRAM rather than cache it measured 78-95 GB/s at the
// decode shapes against the int4 kernel's steady ~104. Here a lane reads 8
// contiguous bytes (four ushort loads -- resident tensors are only 2-byte
// aligned, see the int4 body) and two half4 of x, so one pass of the 32
// lanes covers 256 bytes = 4 groups, 8 lanes per group. The affine factoring
// s*sum(q*x) + b*sum(x) is kept per group; groups past the last full block
// take the 2-bytes-per-lane path.
static inline void dequant_int8_gemv_vec_body(
    device const uint8_t* W,
    device const bfloat*  scales,
    device const bfloat*  biases,
    device const half*    x,
    device half*          y,
    uint                  M,
    uint                  N,
    uint                  rows_per_tg,
    uint                  tg_idx,
    uint                  sg_idx,
    uint                  lane
) {
    const uint row = tg_idx * rows_per_tg + sg_idx;
    if (row >= M) return;
    const uint n_groups = N / kInt8GroupSize;
    device const uint8_t* W_row = W      + uint(row) * N;
    device const bfloat*  s_row = scales + uint(row) * n_groups;
    device const bfloat*  b_row = biases + uint(row) * n_groups;

    float acc = 0.0f;
    const uint full_blocks = n_groups / 4u;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint base = blk * 256u + lane * 8u;
        device const ushort* wp = (device const ushort*)(W_row + base);
        const uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
        const uint g = blk * 4u + (lane >> 3);
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const half4 xa = *((device const half4*)(x + base));
        const half4 xb = *((device const half4*)(x + base + 4u));
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        float dot = 0.0f;
        dot = fma(float(w0 & 0xFFu), e0, dot); dot = fma(float(w0 >> 8), e1, dot);
        dot = fma(float(w1 & 0xFFu), e2, dot); dot = fma(float(w1 >> 8), e3, dot);
        dot = fma(float(w2 & 0xFFu), e4, dot); dot = fma(float(w2 >> 8), e5, dot);
        dot = fma(float(w3 & 0xFFu), e6, dot); dot = fma(float(w3 >> 8), e7, dot);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        acc = fma(s, dot, acc);
        acc = fma(b, sum, acc);
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const uint i0 = g * kInt8GroupSize + lane * 2u;
        const float x0 = float(x[i0]);
        const float x1 = float(x[i0 + 1u]);
        const float dot = float(uint(W_row[i0])) * x0 + float(uint(W_row[i0 + 1u])) * x1;
        acc = fma(float(s_row[g]), dot, acc);
        acc = fma(float(b_row[g]), x0 + x1, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        y[row] = half(acc);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_int8_gemv_vec(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    x      [[buffer(3)]],
    device half*          y      [[buffer(4)]],
    constant uint&        M      [[buffer(5)]],
    constant uint&        N      [[buffer(6)]],
    uint                  tg_idx [[threadgroup_position_in_grid]],
    uint                  sg_idx [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    dequant_int8_gemv_vec_body(W, scales, biases, x, y, int8_fc_m(M), int8_fc_n(N),
                               kRowsPerTGInt8, tg_idx, sg_idx, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void shared_int8_gate_up_act_simd(
    device const uint8_t* gateW      [[buffer(0)]],
    device const bfloat*  gateScales [[buffer(1)]],
    device const bfloat*  gateBiases [[buffer(2)]],
    device const uint8_t* upW        [[buffer(3)]],
    device const bfloat*  upScales   [[buffer(4)]],
    device const bfloat*  upBiases   [[buffer(5)]],
    device const half*    x          [[buffer(6)]],
    device half*          act        [[buffer(7)]],
    constant uint&        M          [[buffer(8)]],
    constant uint&        N          [[buffer(9)]],
    uint                  tg_idx     [[threadgroup_position_in_grid]],
    uint                  sg_idx     [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]]
) {
    const uint MM = int8_fc_m(M);
    const uint NN = int8_fc_n(N);
    const uint row = tg_idx * shared_int8_rows_per_tg() + sg_idx;
    if (row >= MM) return;
    const uint n_groups = NN / kInt8GroupSize;
    device const uint8_t* gate_row = gateW + row * NN;
    device const uint8_t* up_row = upW + row * NN;
    device const bfloat* gate_s_row = gateScales + row * n_groups;
    device const bfloat* gate_b_row = gateBiases + row * n_groups;
    device const bfloat* up_s_row = upScales + row * n_groups;
    device const bfloat* up_b_row = upBiases + row * n_groups;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    for (uint g = 0; g < n_groups; ++g) {
        uint i0 = g * kInt8GroupSize + lane * 2u;
        uint i1 = i0 + 1u;
        float x0, x1, g0, g1, u0, u1;
        if (int8_pair_loads()) {
            const half2 xx = *((device const half2*)(x + i0));
            const uint gw = *((device const ushort*)(gate_row + i0));
            const uint uw = *((device const ushort*)(up_row + i0));
            x0 = float(xx.x); x1 = float(xx.y);
            g0 = float(gw & 0xFFu); g1 = float(gw >> 8);
            u0 = float(uw & 0xFFu); u1 = float(uw >> 8);
        } else {
            x0 = float(x[i0]); x1 = float(x[i1]);
            g0 = float(uint(gate_row[i0])); g1 = float(uint(gate_row[i1]));
            u0 = float(uint(up_row[i0])); u1 = float(uint(up_row[i1]));
        }
        float sum_x = x0 + x1;

        float gate_dot = g0 * x0
                       + g1 * x1;
        gate_acc = fma(float(gate_s_row[g]), gate_dot, gate_acc);
        gate_acc = fma(float(gate_b_row[g]), sum_x, gate_acc);

        float up_dot = u0 * x0
                     + u1 * x1;
        up_acc = fma(float(up_s_row[g]), up_dot, up_acc);
        up_acc = fma(float(up_b_row[g]), sum_x, up_acc);
    }

    gate_acc = simd_sum(gate_acc);
    up_acc = simd_sum(up_acc);
    if (lane == 0) {
        float gate_half = float(half(gate_acc));
        float up_half = float(half(up_acc));
        act[row] = half(int8_hidden_activation(gate_half) * up_half);
    }
}

// Shared-expert scalar gate for a block of rows, in one dispatch:
//   y[r, :] *= sigmoid(dot(w, x[r, :]))
// One simdgroup per row. The dot product repeats `dequant_int8_gemv_simd`
// (isInt8 != 0) or `bf16_gemv_simd` (isInt8 == 0) lane for lane, and the
// gate is rounded to half before the sigmoid as the two-kernel path stores
// it, so the result is bit-identical to one GEMV plus one
// `sigmoid_scalar_mul_fp16` per row -- 2 * rows dispatches it replaces.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void shared_scalar_gate_rows(
    device const uchar*   W        [[buffer(0)]],
    device const bfloat*  scales   [[buffer(1)]],
    device const bfloat*  biases   [[buffer(2)]],
    device const half*    x        [[buffer(3)]],
    device half*          y        [[buffer(4)]],
    constant uint&        rows     [[buffer(5)]],
    constant uint&        N        [[buffer(6)]],
    constant uint&        isInt8   [[buffer(7)]],
    uint                  tg_idx   [[threadgroup_position_in_grid]],
    uint                  sg_idx   [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    const uint row = tg_idx * 8u + sg_idx;
    if (row >= rows) return;
    device const half* x_row = x + row * N;
    float acc = 0.0f;
    if (isInt8 != 0u) {
        const uint n_groups = N / kInt8GroupSize;
        for (uint g = 0; g < n_groups; ++g) {
            float s = float(scales[g]);
            float b = float(biases[g]);
            uint i0 = g * kInt8GroupSize + lane * 2;
            uint i1 = i0 + 1;
            float q0 = float(uint(W[i0]));
            float q1 = float(uint(W[i1]));
            float x0 = float(x_row[i0]);
            float x1 = float(x_row[i1]);
            float dot_qx = q0 * x0 + q1 * x1;
            float sum_x  = x0 + x1;
            acc = fma(s, dot_qx, acc);
            acc = fma(b, sum_x,  acc);
        }
    } else {
        device const bfloat* w = reinterpret_cast<device const bfloat*>(W);
        for (uint base = 0; base < N; base += 64u) {
            const uint first = base + lane * 2u;
            acc = fma(float(w[first]), float(x_row[first]), acc);
            acc = fma(float(w[first + 1u]), float(x_row[first + 1u]), acc);
        }
    }
    const float g = float(half(simd_sum(acc)));
    const float denom = 1.0f + exp(-g);
    device half* y_row = y + row * N;
    for (uint i = lane; i < N; i += 32u) {
        y_row[i] = half(float(y_row[i]) / denom);
    }
}
