#include <metal_stdlib>
using namespace metal;

// ============================================================================
// fused.metal — current decode fusions:
//   fused_qkv_epilogue:     per-head Q/K/V RMSNorm + NeoX RoPE after projection.
// ============================================================================

constant constexpr uint kFusedThreads        = 256;
constant constexpr uint kFusedMaxSimdGroups  = kFusedThreads / 32;  // 8
constant constexpr uint kFusedMaxHeadDim     = 512;
constant uint FC_FUSED_D [[function_constant(80)]];
constant uint FC_FUSED_N [[function_constant(81)]];
constant uint FC_FUSED_HEAD_DIM [[function_constant(82)]];
constant uint FC_FUSED_NUM_Q_HEADS [[function_constant(83)]];
constant uint FC_FUSED_NUM_KV_HEADS [[function_constant(84)]];
constant uint FC_FUSED_ROTARY [[function_constant(85)]];
constant bool FC_FUSED_USE_FC [[function_constant(86)]];

static inline bool fused_use_fc() {
    return is_function_constant_defined(FC_FUSED_USE_FC) && FC_FUSED_USE_FC;
}

static inline uint fused_fc_head_dim(constant uint& head_dim) {
    return (fused_use_fc() && is_function_constant_defined(FC_FUSED_HEAD_DIM)) ? FC_FUSED_HEAD_DIM : head_dim;
}

static inline uint fused_fc_num_q_heads(constant uint& num_q_heads) {
    return (fused_use_fc() && is_function_constant_defined(FC_FUSED_NUM_Q_HEADS)) ? FC_FUSED_NUM_Q_HEADS : num_q_heads;
}

static inline uint fused_fc_num_kv_heads(constant uint& num_kv_heads) {
    return (fused_use_fc() && is_function_constant_defined(FC_FUSED_NUM_KV_HEADS)) ? FC_FUSED_NUM_KV_HEADS : num_kv_heads;
}

static inline uint fused_fc_rotary(constant uint& rotary) {
    return (fused_use_fc() && is_function_constant_defined(FC_FUSED_ROTARY)) ? FC_FUSED_ROTARY : rotary;
}

inline void fused_rope_neox_pair(thread float& x0,
                                 thread float& x1,
                                 uint pair_index,
                                 uint head_dim,
                                 float position,
                                 float theta_base)
{
    const float exponent = -float(2u * pair_index) / float(head_dim);
    const float freq     = pow(theta_base, exponent);
    const float angle    = position * freq;
    const float c = cos(angle);
    const float s = sin(angle);
    const float r0 = x0 * c - x1 * s;
    const float r1 = x0 * s + x1 * c;
    x0 = r0;
    x1 = r1;
}

// ============================================================================
// fused_qkv_epilogue — per-head Q/K/V post-processing.
//
// Replaces the cb1 chain after Q/K/V projection:
//     rmsnorm_bf16w_perhead(Q, q_norm) -> rmsnorm_bf16w_perhead(K, k_norm)
//     -> rmsnorm_no_scale_perhead(V) -> rope_neox(Q) -> rope_neox(K)
//
// One threadgroup owns one logical head. Q and K use BF16 weights shared across
// heads; V uses no-scale RMSNorm. For Q/K, the normalized per-head values are
// rounded to half in threadgroup memory before RoPE, preserving the standalone
// kernel boundary where RMSNorm writes FP16 and RoPE reads FP16.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(kFusedThreads)]]
void fused_qkv_epilogue(
    device       half*   q              [[buffer(0)]],  // [num_q_heads, head_dim]
    device       half*   k              [[buffer(1)]],  // [num_kv_heads, head_dim]
    device       half*   v              [[buffer(2)]],  // [num_kv_heads, head_dim]
    device const bfloat* q_weight       [[buffer(3)]],  // [head_dim]
    device const bfloat* k_weight       [[buffer(4)]],  // [head_dim]
    constant     uint&   head_dim       [[buffer(5)]],
    constant     uint&   num_q_heads    [[buffer(6)]],
    constant     uint&   num_kv_heads   [[buffer(7)]],
    constant     uint&   position       [[buffer(8)]],
    constant     float&  theta_base     [[buffer(9)]],
    constant     uint&   rotated_pairs  [[buffer(10)]],
    constant     float&  rms_eps        [[buffer(11)]],
    uint  lid              [[thread_position_in_threadgroup]],
    uint  lsize            [[threads_per_threadgroup]],
    uint  simd_lane_id     [[thread_index_in_simdgroup]],
    uint  simd_group_id    [[simdgroup_index_in_threadgroup]],
    uint  simdgroups       [[simdgroups_per_threadgroup]],
    uint  head_group       [[threadgroup_position_in_grid]]
) {
    // K23: the half4 reinterpretation below requires 16-byte alignment of
    // these threadgroup arrays; declare it explicitly so the alignment holds
    // by construction instead of depending on the compiler's placement.
    alignas(16) threadgroup half  head_tg[kFusedMaxHeadDim];
    threadgroup float partial[kFusedMaxSimdGroups];

    const uint HD = fused_fc_head_dim(head_dim);
    const uint NQ = fused_fc_num_q_heads(num_q_heads);
    const uint NKV = fused_fc_num_kv_heads(num_kv_heads);
    const uint RP = fused_fc_rotary(rotated_pairs);

    const bool is_q = head_group < NQ;
    const bool is_k = !is_q && head_group < (NQ + NKV);
    const bool is_v = !is_q && !is_k && head_group < (NQ + 2u * NKV);
    if (!is_q && !is_k && !is_v) return;

    const uint local_head = is_q ? head_group : (head_group - NQ) % NKV;
    device half* dst = is_q ? (q + local_head * HD)
                    : (is_k ? (k + local_head * HD)
                            : (v + local_head * HD));
    device const half* src = dst;
    device const bfloat* w = is_q ? q_weight : k_weight;

    float acc = 0.0f;
    for (uint i = lid; i < HD; i += lsize) {
        float xv = float(src[i]);
        acc = fma(xv, xv, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        float sum = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        sum = simd_sum(sum);
        if (simd_lane_id == 0) {
            partial[0] = rsqrt(sum / float(HD) + rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = partial[0];
    for (uint i = lid; i < HD; i += lsize) {
        float xv = float(src[i]) * inv;
        if (!is_v) {
            xv *= float(w[i]);
        }
        head_tg[i] = half(xv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_v) {
        for (uint i = lid; i < HD; i += lsize) {
            dst[i] = head_tg[i];
        }
        return;
    }

    const uint half_dim = HD / 2u;
    for (uint pair = lid; pair < half_dim; pair += lsize) {
        float x0 = float(head_tg[pair]);
        float x1 = float(head_tg[half_dim + pair]);
        if (pair < RP) {
            fused_rope_neox_pair(x0, x1, pair, HD, float(position), theta_base);
        }
        dst[pair] = half(x0);
        dst[half_dim + pair] = half(x1);
    }
}

// ===========================================================================
// Fused hyper-connection gates (Qwen3.8-Flash-Next decode).
//
// The composed read is five dispatches -- grouped RMSNorm, down-GEMV, silu,
// up-GEMV, stream-reduce -- and the write is two. Measured at ~20 us each on
// this machine, that is launch cost, not work: the whole read moves ~3 MB.
// These three kernels do the same arithmetic in three dispatches. Every
// rounding point of the composed path is reproduced -- GEMV outputs to half,
// silu and sigmoid to half, acc/S to half -- so the result is bit-identical,
// which the golden checks because hyper-connections run on every decode layer.
//
// Helpers are copied rather than shared: each shader module compiles on its
// own, and matching the reduction tree exactly (256 threads, 8 simdgroups,
// same fma order) is what makes the RMS inverse identical to rmsnorm's.
// ===========================================================================

constant constexpr uint kHCThreads  = 256u;
constant constexpr uint kHCGroup    = 64u;      // affine group size
constant constexpr uint kHCMaxWide  = 10240u;   // streams * dim upper bound

static inline float hc_rms_inv(device const half* x, uint D, float eps,
                               uint lid, uint lsize, uint lane, uint sg, uint sgs,
                               threadgroup float* partial) {
    float acc = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        const float v = float(x[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = (lane < sgs) ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) partial[0] = rsqrt(v / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);   // partial reused by the next group
    return inv;
}

// One int4-affine row dot, x in threadgroup memory. Mirrors
// dequant_int4_gemv_simd_body term for term: same lane split, same fma order,
// same s*dot + b*sum factoring, so the float result is identical.
static inline float hc_int4_row_dot_tg(device const uint8_t* W_row,
                                       device const bfloat* s_row,
                                       device const bfloat* b_row,
                                       threadgroup const half* x,
                                       uint N, uint lane) {
    const uint n_groups = N / kHCGroup;
    const uint full_blocks = n_groups / 4u;
    float acc = 0.0f;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        device const ushort* wp = (device const ushort*)(W_row + byte_base);
        const uint w4 = uint(wp[0]) | (uint(wp[1]) << 16);
        const uint g  = blk * 4u + (lane >> 3);
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint elem = byte_base * 2u;
        const half4 xa = *((threadgroup const half4*)(x + elem));
        const half4 xb = *((threadgroup const half4*)(x + elem + 4u));
        const uint b0 =  w4        & 0xFFu;
        const uint b1 = (w4 >> 8)  & 0xFFu;
        const uint b2 = (w4 >> 16) & 0xFFu;
        const uint b3 = (w4 >> 24) & 0xFFu;
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        float dot = 0.0f;
        dot = fma(float(b0 & 0x0Fu), e0, dot); dot = fma(float(b0 >> 4), e1, dot);
        dot = fma(float(b1 & 0x0Fu), e2, dot); dot = fma(float(b1 >> 4), e3, dot);
        dot = fma(float(b2 & 0x0Fu), e4, dot); dot = fma(float(b2 >> 4), e5, dot);
        dot = fma(float(b3 & 0x0Fu), e6, dot); dot = fma(float(b3 >> 4), e7, dot);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        acc = fma(s, dot, acc);
        acc = fma(b, sum, acc);
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint8_t byte = W_row[g * (kHCGroup / 2u) + lane];
        const float x0 = float(x[g * kHCGroup + lane * 2u]);
        const float x1 = float(x[g * kHCGroup + lane * 2u + 1u]);
        float dot = fma(float(uint(byte & 0x0Fu)), x0, 0.0f);
        dot = fma(float(uint(byte >> 4)), x1, dot);
        acc = fma(s, dot, acc);
        acc = fma(b, x0 + x1, acc);
    }
    return simd_sum(acc);
}

// Same dot with x in device memory (the [lowRank] half vector).
static inline float hc_int4_row_dot_dev(device const uint8_t* W_row,
                                        device const bfloat* s_row,
                                        device const bfloat* b_row,
                                        device const half* x,
                                        uint N, uint lane) {
    const uint n_groups = N / kHCGroup;
    const uint full_blocks = n_groups / 4u;
    float acc = 0.0f;
    for (uint blk = 0; blk < full_blocks; ++blk) {
        const uint byte_base = blk * 128u + lane * 4u;
        device const ushort* wp = (device const ushort*)(W_row + byte_base);
        const uint w4 = uint(wp[0]) | (uint(wp[1]) << 16);
        const uint g  = blk * 4u + (lane >> 3);
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint elem = byte_base * 2u;
        const half4 xa = *((device const half4*)(x + elem));
        const half4 xb = *((device const half4*)(x + elem + 4u));
        const uint b0 =  w4        & 0xFFu;
        const uint b1 = (w4 >> 8)  & 0xFFu;
        const uint b2 = (w4 >> 16) & 0xFFu;
        const uint b3 = (w4 >> 24) & 0xFFu;
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w);
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w);
        float dot = 0.0f;
        dot = fma(float(b0 & 0x0Fu), e0, dot); dot = fma(float(b0 >> 4), e1, dot);
        dot = fma(float(b1 & 0x0Fu), e2, dot); dot = fma(float(b1 >> 4), e3, dot);
        dot = fma(float(b2 & 0x0Fu), e4, dot); dot = fma(float(b2 >> 4), e5, dot);
        dot = fma(float(b3 & 0x0Fu), e6, dot); dot = fma(float(b3 >> 4), e7, dot);
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
        acc = fma(s, dot, acc);
        acc = fma(b, sum, acc);
    }
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint8_t byte = W_row[g * (kHCGroup / 2u) + lane];
        const float x0 = float(x[g * kHCGroup + lane * 2u]);
        const float x1 = float(x[g * kHCGroup + lane * 2u + 1u]);
        float dot = fma(float(uint(byte & 0x0Fu)), x0, 0.0f);
        dot = fma(float(uint(byte >> 4)), x1, dot);
        acc = fma(s, dot, acc);
        acc = fma(b, x0 + x1, acc);
    }
    return simd_sum(acc);
}

// int8-affine row dots for Qwen4's 8-bit gates. Mirror
// dequant_int8_gemv_vec_body term for term (8 contiguous bytes a lane, 4 groups
// a pass, the same fma chain and s*dot + b*sum factoring), which is the kernel
// SlotGEMV dispatches for an 8-bit slot at an aligned x, so the fused gates
// produce the composed path's floats exactly.
#define HC_INT8_ROW_DOT(NAME, XSPACE)                                                  \
static inline float NAME(device const uint8_t* W_row,                                 \
                         device const bfloat* s_row,                                  \
                         device const bfloat* b_row,                                  \
                         XSPACE const half* x,                                        \
                         uint N, uint lane) {                                         \
    const uint n_groups = N / kHCGroup;                                               \
    const uint full_blocks = n_groups / 4u;                                           \
    float acc = 0.0f;                                                                 \
    for (uint blk = 0; blk < full_blocks; ++blk) {                                    \
        const uint base = blk * 256u + lane * 8u;                                     \
        device const ushort* wp = (device const ushort*)(W_row + base);               \
        const uint w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];                    \
        const uint g = blk * 4u + (lane >> 3);                                        \
        const float s = float(s_row[g]);                                              \
        const float b = float(b_row[g]);                                              \
        const half4 xa = *((XSPACE const half4*)(x + base));                          \
        const half4 xb = *((XSPACE const half4*)(x + base + 4u));                     \
        const float e0 = float(xa.x), e1 = float(xa.y), e2 = float(xa.z), e3 = float(xa.w); \
        const float e4 = float(xb.x), e5 = float(xb.y), e6 = float(xb.z), e7 = float(xb.w); \
        float dot = 0.0f;                                                             \
        dot = fma(float(w0 & 0xFFu), e0, dot); dot = fma(float(w0 >> 8), e1, dot);    \
        dot = fma(float(w1 & 0xFFu), e2, dot); dot = fma(float(w1 >> 8), e3, dot);    \
        dot = fma(float(w2 & 0xFFu), e4, dot); dot = fma(float(w2 >> 8), e5, dot);    \
        dot = fma(float(w3 & 0xFFu), e6, dot); dot = fma(float(w3 >> 8), e7, dot);    \
        const float sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;                      \
        acc = fma(s, dot, acc);                                                       \
        acc = fma(b, sum, acc);                                                       \
    }                                                                                 \
    for (uint g = full_blocks * 4u; g < n_groups; ++g) {                              \
        const uint i0 = g * kHCGroup + lane * 2u;                                     \
        const float x0 = float(x[i0]);                                                \
        const float x1 = float(x[i0 + 1u]);                                           \
        const float dot = float(uint(W_row[i0])) * x0 + float(uint(W_row[i0 + 1u])) * x1; \
        acc = fma(float(s_row[g]), dot, acc);                                         \
        acc = fma(float(b_row[g]), x0 + x1, acc);                                     \
    }                                                                                 \
    return simd_sum(acc);                                                             \
}
HC_INT8_ROW_DOT(hc_int8_row_dot_tg, threadgroup)
HC_INT8_ROW_DOT(hc_int8_row_dot_dev, device)
#undef HC_INT8_ROW_DOT

/// Phase 1: grouped RMSNorm of the S streams, then the down-projection and
/// its silu. Every threadgroup builds the whole normed vector in threadgroup
/// memory, because its GEMV rows need all of it and a dispatch cannot wait on
/// another threadgroup's slice; threadgroup 0 also publishes it for phase 2
/// and the inject. 8 rows per threadgroup, one simdgroup each.
[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_read_phase1_int4(
    device const half*    streams   [[buffer(0)]],   // [S * D]
    device const bfloat*  hcNorm    [[buffer(1)]],   // [S * D]
    device const uint8_t* downW     [[buffer(2)]],   // [lowRank, S*D] int4
    device const bfloat*  downS     [[buffer(3)]],
    device const bfloat*  downB     [[buffer(4)]],
    device       half*    normed    [[buffer(5)]],   // [S * D] out
    device       half*    lowRank   [[buffer(6)]],   // [lowRank] out, silu applied
    constant     uint&    D         [[buffer(7)]],
    constant     uint&    S         [[buffer(8)]],
    constant     uint&    R         [[buffer(9)]],   // lowRank
    constant     float&   eps       [[buffer(10)]],
    constant     float&   inScale   [[buffer(11)]],  // 1/S inside the silu
    uint tg   [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint sgs  [[simdgroups_per_threadgroup]]
) {
    // One staging array, not two: `xs` used to hold a threadgroup copy of
    // `streams`, which put `nrm` + `xs` (2 x 10,240 halves = 40,992 bytes) over
    // Apple's 32,768-byte threadgroup limit, so this kernel could not build at
    // all and the fused read path was dead code. The copy bought nothing: every
    // thread reads only the elements it wrote (same stride in the staging loop
    // and in the reduction), so `streams` is read from device memory instead.
    // The values are identical, so the arithmetic and its rounding are
    // unchanged; what the fused path loses is one device->threadgroup staging
    // pass, which is why it stays opt-in (`TINYTITAN_HC_FUSED`) until it is measured
    // against the unfused path on the family that uses it.
    threadgroup half  nrm[kHCMaxWide];
    threadgroup float partial[kHCThreads / 32u];
    const uint wide = S * D;
    // Per-stream inverse RMS, identical reduction to rmsnorm_bf16w_grouped.
    for (uint s = 0; s < S; ++s) {
        const float inv = hc_rms_inv(streams + s * D, D, eps, lid, kHCThreads, lane, sg, sgs, partial);
        for (uint i = lid; i < D; i += kHCThreads) {
            const float xv = float(streams[s * D + i]);
            const float wv = float(hcNorm[s * D + i]);
            nrm[s * D + i] = half(xv * inv * wv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg == 0) {
        for (uint i = lid; i < wide; i += kHCThreads) normed[i] = nrm[i];
    }
    const uint row = tg * 8u + sg;
    if (row >= R) return;
    const uint n_groups = wide / kHCGroup;
    const float acc = hc_int4_row_dot_tg(downW + row * (wide / 2u),
                                         downS + row * n_groups,
                                         downB + row * n_groups,
                                         nrm, wide, lane);
    if (lane == 0) {
        // GEMV writes half, silu reads it back: reproduce both roundings.
        const float v = float(half(acc)) * inScale;
        lowRank[row] = half(v / (1.0f + exp(-v)));
    }
}

/// Phase 2: the up-projection with its sigmoid, reduced over streams into the
/// block input. Rows are (stream, d) pairs; a threadgroup takes 2 d-values x S
/// streams so the reduce over streams needs no second dispatch.
[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_read_phase2_int4(
    device const uint8_t* upW       [[buffer(0)]],   // [S*D, lowRank] int4
    device const bfloat*  upS       [[buffer(1)]],
    device const bfloat*  upB       [[buffer(2)]],
    device const half*    lowRank   [[buffer(3)]],   // [lowRank]
    device const half*    normed    [[buffer(4)]],   // [S * D]
    device       half*    blockIn   [[buffer(5)]],   // [D] out
    constant     uint&    D         [[buffer(6)]],
    constant     uint&    S         [[buffer(7)]],
    constant     uint&    R         [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float mixv[8];
    const uint dPer = 8u / S;                 // d-values per threadgroup
    const uint dLocal = sg / S;
    const uint s = sg - dLocal * S;
    const uint d = tg * dPer + dLocal;
    const uint n_groups = R / kHCGroup;
    float m = 0.0f;
    if (d < D) {
        const uint row = s * D + d;
        m = hc_int4_row_dot_dev(upW + row * (R / 2u), upS + row * n_groups,
                                upB + row * n_groups, lowRank, R, lane);
    }
    if (lane == 0) mixv[sg] = float(half(m));   // GEMV output rounds to half
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < dPer) {
        const uint dd = tg * dPer + lid;
        if (dd < D) {
            float acc = 0.0f;
            for (uint ss = 0; ss < S; ++ss) {
                // read gate: half(sigmoid(mix)) as hc_stream_mix_reduce_fp16
                const half g = half(1.0f / (1.0f + exp(-mixv[lid * S + ss])));
                acc += float(g) * float(normed[ss * D + dd]);
            }
            blockIn[dd] = half(acc / float(S));
        }
    }
}

/// Inject: the write gate's GEMV (S rows over the normed vector) and the gated
/// outer-product add into every stream, one dispatch. Each threadgroup
/// recomputes the S-row GEMV -- it reads 40 KB -- which is cheaper than the
/// launch it replaces.
[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_inject_int4(
    device       half*    streams   [[buffer(0)]],   // [S * D], updated
    device const half*    normed    [[buffer(1)]],   // [S * D]
    device const uint8_t* injW      [[buffer(2)]],   // [S, S*D] int4
    device const bfloat*  injS      [[buffer(3)]],
    device const bfloat*  injB      [[buffer(4)]],
    device const half*    blockOut  [[buffer(5)]],   // [D]
    constant     uint&    D         [[buffer(6)]],
    constant     uint&    S         [[buffer(7)]],
    constant     float&   inScale   [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half inj[8];
    const uint wide = S * D;
    const uint n_groups = wide / kHCGroup;
    if (sg < S) {
        const float acc = hc_int4_row_dot_dev(injW + sg * (wide / 2u),
                                              injS + sg * n_groups,
                                              injB + sg * n_groups,
                                              normed, wide, lane);
        if (lane == 0) inj[sg] = half(acc);   // GEMV output rounds to half
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tg * kHCThreads + lid;
    if (e >= wide) return;
    const uint s = e / D;
    const uint d = e - s * D;
    const half g = half(2.0f / (1.0f + exp(-float(inj[s]) * inScale)));
    streams[e] = half(float(streams[e]) + float(blockOut[d]) * float(g));
}

// 8-bit twins of the three kernels above (Qwen4's gates are 8-bit). Only the
// row dot and the row stride differ.
[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_read_phase1_int8(
    device const half*    streams   [[buffer(0)]],   // [S * D]
    device const bfloat*  hcNorm    [[buffer(1)]],   // [S * D]
    device const uint8_t* downW     [[buffer(2)]],   // [lowRank, S*D] int8
    device const bfloat*  downS     [[buffer(3)]],
    device const bfloat*  downB     [[buffer(4)]],
    device       half*    normed    [[buffer(5)]],   // [S * D] out
    device       half*    lowRank   [[buffer(6)]],   // [lowRank] out, silu applied
    constant     uint&    D         [[buffer(7)]],
    constant     uint&    S         [[buffer(8)]],
    constant     uint&    R         [[buffer(9)]],   // lowRank
    constant     float&   eps       [[buffer(10)]],
    constant     float&   inScale   [[buffer(11)]],  // 1/S inside the silu
    uint tg   [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint sgs  [[simdgroups_per_threadgroup]]
) {
    // As hc_read_phase1_int4; only the weight width differs.
    threadgroup half  nrm[kHCMaxWide];
    threadgroup float partial[kHCThreads / 32u];
    const uint wide = S * D;
    // Per-stream inverse RMS, identical reduction to rmsnorm_bf16w_grouped.
    for (uint s = 0; s < S; ++s) {
        const float inv = hc_rms_inv(streams + s * D, D, eps, lid, kHCThreads, lane, sg, sgs, partial);
        for (uint i = lid; i < D; i += kHCThreads) {
            const float xv = float(streams[s * D + i]);
            const float wv = float(hcNorm[s * D + i]);
            nrm[s * D + i] = half(xv * inv * wv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg == 0) {
        for (uint i = lid; i < wide; i += kHCThreads) normed[i] = nrm[i];
    }
    const uint row = tg * 8u + sg;
    if (row >= R) return;
    const uint n_groups = wide / kHCGroup;
    const float acc = hc_int8_row_dot_tg(downW + row * wide,
                                         downS + row * n_groups,
                                         downB + row * n_groups,
                                         nrm, wide, lane);
    if (lane == 0) {
        // GEMV writes half, silu reads it back: reproduce both roundings.
        const float v = float(half(acc)) * inScale;
        lowRank[row] = half(v / (1.0f + exp(-v)));
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_read_phase2_int8(
    device const uint8_t* upW       [[buffer(0)]],   // [S*D, lowRank] int8
    device const bfloat*  upS       [[buffer(1)]],
    device const bfloat*  upB       [[buffer(2)]],
    device const half*    lowRank   [[buffer(3)]],   // [lowRank]
    device const half*    normed    [[buffer(4)]],   // [S * D]
    device       half*    blockIn   [[buffer(5)]],   // [D] out
    constant     uint&    D         [[buffer(6)]],
    constant     uint&    S         [[buffer(7)]],
    constant     uint&    R         [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float mixv[8];
    const uint dPer = 8u / S;                 // d-values per threadgroup
    const uint dLocal = sg / S;
    const uint s = sg - dLocal * S;
    const uint d = tg * dPer + dLocal;
    const uint n_groups = R / kHCGroup;
    float m = 0.0f;
    if (d < D) {
        const uint row = s * D + d;
        m = hc_int8_row_dot_dev(upW + row * R, upS + row * n_groups,
                                upB + row * n_groups, lowRank, R, lane);
    }
    if (lane == 0) mixv[sg] = float(half(m));   // GEMV output rounds to half
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < dPer) {
        const uint dd = tg * dPer + lid;
        if (dd < D) {
            float acc = 0.0f;
            for (uint ss = 0; ss < S; ++ss) {
                // read gate: half(sigmoid(mix)) as hc_stream_mix_reduce_fp16
                const half g = half(1.0f / (1.0f + exp(-mixv[lid * S + ss])));
                acc += float(g) * float(normed[ss * D + dd]);
            }
            blockIn[dd] = half(acc / float(S));
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void hc_inject_int8(
    device       half*    streams   [[buffer(0)]],   // [S * D], updated
    device const half*    normed    [[buffer(1)]],   // [S * D]
    device const uint8_t* injW      [[buffer(2)]],   // [S, S*D] int8
    device const bfloat*  injS      [[buffer(3)]],
    device const bfloat*  injB      [[buffer(4)]],
    device const half*    blockOut  [[buffer(5)]],   // [D]
    constant     uint&    D         [[buffer(6)]],
    constant     uint&    S         [[buffer(7)]],
    constant     float&   inScale   [[buffer(8)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half inj[8];
    const uint wide = S * D;
    const uint n_groups = wide / kHCGroup;
    if (sg < S) {
        const float acc = hc_int8_row_dot_dev(injW + sg * wide,
                                              injS + sg * n_groups,
                                              injB + sg * n_groups,
                                              normed, wide, lane);
        if (lane == 0) inj[sg] = half(acc);   // GEMV output rounds to half
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = tg * kHCThreads + lid;
    if (e >= wide) return;
    const uint s = e / D;
    const uint d = e - s * D;
    const half g = half(2.0f / (1.0f + exp(-float(inj[s]) * inScale)));
    streams[e] = half(float(streams[e]) + float(blockOut[d]) * float(g));
}


// ---------------------------------------------------------------------------
// The same three gates laid out for this GPU's eight cores (2026-12-04).
//
// The kernels above give each threadgroup one row a simdgroup, so phase 1
// runs 32 threadgroups that each rebuild the whole normed vector (four
// RMSNorms, twelve barriers) for 8 rows; with 20 KB of threadgroup memory
// apiece at most a couple are resident a core, and the rebuild repeats
// serially. Phase 2 runs 1,024 threadgroups of one 256-value row a
// simdgroup; the inject 32 threadgroups that each recompute its S-row GEMV.
// These versions keep every row dot, every reduction tree and every rounding
// point -- each row is still one simdgroup's `hc_*_row_dot_*` -- and change
// only which threadgroup does it. The host chooses how many rows a
// phase-1 simdgroup takes, how many passes a phase-2 simdgroup makes and how
// many stream elements an inject thread updates (HyperConnection.swift has
// the measured defaults); phase 1 also sums the four streams in one pass.
// The inject also has a bf16 twin, for the GGUF install whose write gate is
// bf16, mirroring `bf16_gemv_simd` term for term.
// ---------------------------------------------------------------------------

// Layout bounds; the host picks each value at run time within them.
constant constexpr uint kHCPhase2MaxSteps  = 8u;   // row passes a simdgroup

/// One bf16 row dot over x in device memory: `bf16_gemv_simd`'s loop.
static inline float hc_bf16_row_dot_dev(device const bfloat* w, device const half* x,
                                        uint N, uint lane) {
    float acc = 0.0f;
    for (uint base = 0; base < N; base += 64u) {
        const uint first = base + lane * 2u;
        acc = fma(float(w[first]), float(x[first]), acc);
        acc = fma(float(w[first + 1u]), float(x[first + 1u]), acc);
    }
    return simd_sum(acc);
}

/// Row `row` of an affine matrix of N columns, width W (4 or 8), x staged.
template <uint W>
static inline float hc_affine_row_tg(device const uint8_t* Wb, device const bfloat* Sb,
                                     device const bfloat* Bb, threadgroup const half* x,
                                     uint row, uint N, uint lane) {
    const uint ng = N / kHCGroup;
    if (W == 8u) return hc_int8_row_dot_tg(Wb + row * N, Sb + row * ng, Bb + row * ng, x, N, lane);
    return hc_int4_row_dot_tg(Wb + row * (N / 2u), Sb + row * ng, Bb + row * ng, x, N, lane);
}

/// The same with x in device memory; W 16 is a bf16 matrix (no scales).
template <uint W>
static inline float hc_affine_row_dev(device const uint8_t* Wb, device const bfloat* Sb,
                                      device const bfloat* Bb, device const half* x,
                                      uint row, uint N, uint lane) {
    const uint ng = N / kHCGroup;
    if (W == 16u) return hc_bf16_row_dot_dev((device const bfloat*)Wb + row * N, x, N, lane);
    if (W == 8u) return hc_int8_row_dot_dev(Wb + row * N, Sb + row * ng, Bb + row * ng, x, N, lane);
    return hc_int4_row_dot_dev(Wb + row * (N / 2u), Sb + row * ng, Bb + row * ng, x, N, lane);
}

template <uint W>
static inline void hc_read_phase1_rows_body(
    device const half* streams, device const bfloat* hcNorm,
    device const uint8_t* downW, device const bfloat* downS, device const bfloat* downB,
    device half* normed, device half* lowRank,
    uint D, uint S, uint R, float eps, float inScale, uint rowsPerSG,
    uint tg, uint lid, uint lane, uint sg, uint sgs,
    threadgroup half* nrm, threadgroup float* partial, threadgroup float* invs) {
    const uint wide = S * D;
    // Each stream's sum of squares: per thread the same stride and fma order
    // as `hc_rms_inv`, per simdgroup the same simd_sum, the same final
    // reduction by simdgroup 0 -- only all streams share the barriers.
    float acc[8];
    for (uint s = 0; s < 8u; ++s) {
        acc[s] = 0.0f;
        if (s >= S) continue;
        for (uint i = lid; i < D; i += kHCThreads) {
            const float v = float(streams[s * D + i]);
            acc[s] = fma(v, v, acc[s]);
        }
    }
    for (uint s = 0; s < 8u; ++s) {
        if (s >= S) continue;
        const float total = simd_sum(acc[s]);
        if (lane == 0) partial[s * 8u + sg] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint s = 0; s < S; ++s) {
            float v = (lane < sgs) ? partial[s * 8u + lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0) invs[s] = rsqrt(v / float(D) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < S; ++s) {
        const float inv = invs[s];
        for (uint i = lid; i < D; i += kHCThreads) {
            const float xv = float(streams[s * D + i]);
            const float wv = float(hcNorm[s * D + i]);
            nrm[s * D + i] = half(xv * inv * wv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg == 0) {
        for (uint i = lid; i < wide; i += kHCThreads) normed[i] = nrm[i];
    }
    for (uint k = 0; k < rowsPerSG; ++k) {
        const uint row = (tg * rowsPerSG + k) * 8u + sg;
        if (row >= R) return;
        const float dot = hc_affine_row_tg<W>(downW, downS, downB, nrm, row, wide, lane);
        if (lane == 0) {
            const float v = float(half(dot)) * inScale;
            lowRank[row] = half(v / (1.0f + exp(-v)));
        }
    }
}

template <uint W>
static inline void hc_read_phase2_rows_body(
    device const uint8_t* upW, device const bfloat* upS, device const bfloat* upB,
    device const half* lowRank, device const half* normed, device half* blockIn,
    uint D, uint S, uint R, uint steps, uint tg, uint lid, uint lane, uint sg,
    threadgroup float* mixv) {
    const uint dPer = 8u / S;                     // d-values a pass
    const uint dTG = dPer * steps;                // d-values a threadgroup
    const uint dLocal = sg / S;
    const uint s = sg - dLocal * S;
    for (uint k = 0; k < steps; ++k) {
        const uint d = tg * dTG + k * dPer + dLocal;
        float m = 0.0f;
        if (d < D) m = hc_affine_row_dev<W>(upW, upS, upB, lowRank, s * D + d, R, lane);
        if (lane == 0) mixv[k * 8u + sg] = float(half(m));   // GEMV output rounds to half
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < dTG) {
        const uint dd = tg * dTG + lid;
        if (dd < D) {
            const uint base = (lid / dPer) * 8u + (lid % dPer) * S;
            float acc = 0.0f;
            for (uint ss = 0; ss < S; ++ss) {
                const half g = half(1.0f / (1.0f + exp(-mixv[base + ss])));
                acc += float(g) * float(normed[ss * D + dd]);
            }
            blockIn[dd] = half(acc / float(S));
        }
    }
}

template <uint W>
static inline void hc_inject_rows_body(
    device half* streams, device const half* normed,
    device const uint8_t* injW, device const bfloat* injS, device const bfloat* injB,
    device const half* blockOut, uint D, uint S, float inScale, uint perThread,
    uint tg, uint lid, uint lane, uint sg, threadgroup half* inj) {
    const uint wide = S * D;
    if (sg < S) {
        const float acc = hc_affine_row_dev<W>(injW, injS, injB, normed, sg, wide, lane);
        if (lane == 0) inj[sg] = half(acc);   // GEMV output rounds to half
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < perThread; ++k) {
        const uint e = (tg * perThread + k) * kHCThreads + lid;
        if (e >= wide) return;
        const uint s = e / D;
        const uint d = e - s * D;
        const half g = half(2.0f / (1.0f + exp(-float(inj[s]) * inScale)));
        streams[e] = half(float(streams[e]) + float(blockOut[d]) * float(g));
    }
}

#define HC_ROWS_KERNELS(SUFFIX, W)                                                     \
[[kernel, max_total_threads_per_threadgroup(256)]]                                     \
void hc_read_phase1_rows_##SUFFIX(                                                     \
    device const half* streams [[buffer(0)]], device const bfloat* hcNorm [[buffer(1)]], \
    device const uint8_t* downW [[buffer(2)]], device const bfloat* downS [[buffer(3)]], \
    device const bfloat* downB [[buffer(4)]], device half* normed [[buffer(5)]],       \
    device half* lowRank [[buffer(6)]], constant uint& D [[buffer(7)]],                \
    constant uint& S [[buffer(8)]], constant uint& R [[buffer(9)]],                    \
    constant float& eps [[buffer(10)]], constant float& inScale [[buffer(11)]],        \
    constant uint& rowsPerSG [[buffer(12)]],                                           \
    uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint sgs [[simdgroups_per_threadgroup]]) {                                         \
    threadgroup half nrm[kHCMaxWide];                                                  \
    threadgroup float partial[8u * (kHCThreads / 32u)];                                \
    threadgroup float invs[8];                                                         \
    hc_read_phase1_rows_body<W>(streams, hcNorm, downW, downS, downB, normed, lowRank, \
                                D, S, R, eps, inScale, rowsPerSG,                      \
                                tg, lid, lane, sg, sgs,                                \
                                nrm, partial, invs);                                   \
}                                                                                      \
[[kernel, max_total_threads_per_threadgroup(256)]]                                     \
void hc_read_phase2_rows_##SUFFIX(                                                     \
    device const uint8_t* upW [[buffer(0)]], device const bfloat* upS [[buffer(1)]],   \
    device const bfloat* upB [[buffer(2)]], device const half* lowRank [[buffer(3)]],  \
    device const half* normed [[buffer(4)]], device half* blockIn [[buffer(5)]],       \
    constant uint& D [[buffer(6)]], constant uint& S [[buffer(7)]],                    \
    constant uint& R [[buffer(8)]], constant uint& steps [[buffer(9)]],                \
    uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float mixv[8u * kHCPhase2MaxSteps];                                    \
    hc_read_phase2_rows_body<W>(upW, upS, upB, lowRank, normed, blockIn, D, S, R,      \
                                min(steps, kHCPhase2MaxSteps), tg, lid, lane, sg, mixv); \
}

#define HC_INJECT_ROWS_KERNEL(SUFFIX, W)                                               \
[[kernel, max_total_threads_per_threadgroup(256)]]                                     \
void hc_inject_rows_##SUFFIX(                                                          \
    device half* streams [[buffer(0)]], device const half* normed [[buffer(1)]],       \
    device const uint8_t* injW [[buffer(2)]], device const bfloat* injS [[buffer(3)]], \
    device const bfloat* injB [[buffer(4)]], device const half* blockOut [[buffer(5)]], \
    constant uint& D [[buffer(6)]], constant uint& S [[buffer(7)]],                    \
    constant float& inScale [[buffer(8)]], constant uint& perThread [[buffer(9)]],     \
    uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup half inj[8];                                                           \
    hc_inject_rows_body<W>(streams, normed, injW, injS, injB, blockOut, D, S, inScale, \
                           perThread, tg, lid, lane, sg, inj);                         \
}

HC_ROWS_KERNELS(int4, 4u)
HC_ROWS_KERNELS(int8, 8u)
HC_INJECT_ROWS_KERNEL(int4, 4u)
HC_INJECT_ROWS_KERNEL(int8, 8u)
HC_INJECT_ROWS_KERNEL(bf16, 16u)
#undef HC_ROWS_KERNELS
#undef HC_INJECT_ROWS_KERNEL


// ============================================================================
// Gemma 4 sandwich-norm decode fusions (ArchConfig.ffnSandwichNorms), ported
// from TurboFieldfare, where this engine's Gemma path began:
//   fused_post_attn_setup:  hidden += rms(attn) * w_post_attn, then the
//                           dense-branch, routed-branch and router inputs.
//   fused_layer_tail:       hidden = (hidden + rms(h1 + rms(h2) * w_postffn2)
//                           * w_postffn) * layer_scalar.
// ============================================================================

// Threadgroup-memory cap for the hidden-vector staging slots. Sized for
// D = 2816 (Gemma 4 26B-A4B) with headroom; 8 KB per slot.
constant constexpr uint kFusedMaxD = 4096;

static inline uint fused_fc_d(constant uint& D) {
    return (fused_use_fc() && is_function_constant_defined(FC_FUSED_D)) ? FC_FUSED_D : D;
}

// ============================================================================
// fused_layer_tail — real Gemma 4 decoder-layer tail.
//
// Replaces the cb2 chain:
//     rmsnorm_bf16w(h2, post_ffn_2) -> residual_add(h1, ...)
//     -> rmsnorm_bf16w(..., post_ffn) -> residual_add(hidden, ...)
//     -> layer-scalar multiply
//
// The two RMSNorm reductions copy rmsnorm.metal's two-stage reduction order.
// Elementwise adds and scalar multiply preserve the same FP16 stage boundaries
// as the standalone kernels: h1+h2_norm is rounded to half before the second
// reduction, and hidden+post_norm is rounded to half before multiplying by the
// half-cast layer scalar.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(kFusedThreads)]]
void fused_post_attn_setup(
    device       half*   hidden         [[buffer(0)]],  // [D] FP16 in-place
    device const half*   attn           [[buffer(1)]],  // [D] FP16
    device       half*   dense_x        [[buffer(2)]],  // [D] FP16
    device       half*   routed_x       [[buffer(3)]],  // [D] FP16
    device       half*   router_x       [[buffer(4)]],  // [D] FP16
    device const bfloat* w_post_attn    [[buffer(5)]],  // [D] BF16
    device const bfloat* w_pre_ffn      [[buffer(6)]],  // [D] BF16
    device const bfloat* w_pre_ffn2     [[buffer(7)]],  // [D] BF16
    constant     uint&   D              [[buffer(8)]],
    constant     float&  rms_eps        [[buffer(9)]],
    uint  lid              [[thread_position_in_threadgroup]],
    uint  lsize            [[threads_per_threadgroup]],
    uint  simd_lane_id     [[thread_index_in_simdgroup]],
    uint  simd_group_id    [[simdgroup_index_in_threadgroup]],
    uint  simdgroups       [[simdgroups_per_threadgroup]]
) {
    threadgroup half  attn_norm_tg[kFusedMaxD];
    threadgroup half  hidden_tg[kFusedMaxD];
    threadgroup float partial[kFusedMaxSimdGroups];
    const uint DD = fused_fc_d(D);

    float acc = 0.0f;
    for (uint i = lid; i < DD; i += lsize) {
        float v = float(attn[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        float sum = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        sum = simd_sum(sum);
        if (simd_lane_id == 0) {
            partial[0] = rsqrt(sum / float(DD) + rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float attn_inv = partial[0];
    for (uint i = lid; i < DD; i += lsize) {
        attn_norm_tg[i] = half(float(attn[i]) * attn_inv * float(w_post_attn[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    acc = 0.0f;
    for (uint i = lid; i < DD; i += lsize) {
        half h = half(float(hidden[i]) + float(attn_norm_tg[i]));
        hidden_tg[i] = h;
        hidden[i] = h;
        float hf = float(h);
        acc = fma(hf, hf, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        float sum = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        sum = simd_sum(sum);
        if (simd_lane_id == 0) {
            partial[0] = rsqrt(sum / float(DD) + rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float hidden_inv = partial[0];
    for (uint i = lid; i < DD; i += lsize) {
        const float h = float(hidden_tg[i]) * hidden_inv;
        dense_x[i] = half(h * float(w_pre_ffn[i]));
        routed_x[i] = half(h * float(w_pre_ffn2[i]));
        router_x[i] = half(h);
    }
}

[[kernel, max_total_threads_per_threadgroup(kFusedThreads)]]
void fused_layer_tail(
    device const half*   h2             [[buffer(0)]],  // [D] FP16
    device const half*   h1             [[buffer(1)]],  // [D] FP16
    device       half*   hidden         [[buffer(2)]],  // [D] FP16 in-place
    device const bfloat* w_postffn2     [[buffer(3)]],  // [D] BF16
    device const bfloat* w_postffn      [[buffer(4)]],  // [D] BF16
    constant     uint&   D              [[buffer(5)]],
    constant     float&  rms_eps        [[buffer(6)]],
    constant     float&  layer_scalar   [[buffer(7)]],
    uint  lid              [[thread_position_in_threadgroup]],
    uint  lsize            [[threads_per_threadgroup]],
    uint  simd_lane_id     [[thread_index_in_simdgroup]],
    uint  simd_group_id    [[simdgroup_index_in_threadgroup]],
    uint  simdgroups       [[simdgroups_per_threadgroup]]
) {
    threadgroup half  tmp_tg[kFusedMaxD];
    threadgroup half  h12_tg[kFusedMaxD];
    threadgroup float partial[kFusedMaxSimdGroups];
    const uint DD = fused_fc_d(D);

    float acc = 0.0f;
    for (uint i = lid; i < DD; i += lsize) {
        float v = float(h2[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        float v = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        v = simd_sum(v);
        if (simd_lane_id == 0) {
            float mean_sq = v / float(DD);
            partial[0] = rsqrt(mean_sq + rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_h2 = partial[0];
    for (uint i = lid; i < DD; i += lsize) {
        tmp_tg[i] = half(float(h2[i]) * inv_h2 * float(w_postffn2[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint D4 = DD / 4u;
    threadgroup half4* h12_4 = reinterpret_cast<threadgroup half4*>(h12_tg);
    threadgroup half4* tmp_4 = reinterpret_cast<threadgroup half4*>(tmp_tg);
    device const half4* h1_4 = reinterpret_cast<device const half4*>(h1);
    for (uint i = lid; i < D4; i += lsize) {
        h12_4[i] = h1_4[i] + tmp_4[i];
    }
    const uint tailStart = D4 * 4u;
    for (uint i = tailStart + lid; i < DD; i += lsize) {
        h12_tg[i] = h1[i] + tmp_tg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    acc = 0.0f;
    for (uint i = lid; i < DD; i += lsize) {
        float v = float(h12_tg[i]);
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        float v = (simd_lane_id < simdgroups) ? partial[simd_lane_id] : 0.0f;
        v = simd_sum(v);
        if (simd_lane_id == 0) {
            float mean_sq = v / float(DD);
            partial[0] = rsqrt(mean_sq + rms_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_h12 = partial[0];
    for (uint i = lid; i < DD; i += lsize) {
        tmp_tg[i] = half(float(h12_tg[i]) * inv_h12 * float(w_postffn[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half4* hidden4 = reinterpret_cast<device half4*>(hidden);
    for (uint i = lid; i < D4; i += lsize) {
        hidden4[i] = hidden4[i] + tmp_4[i];
    }
    for (uint i = tailStart + lid; i < DD; i += lsize) {
        hidden[i] = hidden[i] + tmp_tg[i];
    }
    threadgroup_barrier(mem_flags::mem_device);

    const half hScale = half(layer_scalar);
    for (uint i = lid; i < D4; i += lsize) {
        hidden4[i] = hidden4[i] * hScale;
    }
    for (uint i = tailStart + lid; i < DD; i += lsize) {
        hidden[i] = hidden[i] * hScale;
    }
}
