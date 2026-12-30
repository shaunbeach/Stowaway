#include <metal_stdlib>
using namespace metal;

// Vision tower (Qwen3-VL merger, as the Qwen 3.5/3.6 checkpoints ship it and
// llama.cpp packs it as an mmproj): a ViT over 16x16 patches, a 2x2 patch
// merge, and a two-layer projector into the language model's hidden width.
//
// Compiled as its own module (`MetalContext.moduleLibrary(module: "vision")`),
// so a server without `--mmproj` never compiles it.
//
// Precision: the residual stream is float -- the last block of the 35B tower
// reaches ~1.5e4, inside half's range but without much margin -- and every
// matrix multiply takes half activations (a LayerNorm or an activation output,
// both small) against bf16/f16/f32 weights read straight from the mmproj, with
// float accumulation.

// MARK: - LayerNorm

// One threadgroup per row: float [rows, C] -> half [rows, C], two passes so a
// large residual does not cost the variance its precision. The half-input
// form (`vision_layernorm_h`) normalizes rows that are already half, such as
// MiniCPM-V's final merger reading four post-norm rows as one.
template <typename XT>
kernel void vision_layernorm(
    device const XT* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& columns [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[32];
    device const XT* xr = x + ulong(row) * columns;

    float sum = 0.0f;
    for (uint i = tid; i < columns; i += nthreads) sum += float(xr[i]);
    sum = simd_sum(sum);
    if (lane == 0u) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < simdgroups ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = partial[0] / float(columns);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sq = 0.0f;
    for (uint i = tid; i < columns; i += nthreads) {
        const float d = float(xr[i]) - mean;
        sq += d * d;
    }
    sq = simd_sum(sq);
    if (lane == 0u) partial[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < simdgroups ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rsqrt(partial[0] / float(columns) + eps);

    device half* orow = out + ulong(row) * columns;
    for (uint i = tid; i < columns; i += nthreads) {
        orow[i] = half((float(xr[i]) - mean) * rstd * weight[i] + bias[i]);
    }
}

typedef decltype(vision_layernorm<float>) vision_layernorm_f_t;
typedef decltype(vision_layernorm<half>) vision_layernorm_h_t;
template [[host_name("vision_layernorm")]] kernel vision_layernorm_f_t vision_layernorm<float>;
template [[host_name("vision_layernorm_h")]] kernel vision_layernorm_h_t vision_layernorm<half>;

// MARK: - GEMM

// C[m, n] = act(sum_k A[m, k] * W[n, k] + bias[n]) (+ C[m, n] when
// `accumulate`). A is half, row-major with stride `lda`; W is the Linear weight
// [N, K], row-major, in the mmproj's own type. K and lda must be multiples of 4.
struct VisionGemmParams {
    uint M;
    uint N;
    uint K;
    uint lda;
    uint ldc;
    uint activation;   // 0 none, 1 gelu (tanh), 2 gelu (erf)
    uint accumulate;   // 1: add the existing C (a residual)
};

constant constexpr uint kVisionGemmBM = 32;
constant constexpr uint kVisionGemmBN = 64;
constant constexpr uint kVisionGemmBK = 32;

// Abramowitz-Stegun 7.1.26: |error| < 1.5e-7, below half's resolution.
static inline float vision_erf(float x) {
    const float s = x < 0.0f ? -1.0f : 1.0f;
    const float a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                             - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}

static inline float vision_activation(float v, uint kind) {
    if (kind == 1u) {
        const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + precise::tanh(inner));
    }
    if (kind == 2u) {
        return 0.5f * v * (1.0f + vision_erf(v * 0.7071067811865476f));
    }
    return v;
}

template <typename WT>
static inline half4 vision_load_w4(device const WT* w) {
    return half4(float4(float(w[0]), float(w[1]), float(w[2]), float(w[3])));
}

template <typename WT, typename OT>
[[max_total_threads_per_threadgroup(128)]]
kernel void vision_gemm(
    device const half* A [[buffer(0)]],
    device const WT* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device OT* C [[buffer(3)]],
    constant VisionGemmParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = kVisionGemmBM;
    constexpr uint BN = kVisionGemmBN;
    constexpr uint BK = kVisionGemmBK;
    threadgroup half a_tile[BM * BK];
    threadgroup half w_tile[BN * BK];
    threadgroup float c_stage[4][16 * 32];

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    // Four simdgroups as 2 x 2: each owns 16 rows x 32 columns.
    const uint sm = sg / 2u;
    const uint sn = sg % 2u;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        // A: 32 x 32 halves as 256 quads, two per thread.
        for (uint q = tid; q < BM * BK / 4u; q += 128u) {
            const uint r = q / (BK / 4u);
            const uint c = (q % (BK / 4u)) * 4u;
            const uint m = m0 + r;
            const uint k = k0 + c;
            half4 v = half4(0.0h);
            if (m < p.M && k < p.K) {
                v = *reinterpret_cast<device const half4*>(A + ulong(m) * p.lda + k);
            }
            *reinterpret_cast<threadgroup half4*>(a_tile + r * BK + c) = v;
        }
        // W: 64 x 32 as 512 quads, four per thread.
        for (uint q = tid; q < BN * BK / 4u; q += 128u) {
            const uint r = q / (BK / 4u);
            const uint c = (q % (BK / 4u)) * 4u;
            const uint n = n0 + r;
            const uint k = k0 + c;
            half4 v = half4(0.0h);
            if (n < p.N && k < p.K) {
                v = vision_load_w4<WT>(W + ulong(n) * p.K + k);
            }
            *reinterpret_cast<threadgroup half4*>(w_tile + r * BK + c) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a0;
            simdgroup_half8x8 a1;
            simdgroup_load(a0, a_tile + (sm * 16u) * BK + kk, BK);
            simdgroup_load(a1, a_tile + (sm * 16u + 8u) * BK + kk, BK);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 b;
                // Rows of W are output features; transposed, the block is
                // k x n, which is what A (m x k) multiplies.
                simdgroup_load(b, w_tile + (sn * 32u + j * 8u) * BK + kk, BK,
                               ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stage = c_stage[sg];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], stage + (i * 8u) * 32u + j * 8u, 32u);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 16u * 32u; idx += 32u) {
        const uint r = idx / 32u;
        const uint c = idx % 32u;
        const uint m = m0 + sm * 16u + r;
        const uint n = n0 + sn * 32u + c;
        if (m >= p.M || n >= p.N) continue;
        float v = vision_activation(stage[idx] + bias[n], p.activation);
        device OT* dst = C + ulong(m) * p.ldc + n;
        if (p.accumulate != 0u) v += float(*dst);
        *dst = OT(v);
    }
}

typedef decltype(vision_gemm<bfloat, float>) vision_gemm_bf16_f32_t;
typedef decltype(vision_gemm<bfloat, half>) vision_gemm_bf16_f16_t;
typedef decltype(vision_gemm<half, float>) vision_gemm_f16_f32_t;
typedef decltype(vision_gemm<half, half>) vision_gemm_f16_f16_t;
typedef decltype(vision_gemm<float, float>) vision_gemm_f32_f32_t;
typedef decltype(vision_gemm<float, half>) vision_gemm_f32_f16_t;
template [[host_name("vision_gemm_wbf16_of32")]] kernel vision_gemm_bf16_f32_t vision_gemm<bfloat, float>;
template [[host_name("vision_gemm_wbf16_of16")]] kernel vision_gemm_bf16_f16_t vision_gemm<bfloat, half>;
template [[host_name("vision_gemm_wf16_of32")]] kernel vision_gemm_f16_f32_t vision_gemm<half, float>;
template [[host_name("vision_gemm_wf16_of16")]] kernel vision_gemm_f16_f16_t vision_gemm<half, half>;
template [[host_name("vision_gemm_wf32_of32")]] kernel vision_gemm_f32_f32_t vision_gemm<float, float>;
template [[host_name("vision_gemm_wf32_of16")]] kernel vision_gemm_f32_f16_t vision_gemm<float, half>;

// MARK: - QKV split with 2D rotary

// qkv: float [N, 3 * H * D], laid out (3, H, D) per row. Writes q, k, v as half
// [H, N, D] (head-major, what the attention kernel tiles), rotating q and k:
// the first D/4 frequencies turn with the patch row, the next D/4 with the
// column, and element i pairs with i + D/2 (rotate_half). `rope` holds
// (row, col) per patch as floats.
kernel void vision_qkv_rope(
    device const float* qkv [[buffer(0)]],
    device const float2* rope [[buffer(1)]],
    device half* q [[buffer(2)]],
    device half* k [[buffer(3)]],
    device half* v [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& theta [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint i = gid.x;          // 0 ..< head_dim / 2
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_dim = head_dim / 2u;
    if (i >= half_dim || h >= heads || t >= tokens) return;

    const uint quarter = half_dim / 2u;
    const uint freq_index = i < quarter ? i : i - quarter;
    const float coord = i < quarter ? rope[t].x : rope[t].y;
    const float inv_freq = 1.0f / pow(theta, float(2u * freq_index) / float(half_dim));
    const float angle = coord * inv_freq;
    const float cs = precise::cos(angle);
    const float sn = precise::sin(angle);

    const uint width = heads * head_dim;
    device const float* row = qkv + ulong(t) * 3u * width;
    const uint lo = h * head_dim + i;
    const uint hi = lo + half_dim;
    const ulong dst = (ulong(h) * tokens + t) * head_dim;

    const float q0 = row[lo];
    const float q1 = row[hi];
    q[dst + i] = half(q0 * cs - q1 * sn);
    q[dst + i + half_dim] = half(q1 * cs + q0 * sn);
    const float k0 = row[width + lo];
    const float k1 = row[width + hi];
    k[dst + i] = half(k0 * cs - k1 * sn);
    k[dst + i + half_dim] = half(k1 * cs + k0 * sn);
    v[dst + i] = half(row[2u * width + lo]);
    v[dst + i + half_dim] = half(row[2u * width + hi]);
}

// MARK: - Bidirectional flash attention

// q, k, v: half [H, N, HD]; out: half [N, H * HD]. One threadgroup per
// (32-query tile, head), four simdgroups of eight queries sharing each 16-key
// K/V tile. Every patch sees every patch of its image: no mask beyond N.
constant constexpr uint kVisionAttnQ = 8;
constant constexpr uint kVisionAttnK = 16;
constant constexpr uint kVisionAttnSimdGroups = 4;

template <uint HD>
[[max_total_threads_per_threadgroup(128)]]
kernel void vision_attention(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NC = HD / 8u;
    constexpr uint BK = kVisionAttnK;
    threadgroup half k_tile[BK * HD];
    threadgroup half v_tile[BK * HD];
    threadgroup half q_stage[kVisionAttnSimdGroups][kVisionAttnQ * HD];
    threadgroup float s_scratch[kVisionAttnSimdGroups][kVisionAttnQ * BK];
    threadgroup half p_scratch[kVisionAttnSimdGroups][kVisionAttnQ * BK];
    threadgroup float d_scratch[kVisionAttnSimdGroups][64];

    const uint h = tg.y;
    const uint tile_start = tg.x * (kVisionAttnQ * kVisionAttnSimdGroups) + sg * kVisionAttnQ;
    device const half* q_head = Q + ulong(h) * tokens * HD;
    device const half* k_head = K + ulong(h) * tokens * HD;
    device const half* v_head = V + ulong(h) * tokens * HD;

    threadgroup half* q_mem = q_stage[sg];
    threadgroup float* s_mem = s_scratch[sg];
    threadgroup half* p_mem = p_scratch[sg];
    threadgroup float* d_mem = d_scratch[sg];
    d_mem[lane * 2u] = 0.0f;
    d_mem[lane * 2u + 1u] = 0.0f;

    for (uint e = lane; e < kVisionAttnQ * HD; e += 32u) {
        const uint r = e / HD;
        const uint qi = tile_start + r;
        q_mem[e] = qi < tokens ? q_head[ulong(qi) * HD + (e % HD)] : 0.0h;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 qm[NC];
    for (uint c = 0u; c < NC; ++c) {
        simdgroup_load(qm[c], q_mem + c * 8u, HD);
    }

    simdgroup_float8x8 om[NC];
    for (uint c = 0u; c < NC; ++c) {
        om[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Each lane owns four columns of one query row of the 8 x 16 score block.
    const uint r = lane / 4u;
    const uint c0 = (lane % 4u) * 4u;
    float row_max = -INFINITY;
    float row_sum = 0.0f;

    for (uint block = 0u; block < tokens; block += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < BK * HD; e += 32u * kVisionAttnSimdGroups) {
            const uint key = block + e / HD;
            const bool valid = key < tokens;
            const ulong src = ulong(key) * HD + (e % HD);
            // Keys past N are zero, not stale memory: 0 * NaN would still
            // poison the row even with P = 0.
            k_tile[e] = valid ? k_head[src] : 0.0h;
            v_tile[e] = valid ? v_head[src] : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint c = 0u; c < NC; ++c) {
            simdgroup_half8x8 k0;
            simdgroup_half8x8 k1;
            simdgroup_load(k0, k_tile + c * 8u, HD, ulong2(0, 0), true);
            simdgroup_load(k1, k_tile + 8u * HD + c * 8u, HD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qm[c], k0, s0);
            simdgroup_multiply_accumulate(s1, qm[c], k1, s1);
        }
        simdgroup_store(s0, s_mem, BK);
        simdgroup_store(s1, s_mem + 8u, BK);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float scores[4];
        float block_max = -INFINITY;
        for (uint i = 0u; i < 4u; ++i) {
            const bool visible = block + c0 + i < tokens;
            scores[i] = visible ? s_mem[r * BK + c0 + i] * scale : -INFINITY;
            block_max = max(block_max, scores[i]);
        }
        block_max = max(block_max, simd_shuffle_xor(block_max, 1u));
        block_max = max(block_max, simd_shuffle_xor(block_max, 2u));
        const float new_max = max(row_max, block_max);
        const float alpha = new_max == -INFINITY ? 1.0f : exp(row_max - new_max);
        float block_sum = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            const float prob = scores[i] == -INFINITY ? 0.0f : exp(scores[i] - new_max);
            p_mem[r * BK + c0 + i] = half(prob);
            block_sum += prob;
        }
        block_sum += simd_shuffle_xor(block_sum, 1u);
        block_sum += simd_shuffle_xor(block_sum, 2u);
        row_sum = row_sum * alpha + block_sum;
        row_max = new_max;
        const bool rescale = !simd_all(alpha == 1.0f);
        if (rescale && (lane % 4u) == 0u) {
            d_mem[r * 8u + r] = alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0;
        simdgroup_half8x8 p1;
        simdgroup_load(p0, p_mem, BK);
        simdgroup_load(p1, p_mem + 8u, BK);
        if (rescale) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, d_mem, 8u);
            for (uint c = 0u; c < NC; ++c) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, dm, om[c]);
                om[c] = scaled;
            }
        }
        for (uint c = 0u; c < NC; ++c) {
            simdgroup_half8x8 v0;
            simdgroup_half8x8 v1;
            simdgroup_load(v0, v_tile + c * 8u, HD);
            simdgroup_load(v1, v_tile + 8u * HD + c * 8u, HD);
            simdgroup_multiply_accumulate(om[c], p0, v0, om[c]);
            simdgroup_multiply_accumulate(om[c], p1, v1, om[c]);
        }
    }

    // Unstage one 8 x 8 chunk at a time; each lane owns two columns of a row.
    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
    const uint qi = tile_start + r;
    const uint oc = (lane % 4u) * 2u;
    device half* o_row = O + ulong(qi) * heads * HD + h * HD;
    for (uint c = 0u; c < NC; ++c) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(om[c], s_mem, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (qi < tokens) {
            o_row[c * 8u + oc] = half(s_mem[r * 8u + oc] * inv_sum);
            o_row[c * 8u + oc + 1u] = half(s_mem[r * 8u + oc + 1u] * inv_sum);
        }
    }
}

typedef decltype(vision_attention<72>) vision_attention_t;
template [[host_name("vision_attention_72")]] kernel vision_attention_t vision_attention<72>;
template [[host_name("vision_attention_64")]] kernel vision_attention_t vision_attention<64>;
template [[host_name("vision_attention_80")]] kernel vision_attention_t vision_attention<80>;

// MARK: - Gemma 4 vision tower
//
// Gemma 4's tower (Gemma4VisionModel in transformers) keeps the residual in
// float like the Qwen one, but normalises with RMSNorm (weight used as is,
// no bias), wraps attention and the MLP in pre- and post-norms, normalises
// each head's q/k (weighted) and v (unweighted), and rotates q/k with an axial
// 2-D rotary: the first half of each head turns with the patch column, the
// second with the row.

// One threadgroup per row: float [rows, C] -> half, times `weight` when
// `has_weight` is set.
kernel void vision_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& columns [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& has_weight [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[32];
    device const float* xr = x + ulong(row) * columns;
    float sq = 0.0f;
    for (uint i = tid; i < columns; i += nthreads) sq += xr[i] * xr[i];
    sq = simd_sum(sq);
    if (lane == 0u) partial[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < simdgroups ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(partial[0] / float(columns) + eps);
    device half* orow = out + ulong(row) * columns;
    for (uint i = tid; i < columns; i += nthreads) {
        const float w = has_weight != 0u ? weight[i] : 1.0f;
        orow[i] = half(xr[i] * inv * w);
    }
}

// residual += rms_norm(delta) * weight, per row: a Gemma sub-block's output
// post-norm and its residual add in one pass.
kernel void vision_rms_residual_add(
    device const float* delta [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* residual [[buffer(2)]],
    constant uint& columns [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthreads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[32];
    device const float* dr = delta + ulong(row) * columns;
    float sq = 0.0f;
    for (uint i = tid; i < columns; i += nthreads) sq += dr[i] * dr[i];
    sq = simd_sum(sq);
    if (lane == 0u) partial[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = lane < simdgroups ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(partial[0] / float(columns) + eps);
    device float* rr = residual + ulong(row) * columns;
    for (uint i = tid; i < columns; i += nthreads) rr[i] += dr[i] * inv * weight[i];
}

// qkv: float [N, 3 * H * D], laid out q | k | v per row. One thread per
// (token, head): RMS-norm the head's q and k (weighted) and v (unweighted),
// rotate q and k -- dims [0, D/2) by the patch column, [D/2, D) by the row,
// each half pairing i with i + D/4 -- and write half [H, N, D].
kernel void vision_gemma_qkv(
    device const float* qkv [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device const int2* positions [[buffer(3)]],
    device half* q [[buffer(4)]],
    device half* k [[buffer(5)]],
    device half* v [[buffer(6)]],
    constant uint& tokens [[buffer(7)]],
    constant uint& heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& theta [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint t = gid / heads;
    const uint h = gid % heads;
    if (t >= tokens) return;
    const uint D = head_dim;          // 72
    const uint half_d = D / 2u;       // 36: one axis each
    const uint quarter = D / 4u;      // 18 frequencies per axis
    const uint width = heads * D;
    device const float* row = qkv + ulong(t) * 3u * width + h * D;
    const ulong dst = (ulong(h) * tokens + t) * D;
    const int2 pos = positions[t];
    float buf[80];
    for (uint part = 0u; part < 3u; ++part) {
        device const float* src = row + part * width;
        float sq = 0.0f;
        for (uint i = 0u; i < D; ++i) { buf[i] = src[i]; sq += buf[i] * buf[i]; }
        const float inv = rsqrt(sq / float(D) + eps);
        device const float* w = part == 0u ? q_norm : k_norm;
        for (uint i = 0u; i < D; ++i) {
            buf[i] *= inv * (part == 2u ? 1.0f : w[i]);
        }
        if (part < 2u) {
            for (uint axis = 0u; axis < 2u; ++axis) {
                const uint base = axis * half_d;
                const float coord = float(axis == 0u ? pos.x : pos.y);
                for (uint i = 0u; i < quarter; ++i) {
                    const float angle = coord / pow(theta, float(2u * i) / float(half_d));
                    const float cs = precise::cos(angle);
                    const float sn = precise::sin(angle);
                    const float a = buf[base + i];
                    const float b = buf[base + quarter + i];
                    buf[base + i] = a * cs - b * sn;
                    buf[base + quarter + i] = b * cs + a * sn;
                }
            }
        }
        device half* out = part == 0u ? q : (part == 1u ? k : v);
        for (uint i = 0u; i < D; ++i) out[dst + i] = half(buf[i]);
    }
}

// gate_up: float [rows, 2 * I], each row gate | up. out: half [rows, I] =
// gelu_tanh(gate) * up.
kernel void vision_gelu_gate_mul(
    device const float* gate_up [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= rows * width) return;
    const uint r = gid / width;
    const uint c = gid % width;
    device const float* row = gate_up + ulong(r) * 2u * width;
    out[gid] = half(vision_activation(row[c], 1u) * row[width + c]);
}

// MARK: - MiniCPM-V 4.7 vision merger
//
// MiniCPM-V 4.7's tower is SigLIP with two 2x2 merges: a window merger after
// one block (window attention over each 2x2 patch window, then a 4 -> 1 MLP
// with a mean shortcut) and the final merger. The encoder orders patches so
// that every window -- and, after the first merge, every 2x2 block of the
// merged grid -- is a run of four consecutive rows; these kernels rely on that.

// float [4 * rows, C] -> float [rows, C], the mean of each run of four rows.
kernel void vision_mean4(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& columns [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= rows * columns) return;
    const uint r = gid / columns;
    const uint c = gid % columns;
    device const float* base = x + ulong(r) * 4u * columns + c;
    out[gid] = (base[0] + base[columns] + base[2u * columns] + base[3u * columns]) * 0.25f;
}

// Attention inside each window of four consecutive tokens. q, k, v: half
// [H, N, HD]; out: half [N, H * HD]. One thread per (token, head).
kernel void vision_window4_attention(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.x;
    const uint h = gid.y;
    if (t >= tokens || h >= heads) return;
    const uint first = t & ~3u;
    device const half* q = Q + (ulong(h) * tokens + t) * head_dim;
    float s[4];
    float best = -INFINITY;
    for (uint j = 0; j < 4u; j++) {
        device const half* k = K + (ulong(h) * tokens + first + j) * head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; d++) dot += float(q[d]) * float(k[d]);
        s[j] = dot * scale;
        best = max(best, s[j]);
    }
    float total = 0.0f;
    for (uint j = 0; j < 4u; j++) {
        s[j] = exp(s[j] - best);
        total += s[j];
    }
    device half* o = O + ulong(t) * heads * head_dim + h * head_dim;
    for (uint d = 0; d < head_dim; d++) {
        float acc = 0.0f;
        for (uint j = 0; j < 4u; j++) {
            acc += s[j] * float(V[(ulong(h) * tokens + first + j) * head_dim + d]);
        }
        o[d] = half(acc / total);
    }
}

// MARK: - Inkling 2 vision tower
//
// Inkling 2's tower is a ViT with a class token, LayerScale on both branches
// and an axial rotary over interleaved channel pairs. Everything else runs on
// the kernels above; these are the three it adds.

// As `vision_qkv_rope`, with element 2i paired with 2i + 1 and the *width*
// frequencies in the first half of the pairs. `rope` holds (row, col), 1-based
// for patches and (0, 0) for the class token, so a class row is only split.
kernel void vision_qkv_rope_pairs(
    device const float* qkv [[buffer(0)]],
    device const float2* rope [[buffer(1)]],
    device half* q [[buffer(2)]],
    device half* k [[buffer(3)]],
    device half* v [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& theta [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint i = gid.x;          // 0 ..< head_dim / 2
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_dim = head_dim / 2u;
    if (i >= half_dim || h >= heads || t >= tokens) return;

    const uint quarter = half_dim / 2u;
    const uint freq_index = i < quarter ? i : i - quarter;
    const float coord = i < quarter ? rope[t].y : rope[t].x;
    const float inv_freq = 1.0f / pow(theta, float(2u * freq_index) / float(half_dim));
    const float angle = coord * inv_freq;
    const float cs = precise::cos(angle);
    const float sn = precise::sin(angle);

    const uint width = heads * head_dim;
    device const float* row = qkv + ulong(t) * 3u * width;
    const uint lo = h * head_dim + 2u * i;
    const ulong dst = (ulong(h) * tokens + t) * head_dim + 2u * i;

    const float q0 = row[lo];
    const float q1 = row[lo + 1u];
    q[dst] = half(q0 * cs - q1 * sn);
    q[dst + 1u] = half(q1 * cs + q0 * sn);
    const float k0 = row[width + lo];
    const float k1 = row[width + lo + 1u];
    k[dst] = half(k0 * cs - k1 * sn);
    k[dst + 1u] = half(k1 * cs + k0 * sn);
    v[dst] = half(row[2u * width + lo]);
    v[dst + 1u] = half(row[2u * width + lo + 1u]);
}

// x[r, c] += gamma[c] * y[r, c]: a LayerScale residual.
kernel void vision_layerscale_add(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& columns [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    x[gid] += gamma[gid % columns] * y[gid];
}

template <typename IT, typename OT>
kernel void vision_convert(
    device const IT* x [[buffer(0)]],
    device OT* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) out[gid] = OT(x[gid]);
}

typedef decltype(vision_convert<half, float>) vision_convert_hf_t;
typedef decltype(vision_convert<float, half>) vision_convert_fh_t;
template [[host_name("vision_convert_hf")]] kernel vision_convert_hf_t vision_convert<half, float>;
template [[host_name("vision_convert_fh")]] kernel vision_convert_fh_t vision_convert<float, half>;
