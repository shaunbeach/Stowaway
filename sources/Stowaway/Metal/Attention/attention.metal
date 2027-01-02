#include <metal_stdlib>
using namespace metal;

// ============================================================================
// attention — split-KV tiled softmax attention for single-token decode.
//
// Decode path only: M_q = 1 (one query token), arbitrary seq_len history.
// The MPP prefill path handles M_q > 1 separately.
//
// Layout (caller-side contract):
//   Q   : [num_q_heads,  head_dim]                      FP16, contiguous.
//   K   : [seq_len, num_kv_heads, head_dim]             FP16 or affine INT8/4.
//   V   : [seq_len, num_kv_heads, head_dim]             Same format as K.
//         Full attention reuses the raw K projection for V, but its separate
//         normalization and RoPE paths make these buffers distinct here.
//   out : [num_q_heads,  head_dim]                      FP16.
//
// GQA: q_head -> kv_head = q_head / (num_q_heads / num_kv_heads).
//      Multiple Q heads share one KV head; the dispatch indexes Q heads.
//
// Online softmax recurrence (FP32 accumulators) — Milakov & Gimelshein 2018,
// also FlashAttention:
//   m_new   = max(m, s)
//   alpha   = exp(m - m_new)                 // rescale factor for past state
//   d       = d * alpha + exp(s - m_new)
//   o[i]    = o[i] * alpha + exp(s - m_new) * V[p, i]
//   m       = m_new
// Final normalization: out[i] = o[i] / d.
//
// ============================================================================

constant constexpr uint kAttnThreads      = 256;
// kAttnMaxSimdGroups must cover kAttnThreads / 32 = 8.
constant constexpr uint kAttnMaxSimdGroups = 8;
constant constexpr uint kAttnMaxQPerKV     = 2;
// Largest head_dim we run with (full-attention layers). SWA uses 256 — the
// kernel still allocates the 512-slot scratch but only touches the live half.
constant constexpr uint kAttnMaxHeadDim   = 512;
// Keys the GQA sliding-window pass 1 scores between two barriers.
constant constexpr uint kAttnSWABlockKeys = 64;
constant uint FC_ATTN_HEAD_DIM [[function_constant(60)]];
constant uint FC_ATTN_NUM_Q_HEADS [[function_constant(61)]];
constant uint FC_ATTN_NUM_KV_HEADS [[function_constant(62)]];
constant bool FC_ATTN_USE_FC [[function_constant(63)]];
constant float FC_ATTN_SCALE [[function_constant(64)]];
constant uint FC_ATTN_NUM_CHUNKS [[function_constant(65)]];
constant uint FC_ATTN_RING_CAP [[function_constant(69)]];

static inline uint attn_fc_head_dim(constant uint& head_dim) {
    return (is_function_constant_defined(FC_ATTN_USE_FC) &&
            FC_ATTN_USE_FC &&
            is_function_constant_defined(FC_ATTN_HEAD_DIM))
        ? FC_ATTN_HEAD_DIM
        : head_dim;
}
static inline uint attn_fc_num_q_heads(constant uint& num_q_heads) {
    return (is_function_constant_defined(FC_ATTN_USE_FC) &&
            FC_ATTN_USE_FC &&
            is_function_constant_defined(FC_ATTN_NUM_Q_HEADS))
        ? FC_ATTN_NUM_Q_HEADS
        : num_q_heads;
}

static inline uint attn_fc_num_kv_heads(constant uint& num_kv_heads) {
    return (is_function_constant_defined(FC_ATTN_USE_FC) &&
            FC_ATTN_USE_FC &&
            is_function_constant_defined(FC_ATTN_NUM_KV_HEADS))
        ? FC_ATTN_NUM_KV_HEADS
        : num_kv_heads;
}

static inline float attn_fc_scale(float scale) {
    return is_function_constant_defined(FC_ATTN_SCALE) ? FC_ATTN_SCALE : scale;
}

static inline uint attn_fc_num_chunks(constant uint& num_chunks) {
    return is_function_constant_defined(FC_ATTN_NUM_CHUNKS) ? FC_ATTN_NUM_CHUNKS : num_chunks;
}

static inline uint attn_ring_slot(uint p) {
    return (is_function_constant_defined(FC_ATTN_RING_CAP) &&
            FC_ATTN_RING_CAP != 0u)
        ? (p % FC_ATTN_RING_CAP)
        : p;
}

static inline float attn_softmax_exp(float x) {
    return fast::exp(x);
}

static inline float attn_load_kv(
    device const uchar* cache,
    uint physical_position,
    uint flat_element,
    uint elements_per_row,
    uint bits,
    uint row_stride,
    uint values_bytes,
    uint group_size
) {
    if (bits == 16u) {
        device const half* fp16 = reinterpret_cast<device const half*>(cache);
        return float(fp16[physical_position * elements_per_row + flat_element]);
    }
    device const uchar* row = cache + physical_position * row_stride;
    uint quantized;
    if (bits == 8u) {
        quantized = uint(row[flat_element]);
    } else {
        const uchar packed = row[flat_element / 2u];
        quantized = (flat_element & 1u) == 0u
            ? uint(packed & 0x0fu) : uint(packed >> 4u);
    }
    const uint groups = (elements_per_row + group_size - 1u) / group_size;
    device const half* scales = reinterpret_cast<device const half*>(row + values_bytes);
    device const half* biases = scales + groups;
    const uint group = flat_element / group_size;
    return float(quantized) * float(scales[group]) + float(biases[group]);
}

// attn_load_kv with the row's group count and the element's group worked out
// by the caller: an element's group is the same at every position, so a
// kernel that walks positions does the two divisions once instead of per
// load. Returns exactly what attn_load_kv returns.
static inline float attn_load_kv_grouped(
    device const uchar* cache,
    uint physical_position,
    uint flat_element,
    uint group,
    uint groups,
    uint elements_per_row,
    uint bits,
    uint row_stride,
    uint values_bytes
) {
    if (bits == 16u) {
        device const half* fp16 = reinterpret_cast<device const half*>(cache);
        return float(fp16[physical_position * elements_per_row + flat_element]);
    }
    device const uchar* row = cache + physical_position * row_stride;
    uint quantized;
    if (bits == 8u) {
        quantized = uint(row[flat_element]);
    } else {
        const uchar packed = row[flat_element / 2u];
        quantized = (flat_element & 1u) == 0u
            ? uint(packed & 0x0fu) : uint(packed >> 4u);
    }
    device const half* scales = reinterpret_cast<device const half*>(row + values_bytes);
    device const half* biases = scales + groups;
    return float(quantized) * float(scales[group]) + float(biases[group]);
}

// Block reduce: per-SIMD-group simd_sum, write partial to scratch, lane 0 of
// SIMD-group 0 finishes the merge with a second simd_sum and broadcasts.
// `scratch` must hold at least `simdgroups` floats; `bcast` is one float used
// to publish the final reduced value to all threads.
inline float block_reduce_sum(float v,
                              uint simd_lane_id,
                              uint simd_group_id,
                              uint simdgroups,
                              threadgroup float* scratch,
                              threadgroup float* bcast) {
    float s = simd_sum(v);
    if (simd_lane_id == 0) { scratch[simd_group_id] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        float t = (simd_lane_id < simdgroups) ? scratch[simd_lane_id] : 0.0f;
        t = simd_sum(t);
        if (simd_lane_id == 0) { *bcast = t; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return *bcast;
}


// ============================================================================
// Split-KV (Flash-Decoding) decode attention — the default path.
//

// Pass 1 (attention_decode_partial): grid = num_q_heads * num_chunks. Each TG
//   runs the same online-softmax recurrence over its chunk [p_start, p_end) and
//   writes the UN-normalized partial state (m_chunk, d_chunk, o_chunk[head_dim])
//   to scratch — no division yet.
// Pass 2 (attention_decode_combine): grid = num_q_heads. Each TG merges its
//   head's num_chunks partials with the standard online-softmax rescale
//   (m_glob = max_c m_c; D = Σ d_c·e^{m_c−m_glob}; O = Σ o_c·e^{m_c−m_glob}) and
//   writes out[i] = O[i] / D in FP16.
//
// At num_chunks == 1 the chunk spans the whole [kv_start, seq_len) range and
// the partial is the exact single-pass accumulation; the combine's only chunk
// has m_glob == m_chunk so e^0 == 1 and out == o/d — byte-identical to the
// single-pass kernels above. num_chunks > 1 changes the FP rounding of the
// partial sums only (same position summation order), not the algorithm.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(kAttnThreads)]]
void attention_decode_partial(
    device const half*  Q             [[buffer(0)]],
    device const uchar* K             [[buffer(1)]],
    device const uchar* V             [[buffer(2)]],
    device       float* m_out         [[buffer(3)]],   // [num_q_heads * num_chunks]
    device       float* d_out         [[buffer(4)]],   // [num_q_heads * num_chunks]
    device       float* o_out         [[buffer(5)]],   // [num_q_heads * num_chunks * head_dim]
    constant     uint&  head_dim      [[buffer(6)]],
    constant     uint&  num_q_heads   [[buffer(7)]],
    constant     uint&  num_kv_heads  [[buffer(8)]],
    constant     uint&  seq_len       [[buffer(9)]],
    constant     uint&  kv_start      [[buffer(10)]],
    constant     uint&  chunk_len     [[buffer(11)]],
    constant     uint&  num_chunks    [[buffer(12)]],
    constant     float& scale         [[buffer(13)]],
    constant     uint&  kv_bits       [[buffer(14)]],
    constant     uint&  kv_stride     [[buffer(15)]],
    constant     uint&  kv_value_bytes [[buffer(16)]],
    constant     uint&  kv_group_size [[buffer(17)]],
    // Sparse-attention selection: keep[p] == 0 drops key p entirely. Bound
    // always (a one-byte dummy when unused) because Metal requires it; the
    // branch is uniform across the threadgroup, so the cost when off is a
    // predicted branch and the saving when on is the whole dot product for a
    // dropped key, not just its softmax term.
    device const uchar* keep          [[buffer(18)]],
    constant     uint&  use_keep      [[buffer(19)]],
    constant     uint&  v_bits        [[buffer(20)]],
    constant     uint&  v_stride      [[buffer(21)]],
    constant     uint&  v_value_bytes [[buffer(22)]],
    uint tg_id           [[threadgroup_position_in_grid]],
    uint lid             [[thread_position_in_threadgroup]],
    uint lsize           [[threads_per_threadgroup]],
    uint simd_lane_id    [[thread_index_in_simdgroup]],
    uint simd_group_id   [[simdgroup_index_in_threadgroup]],
    uint simdgroups      [[simdgroups_per_threadgroup]]
) {
    threadgroup float q_smem[kAttnMaxHeadDim];
    threadgroup float reduce_scratch[kAttnMaxSimdGroups];
    threadgroup float bcast;
    const uint HD = attn_fc_head_dim(head_dim);
    const uint NQ = attn_fc_num_q_heads(num_q_heads);
    const uint NKV = attn_fc_num_kv_heads(num_kv_heads);
    const uint NC = attn_fc_num_chunks(num_chunks);

    const uint q_head = tg_id / NC;
    const uint chunk  = tg_id % NC;
    const uint p_start = kv_start + chunk * chunk_len;
    uint p_end = p_start + chunk_len;
    if (p_end > seq_len) { p_end = seq_len; }

    const uint kv_head = q_head / (NQ / NKV);

    device const half* Q_row = Q + uint(q_head) * HD;
    for (uint i = lid; i < HD; i += lsize) {
        q_smem[i] = float(Q_row[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint kPerThread = (kAttnMaxHeadDim + kAttnThreads - 1) / kAttnThreads;
    float o_local[kPerThread];
    for (uint k = 0; k < kPerThread; ++k) { o_local[k] = 0.0f; }

    float m_run = -INFINITY;
    float d_run = 0.0f;

    // p_start can land past the end when num_chunks > range length (the tail
    // chunks are empty); the loop simply does not execute and the partial is
    // (-inf, 0, 0), which the combine weights to zero via e^{-inf}.
    for (uint p = p_start; p < p_end; ++p) {
        if (use_keep != 0u && keep[p] == 0u) { continue; }
        const uint phys_p = attn_ring_slot(p);
        float partial = 0.0f;
        for (uint i = lid; i < HD; i += lsize) {
            const uint flat = kv_head * HD + i;
            const float kval = attn_load_kv(K, phys_p, flat, NKV * HD,
                                             kv_bits, kv_stride, kv_value_bytes,
                                             kv_group_size);
            partial = fma(q_smem[i], kval, partial);
        }
        float s = block_reduce_sum(partial,
                                   simd_lane_id, simd_group_id, simdgroups,
                                   reduce_scratch, &bcast);
        s *= attn_fc_scale(scale);

        const float m_new = max(m_run, s);
        const float alpha = attn_softmax_exp(m_run - m_new);
        const float p_exp = attn_softmax_exp(s     - m_new);
        d_run = d_run * alpha + p_exp;

        uint slot = 0;
        for (uint i = lid; i < HD; i += lsize) {
            const uint flat = kv_head * HD + i;
            const float vval = attn_load_kv(V, phys_p, flat, NKV * HD,
                                             v_bits, v_stride, v_value_bytes,
                                             kv_group_size);
            o_local[slot] = o_local[slot] * alpha + p_exp * vval;
            slot += 1;
        }
        m_run = m_new;
    }

    const uint base = uint(q_head) * NC + chunk;
    if (lid == 0) { m_out[base] = m_run; d_out[base] = d_run; }
    device float* o_row = o_out + base * HD;
    uint slot = 0;
    for (uint i = lid; i < HD; i += lsize) {
        o_row[i] = o_local[slot];
        slot += 1;
    }
}

[[kernel, max_total_threads_per_threadgroup(kAttnThreads)]]
void attention_decode_gqa_swa_partial(
    device const half*  Q             [[buffer(0)]],
    device const uchar* K             [[buffer(1)]],
    device const uchar* V             [[buffer(2)]],
    device       float* m_out         [[buffer(3)]],   // [num_q_heads * num_chunks]
    device       float* d_out         [[buffer(4)]],   // [num_q_heads * num_chunks]
    device       float* o_out         [[buffer(5)]],   // [num_q_heads * num_chunks * head_dim]
    constant     uint&  head_dim      [[buffer(6)]],
    constant     uint&  num_q_heads   [[buffer(7)]],
    constant     uint&  num_kv_heads  [[buffer(8)]],
    constant     uint&  seq_len       [[buffer(9)]],
    constant     uint&  kv_start      [[buffer(10)]],
    constant     uint&  chunk_len     [[buffer(11)]],
    constant     uint&  num_chunks    [[buffer(12)]],
    constant     float& scale         [[buffer(13)]],
    constant     uint&  kv_bits       [[buffer(14)]],
    constant     uint&  kv_stride     [[buffer(15)]],
    constant     uint&  kv_value_bytes [[buffer(16)]],
    constant     uint&  kv_group_size [[buffer(17)]],
    constant     uint&  v_bits        [[buffer(20)]],
    constant     uint&  v_stride      [[buffer(21)]],
    constant     uint&  v_value_bytes [[buffer(22)]],
    uint tg_id           [[threadgroup_position_in_grid]],
    uint lid             [[thread_position_in_threadgroup]],
    uint lsize           [[threads_per_threadgroup]],
    uint simd_lane_id    [[thread_index_in_simdgroup]],
    uint simd_group_id   [[simdgroup_index_in_threadgroup]],
    uint simdgroups      [[simdgroups_per_threadgroup]]
) {
    threadgroup float q_smem[kAttnMaxQPerKV * kAttnMaxHeadDim];
    threadgroup float block_scores[kAttnSWABlockKeys * kAttnMaxQPerKV * kAttnMaxSimdGroups];
    const uint HD = attn_fc_head_dim(head_dim);
    const uint NQ = attn_fc_num_q_heads(num_q_heads);
    const uint NKV = attn_fc_num_kv_heads(num_kv_heads);
    const uint NC = attn_fc_num_chunks(num_chunks);

    const uint q_per_kv = NQ / NKV;
    if (q_per_kv > kAttnMaxQPerKV) { return; }

    const uint kv_head = tg_id / NC;
    const uint chunk  = tg_id % NC;
    const uint p_start = kv_start + chunk * chunk_len;
    uint p_end = p_start + chunk_len;
    if (p_end > seq_len) { p_end = seq_len; }

    const uint q_base = kv_head * q_per_kv;
    for (uint qg = 0; qg < q_per_kv; ++qg) {
        device const half* Q_row = Q + (q_base + qg) * HD;
        threadgroup float* Q_s = q_smem + qg * kAttnMaxHeadDim;
        for (uint i = lid; i < HD; i += lsize) {
            Q_s[i] = float(Q_row[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint groups_per_q = max(1u, simdgroups / q_per_kv);
    const uint active_q = min(q_per_kv - 1u, simd_group_id / groups_per_q);
    const uint local_group = simd_group_id - active_q * groups_per_q;
    const uint threads_per_q = groups_per_q * 32u;
    const uint local_lid = local_group * 32u + simd_lane_id;

    constexpr uint kGQAPerThread =
        (kAttnMaxHeadDim + (kAttnThreads / kAttnMaxQPerKV) - 1) /
        (kAttnThreads / kAttnMaxQPerKV);
    float o_local[kGQAPerThread];
    for (uint k = 0; k < kGQAPerThread; ++k) { o_local[k] = 0.0f; }

    float m_run = -INFINITY;
    float d_run = 0.0f;

    // Keys go in blocks of kAttnSWABlockKeys: every simdgroup scores its
    // share of the block, one barrier publishes the partial sums, then each
    // simdgroup folds the block into its running softmax key by key. The old
    // loop took two barriers and, for a quantized cache, two integer
    // divisions per loaded element for every key.
    //
    // The arithmetic is the old kernel's, value for value and lane for lane:
    // each thread's fma chain over its dims in the same order, the same
    // simd_sum of each simdgroup's partial, the same simd_sum over lanes
    // 0..<groups_per_q for the head's score (now done by every simdgroup of
    // the head rather than by one and broadcast), and the same recurrence over
    // keys in order. Output is bit-identical (gemma4-4 golden; the kernel's
    // partials compared byte for byte), only the waiting changed.
    //
    // Two dims a thread (head_dim 256 over 128 threads a query, Gemma 4's
    // sliding layers) take registers and keep four keys' loads in flight;
    // other shapes take the generic walk. Gemma 4 at a full 1,024-key window,
    // 8-bit KV, per layer: 0.505 -> 0.377 ms.
    if (HD == 2u * threads_per_q) {
        const uint row_elems = NKV * HD;
        const uint kv_groups = (row_elems + kv_group_size - 1u) / kv_group_size;
        const uint f0 = kv_head * HD + local_lid;
        const uint f1 = f0 + threads_per_q;
        const uint g0 = f0 / kv_group_size;
        const uint g1 = f1 / kv_group_size;
        const float q0 = q_smem[active_q * kAttnMaxHeadDim + local_lid];
        const float q1 = q_smem[active_q * kAttnMaxHeadDim + local_lid + threads_per_q];
        float o0 = 0.0f, o1 = 0.0f;
        #define SWA_LD_K(P, F, G) attn_load_kv_grouped(K, P, F, G, kv_groups, row_elems, \
                                                       kv_bits, kv_stride, kv_value_bytes)
        #define SWA_LD_V(P, F, G) attn_load_kv_grouped(V, P, F, G, kv_groups, row_elems, \
                                                       v_bits, v_stride, v_value_bytes)
        #define SWA_SCORE_AT(R) block_scores[((R) * kAttnMaxQPerKV + active_q) * kAttnMaxSimdGroups + local_group]
        #define SWA_READ_AT(R) ((simd_lane_id < groups_per_q) \
            ? block_scores[((R) * kAttnMaxQPerKV + active_q) * kAttnMaxSimdGroups + simd_lane_id] : 0.0f)
        for (uint block = p_start; block < p_end; block += kAttnSWABlockKeys) {
            const uint keys = min(kAttnSWABlockKeys, p_end - block);
            uint r = 0;
            for (; r + 4u <= keys; r += 4u) {
                const uint pa = attn_ring_slot(block + r), pb = attn_ring_slot(block + r + 1u);
                const uint pc = attn_ring_slot(block + r + 2u), pd = attn_ring_slot(block + r + 3u);
                const float ka0 = SWA_LD_K(pa, f0, g0), ka1 = SWA_LD_K(pa, f1, g1);
                const float kb0 = SWA_LD_K(pb, f0, g0), kb1 = SWA_LD_K(pb, f1, g1);
                const float kc0 = SWA_LD_K(pc, f0, g0), kc1 = SWA_LD_K(pc, f1, g1);
                const float kd0 = SWA_LD_K(pd, f0, g0), kd1 = SWA_LD_K(pd, f1, g1);
                const float sa = simd_sum(fma(q1, ka1, fma(q0, ka0, 0.0f)));
                const float sb = simd_sum(fma(q1, kb1, fma(q0, kb0, 0.0f)));
                const float sc_ = simd_sum(fma(q1, kc1, fma(q0, kc0, 0.0f)));
                const float sd = simd_sum(fma(q1, kd1, fma(q0, kd0, 0.0f)));
                if (simd_lane_id == 0) {
                    SWA_SCORE_AT(r) = sa; SWA_SCORE_AT(r + 1u) = sb;
                    SWA_SCORE_AT(r + 2u) = sc_; SWA_SCORE_AT(r + 3u) = sd;
                }
            }
            for (; r < keys; ++r) {
                const uint pa = attn_ring_slot(block + r);
                const float ka0 = SWA_LD_K(pa, f0, g0), ka1 = SWA_LD_K(pa, f1, g1);
                const float sa = simd_sum(fma(q1, ka1, fma(q0, ka0, 0.0f)));
                if (simd_lane_id == 0) { SWA_SCORE_AT(r) = sa; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            r = 0;
            for (; r < keys; ) {
                const uint n = min(4u, keys - r);
                const uint pa = attn_ring_slot(block + r);
                const uint pb = attn_ring_slot(block + r + min(1u, n - 1u));
                const uint pc = attn_ring_slot(block + r + min(2u, n - 1u));
                const uint pd = attn_ring_slot(block + r + min(3u, n - 1u));
                const float va0 = SWA_LD_V(pa, f0, g0), va1 = SWA_LD_V(pa, f1, g1);
                const float vb0 = SWA_LD_V(pb, f0, g0), vb1 = SWA_LD_V(pb, f1, g1);
                const float vc0 = SWA_LD_V(pc, f0, g0), vc1 = SWA_LD_V(pc, f1, g1);
                const float vd0 = SWA_LD_V(pd, f0, g0), vd1 = SWA_LD_V(pd, f1, g1);
                const float v0s[4] = {va0, vb0, vc0, vd0};
                const float v1s[4] = {va1, vb1, vc1, vd1};
                for (uint u = 0; u < 4u; ++u) {
                    if (u < n) {
                        const float s = simd_sum(SWA_READ_AT(r + u)) * attn_fc_scale(scale);
                        const float m_new = max(m_run, s);
                        const float alpha = attn_softmax_exp(m_run - m_new);
                        const float p_exp = attn_softmax_exp(s - m_new);
                        d_run = d_run * alpha + p_exp;
                        o0 *= alpha; o1 *= alpha;
                        m_run = m_new;
                        o0 += p_exp * v0s[u];
                        o1 += p_exp * v1s[u];
                    }
                }
                r += n;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #undef SWA_LD_K
        #undef SWA_LD_V
        #undef SWA_SCORE_AT
        #undef SWA_READ_AT
        o_local[0] = o0;
        o_local[1] = o1;
    } else {
        for (uint block = p_start; block < p_end; block += kAttnSWABlockKeys) {
            const uint keys = min(kAttnSWABlockKeys, p_end - block);
            for (uint r = 0; r < keys; ++r) {
                const uint phys_p = attn_ring_slot(block + r);
                float partial = 0.0f;
                for (uint i = local_lid; i < HD; i += threads_per_q) {
                    const uint flat = kv_head * HD + i;
                    const float k_val = attn_load_kv(K, phys_p, flat, NKV * HD,
                                                      kv_bits, kv_stride, kv_value_bytes,
                                                      kv_group_size);
                    partial = fma(q_smem[active_q * kAttnMaxHeadDim + i], k_val, partial);
                }
                const float s = simd_sum(partial);
                if (simd_lane_id == 0) {
                    block_scores[(r * kAttnMaxQPerKV + active_q) * kAttnMaxSimdGroups
                                 + local_group] = s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < keys; ++r) {
                float t = (simd_lane_id < groups_per_q)
                    ? block_scores[(r * kAttnMaxQPerKV + active_q) * kAttnMaxSimdGroups
                                   + simd_lane_id]
                    : 0.0f;
                t = simd_sum(t);
                const float s = t * attn_fc_scale(scale);

                const float m_new = max(m_run, s);
                const float alpha = attn_softmax_exp(m_run - m_new);
                const float p_exp = attn_softmax_exp(s - m_new);
                d_run = d_run * alpha + p_exp;
                for (uint slot = 0; slot < kGQAPerThread; ++slot) { o_local[slot] *= alpha; }
                m_run = m_new;

                const uint phys_p = attn_ring_slot(block + r);
                uint slot = 0;
                for (uint i = local_lid; i < HD; i += threads_per_q) {
                    const uint flat = kv_head * HD + i;
                    const float v_val = attn_load_kv(V, phys_p, flat, NKV * HD,
                                                      v_bits, v_stride, v_value_bytes,
                                                      kv_group_size);
                    o_local[slot] += p_exp * v_val;
                    slot += 1;
                }
            }
            // The next block overwrites the scores this one is still reading.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint q_head = q_base + active_q;
    const uint base = uint(q_head) * NC + chunk;
    if (local_lid == 0) { m_out[base] = m_run; d_out[base] = d_run; }
    device float* o_row = o_out + base * HD;
    uint slot = 0;
    for (uint i = local_lid; i < HD; i += threads_per_q) {
        o_row[i] = o_local[slot];
        slot += 1;
    }
}

[[kernel, max_total_threads_per_threadgroup(kAttnThreads)]]
void attention_decode_combine(
    device const float*  m_in           [[buffer(0)]],    // [num_q_heads * num_chunks]
    device const float*  d_in           [[buffer(1)]],
    device const float*  o_in           [[buffer(2)]],    // [num_q_heads * num_chunks * head_dim]
    device       half*   out            [[buffer(3)]],    // [num_q_heads * head_dim]
    constant     uint&   head_dim       [[buffer(4)]],
    constant     uint&   num_chunks     [[buffer(5)]],
    device const bfloat* softmax_offset [[buffer(6)]],
    constant     uint&   use_sink       [[buffer(7)]],
    uint tg_id           [[threadgroup_position_in_grid]],
    uint lid             [[thread_position_in_threadgroup]],
    uint lsize           [[threads_per_threadgroup]]
) {
    const uint HD = attn_fc_head_dim(head_dim);
    const uint NC = attn_fc_num_chunks(num_chunks);
    const uint q_head = tg_id;
    device const float* m_row  = m_in + uint(q_head) * NC;
    device const float* d_row  = d_in + uint(q_head) * NC;
    device const float* o_base = o_in + uint(q_head) * NC * HD;

    // num_chunks is small (<= a few dozen); each thread recomputes the global
    // max and denominator rather than pay a threadgroup reduction + barriers.
    float m_glob = -INFINITY;
    for (uint c = 0; c < NC; ++c) { m_glob = max(m_glob, m_row[c]); }

    float sink_val = -INFINITY;
    if (use_sink != 0 && softmax_offset != nullptr) {
        sink_val = float(softmax_offset[q_head]);
        m_glob = max(m_glob, sink_val);
    }

    if (m_glob == -INFINITY) {
        // All chunks empty (e.g. seq_len == kv_start): zero the row rather
        // than producing NaN from exp(-inf - -inf).
        device half* out_row = out + uint(q_head) * HD;
        for (uint i = lid; i < HD; i += lsize) { out_row[i] = 0.0h; }
        return;
    }
    float D = 0.0f;
    if (use_sink != 0 && sink_val != -INFINITY) {
        D = attn_softmax_exp(sink_val - m_glob);
    }
    for (uint c = 0; c < NC; ++c) { D += d_row[c] * attn_softmax_exp(m_row[c] - m_glob); }
    const float inv_d = (D > 0.0f) ? (1.0f / D) : 0.0f;

    device half* out_row = out + uint(q_head) * HD;
    for (uint i = lid; i < HD; i += lsize) {
        float acc = 0.0f;
        for (uint c = 0; c < NC; ++c) {
            acc += o_base[c * HD + i] * attn_softmax_exp(m_row[c] - m_glob);
        }
        out_row[i] = half(acc * inv_d);
    }
}

// ============================================================================
// Split-KV pass 1, simdgroup-per-key layout (attention_decode_partial_simd).
//
// attention_decode_partial walks its chunk one key at a time with the whole
// threadgroup: a 128-wide dot spread over 256 threads, a two-barrier block
// reduction, then the V update -- latency-bound, ~10 us per key. At 3.7k keys
// that is 2.7 ms per full-attention layer, 32 ms/token over 12 layers, and it
// grows with the context.
//
// Here each simdgroup takes every `simdgroups`-th key of the chunk, a lane
// holds head_dim/32 contiguous dims of q, the dot is one simd_sum, and the
// online-softmax state is per simdgroup; the eight partial states merge once
// at the end through threadgroup memory. Same buffer contract and the same
// (m, d, o) partial layout, so attention_decode_combine is unchanged. The
// summation order differs from the serial kernel (keys interleave across
// simdgroups), so this is selected only when a sparse selection is in play --
// past the dense window -- and the short-prompt goldens keep the old kernel.
// Requires head_dim % 32 == 0 and head_dim <= 512.
// ============================================================================
// head_dim <= 256 for this kernel: the merge buffer is what bounds
// threadgroup memory (8 x 256 floats = 8 KB) and so threadgroups per core.
constant constexpr uint kAttnSimdMaxHeadDim = 256u;
constant constexpr uint kAttnSimdMaxDimsPerLane = kAttnSimdMaxHeadDim / 32u;

[[kernel, max_total_threads_per_threadgroup(kAttnThreads)]]
void attention_decode_partial_simd(
    device const half*  Q             [[buffer(0)]],
    device const uchar* K             [[buffer(1)]],
    device const uchar* V             [[buffer(2)]],
    device       float* m_out         [[buffer(3)]],
    device       float* d_out         [[buffer(4)]],
    device       float* o_out         [[buffer(5)]],
    constant     uint&  head_dim      [[buffer(6)]],
    constant     uint&  num_q_heads   [[buffer(7)]],
    constant     uint&  num_kv_heads  [[buffer(8)]],
    constant     uint&  seq_len       [[buffer(9)]],
    constant     uint&  kv_start      [[buffer(10)]],
    constant     uint&  chunk_len     [[buffer(11)]],
    constant     uint&  num_chunks    [[buffer(12)]],
    constant     float& scale         [[buffer(13)]],
    constant     uint&  kv_bits       [[buffer(14)]],
    constant     uint&  kv_stride     [[buffer(15)]],
    constant     uint&  kv_value_bytes [[buffer(16)]],
    constant     uint&  kv_group_size [[buffer(17)]],
    device const uchar* keep          [[buffer(18)]],
    constant     uint&  use_keep      [[buffer(19)]],
    constant     uint&  v_bits        [[buffer(20)]],
    constant     uint&  v_stride      [[buffer(21)]],
    constant     uint&  v_value_bytes [[buffer(22)]],
    uint tg_id           [[threadgroup_position_in_grid]],
    uint lid             [[thread_position_in_threadgroup]],
    uint lsize           [[threads_per_threadgroup]],
    uint lane            [[thread_index_in_simdgroup]],
    uint sg              [[simdgroup_index_in_threadgroup]],
    uint simdgroups      [[simdgroups_per_threadgroup]]
) {
    threadgroup float m_sg[kAttnMaxSimdGroups];
    threadgroup float d_sg[kAttnMaxSimdGroups];
    threadgroup float o_sg[kAttnMaxSimdGroups * kAttnSimdMaxHeadDim];
    const uint HD = attn_fc_head_dim(head_dim);
    const uint NQ = attn_fc_num_q_heads(num_q_heads);
    const uint NKV = attn_fc_num_kv_heads(num_kv_heads);
    const uint NC = attn_fc_num_chunks(num_chunks);
    const uint q_head = tg_id / NC;
    const uint chunk  = tg_id % NC;
    const uint p_start = kv_start + chunk * chunk_len;
    uint p_end = p_start + chunk_len;
    if (p_end > seq_len) { p_end = seq_len; }
    const uint kv_head = q_head / (NQ / NKV);
    device const half* Q_row = Q + uint(q_head) * HD;
    const uint dpl = HD / 32u;                 // dims per lane
    const uint d0 = lane * dpl;                // this lane's first dim
    float q_reg[kAttnSimdMaxDimsPerLane];
    float o_reg[kAttnSimdMaxDimsPerLane];
    for (uint j = 0; j < kAttnSimdMaxDimsPerLane; ++j) {
        q_reg[j] = (j < dpl) ? float(Q_row[d0 + j]) : 0.0f;
        o_reg[j] = 0.0f;
    }
    const uint row_elems = NKV * HD;
    const uint flat0 = kv_head * HD + d0;
    const float sc = attn_fc_scale(scale);
    float m_run = -INFINITY;
    float d_run = 0.0f;
    // int8/int4 rows with this lane's dims inside one quant group: one scale
    // and one bias per lane per key, no per-element division. Anything else
    // takes the generic per-element helper.
    const bool k_fast8 = (kv_bits == 8u) && (kv_group_size % dpl == 0u);
    const bool v_fast8 = (v_bits == 8u) && (kv_group_size % dpl == 0u);
    const bool v_fast4 = (v_bits == 4u) && ((dpl & 1u) == 0u) && (kv_group_size % dpl == 0u);
    const uint groups = (row_elems + kv_group_size - 1u) / kv_group_size;
    const uint grp = flat0 / kv_group_size;
    for (uint p = p_start + sg; p < p_end; p += simdgroups) {
        if (use_keep != 0u && keep[p] == 0u) { continue; }
        const uint phys_p = attn_ring_slot(p);
        float partial = 0.0f;
        if (k_fast8) {
            device const uchar* krow = K + phys_p * kv_stride;
            device const half* ks = reinterpret_cast<device const half*>(krow + kv_value_bytes);
            const float kscale = float(ks[grp]);
            const float kbias = float(ks[groups + grp]);
            for (uint j = 0; j < kAttnSimdMaxDimsPerLane; ++j) {
                if (j < dpl) {
                    const float kval = float(krow[flat0 + j]) * kscale + kbias;
                    partial = fma(q_reg[j], kval, partial);
                }
            }
        } else {
            for (uint j = 0; j < kAttnSimdMaxDimsPerLane; ++j) {
                if (j < dpl) {
                    const float kval = attn_load_kv(K, phys_p, flat0 + j, row_elems,
                                                    kv_bits, kv_stride, kv_value_bytes,
                                                    kv_group_size);
                    partial = fma(q_reg[j], kval, partial);
                }
            }
        }
        const float s = simd_sum(partial) * sc;
        const float m_new = max(m_run, s);
        const float alpha = attn_softmax_exp(m_run - m_new);
        const float p_exp = attn_softmax_exp(s - m_new);
        d_run = d_run * alpha + p_exp;
        if (v_fast8) {
            device const uchar* vrow = V + phys_p * v_stride;
            device const half* vs = reinterpret_cast<device const half*>(vrow + v_value_bytes);
            const float vscale = float(vs[grp]);
            const float vbias = float(vs[groups + grp]);
            for (uint j = 0; j < kAttnSimdMaxDimsPerLane; ++j) {
                if (j < dpl) {
                    const float vval = float(vrow[flat0 + j]) * vscale + vbias;
                    o_reg[j] = o_reg[j] * alpha + p_exp * vval;
                }
            }
        } else if (v_fast4) {
            device const uchar* vrow = V + phys_p * v_stride;
            device const half* vs = reinterpret_cast<device const half*>(vrow + v_value_bytes);
            const float vscale = float(vs[grp]);
            const float vbias = float(vs[groups + grp]);
            const uint half_dpl = dpl >> 1;
            device const uchar* vpacked = vrow + (flat0 >> 1);
            for (uint j = 0; j < kAttnSimdMaxDimsPerLane / 2u; ++j) {
                if (j < half_dpl) {
                    const uchar byte = vpacked[j];
                    const float v_lo = float(byte & 0x0fu) * vscale + vbias;
                    const float v_hi = float(byte >> 4u) * vscale + vbias;
                    o_reg[2u * j] = o_reg[2u * j] * alpha + p_exp * v_lo;
                    o_reg[2u * j + 1u] = o_reg[2u * j + 1u] * alpha + p_exp * v_hi;
                }
            }
        } else {
            for (uint j = 0; j < kAttnSimdMaxDimsPerLane; ++j) {
                if (j < dpl) {
                    const float vval = attn_load_kv(V, phys_p, flat0 + j, row_elems,
                                                    v_bits, v_stride, v_value_bytes,
                                                    kv_group_size);
                    o_reg[j] = o_reg[j] * alpha + p_exp * vval;
                }
            }
        }
        m_run = m_new;
    }
    if (lane == 0) { m_sg[sg] = m_run; d_sg[sg] = d_run; }
    for (uint j = 0; j < kAttnSimdMaxDimsPerLane; ++j) {
        if (j < dpl) o_sg[sg * HD + d0 + j] = o_reg[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    // Merge the simdgroup states into this (head, chunk) partial.
    float m_g = -INFINITY;
    for (uint c = 0; c < simdgroups; ++c) m_g = max(m_g, m_sg[c]);
    const uint base = uint(q_head) * NC + chunk;
    device float* o_row = o_out + base * HD;
    if (m_g == -INFINITY) {
        if (lane == 0) { m_out[base] = -INFINITY; d_out[base] = 0.0f; }
        for (uint j = 0; j < kAttnSimdMaxDimsPerLane; ++j) {
            if (j < dpl) o_row[d0 + j] = 0.0f;
        }
        return;
    }
    float d_g = 0.0f;
    float w[kAttnMaxSimdGroups];
    for (uint c = 0; c < kAttnMaxSimdGroups; ++c) {
        w[c] = (c < simdgroups && m_sg[c] != -INFINITY) ? attn_softmax_exp(m_sg[c] - m_g) : 0.0f;
        if (c < simdgroups) d_g += d_sg[c] * w[c];
    }
    for (uint j = 0; j < kAttnSimdMaxDimsPerLane; ++j) {
        if (j < dpl) {
            float acc = 0.0f;
            for (uint c = 0; c < simdgroups; ++c) acc += o_sg[c * HD + d0 + j] * w[c];
            o_row[d0 + j] = acc;
        }
    }
    if (lane == 0) { m_out[base] = m_g; d_out[base] = d_g; }
}

// ============================================================================
// Split-KV pass 1 under a sparse selection, K/V loads shared between query
// heads (attention_decode_partial_shared).
//
// attention_decode_partial_simd gives each query head its own threadgroups, so
// the 8 (Qwen4) or 12 (Qwen3.8) heads of a KV head each walk the whole keep
// mask and load and dequantize the same rows. Here one threadgroup carries
// four of those heads through a chunk: one walk, one load, and per head
// exactly the operations of the kernel above in the same order (same key
// interleave, same lane layout, same merge), so the output is bit-identical.
// The fma forms and the separately rounded product in the merge are what the
// compiler makes of the kernel above; other spellings differ in the last bit. Eight heads a threadgroup
// was slower than four (191 against 138 us a call at 40,000 keys).
// 8-bit K/V with a lane's 8 dims inside one quant group, head_dim 256.
// ============================================================================
/// `a * b` rounded on its own, never fused into the addition that uses it.
static inline float attn_rounded_product(float a, float b) {
    #pragma METAL fp contract(off)
    return a * b;
}

[[kernel, max_total_threads_per_threadgroup(kAttnThreads)]]
void attention_decode_partial_shared(
    device const half*  Q             [[buffer(0)]],
    device const uchar* K             [[buffer(1)]],
    device const uchar* V             [[buffer(2)]],
    device       float* m_out         [[buffer(3)]],
    device       float* d_out         [[buffer(4)]],
    device       float* o_out         [[buffer(5)]],
    constant     uint&  num_q_heads   [[buffer(7)]],
    constant     uint&  num_kv_heads  [[buffer(8)]],
    constant     uint&  seq_len       [[buffer(9)]],
    constant     uint&  kv_start      [[buffer(10)]],
    constant     uint&  chunk_len     [[buffer(11)]],
    constant     uint&  num_chunks    [[buffer(12)]],
    constant     float& scale         [[buffer(13)]],
    constant     uint&  kv_stride     [[buffer(15)]],
    constant     uint&  kv_value_bytes [[buffer(16)]],
    constant     uint&  kv_group_size [[buffer(17)]],
    device const uchar* keep          [[buffer(18)]],
    uint tg_id      [[threadgroup_position_in_grid]],
    uint lid        [[thread_position_in_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]],
    uint sg         [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    constexpr uint HD = kAttnSimdMaxHeadDim, DPL = kAttnSimdMaxDimsPerLane, HEADS = 4u;
    threadgroup float4 m_sg[kAttnMaxSimdGroups];
    threadgroup float4 d_sg[kAttnMaxSimdGroups];
    threadgroup float o_sg[kAttnMaxSimdGroups * kAttnSimdMaxHeadDim];
    const uint first_head = (tg_id / num_chunks) * HEADS;
    const uint chunk = tg_id % num_chunks;
    const uint p_start = kv_start + chunk * chunk_len;
    const uint p_end = min(p_start + chunk_len, seq_len);
    const uint kv_head = first_head / (num_q_heads / num_kv_heads);
    const uint d0 = lane * DPL;
    const float sc = attn_fc_scale(scale);

    // One vector component per query head.
    half4 q_reg[DPL];
    float4 o_reg[DPL];
    device const half* q_row = Q + first_head * HD + d0;
    for (uint j = 0; j < DPL; ++j) {
        q_reg[j] = half4(q_row[j], q_row[HD + j], q_row[2u * HD + j], q_row[3u * HD + j]);
        o_reg[j] = 0.0f;
    }
    float4 m_run = -INFINITY;
    float4 d_run = 0.0f;

    const uint flat0 = kv_head * HD + d0;
    const uint groups = (num_kv_heads * HD + kv_group_size - 1u) / kv_group_size;
    const uint grp = flat0 / kv_group_size;
    for (uint p = p_start + sg; p < p_end; p += simdgroups) {
        if (keep[p] == 0u) { continue; }
        device const uchar* krow = K + p * kv_stride;
        device const half* ks = reinterpret_cast<device const half*>(krow + kv_value_bytes);
        const float kscale = float(ks[grp]);
        const float kbias = float(ks[groups + grp]);
        float4 partial = 0.0f;
        for (uint j = 0; j < DPL; ++j) {
            const float kval = float(krow[flat0 + j]) * kscale + kbias;
            partial = fma(float4(q_reg[j]), float4(kval), partial);
        }
        const float4 s = simd_sum(partial) * sc;
        const float4 m_new = max(m_run, s);
        const float4 alpha = fast::exp(m_run - m_new);
        const float4 p_exp = fast::exp(s - m_new);
        d_run = fma(d_run, alpha, p_exp);
        m_run = m_new;
        device const uchar* vrow = V + p * kv_stride;
        device const half* vs = reinterpret_cast<device const half*>(vrow + kv_value_bytes);
        const float vscale = float(vs[grp]);
        const float vbias = float(vs[groups + grp]);
        for (uint j = 0; j < DPL; ++j) {
            const float vval = float(vrow[flat0 + j]) * vscale + vbias;
            o_reg[j] = fma(p_exp, float4(vval), o_reg[j] * alpha);
        }
    }
    if (lane == 0u) { m_sg[sg] = m_run; d_sg[sg] = d_run; }

    // Merge the simdgroup states head by head: the scratch holds one head.
    for (uint h = 0; h < HEADS; ++h) {
        for (uint j = 0; j < DPL; ++j) { o_sg[sg * HD + d0 + j] = o_reg[j][h]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_g = -INFINITY;
        for (uint c = 0; c < simdgroups; ++c) { m_g = max(m_g, m_sg[c][h]); }
        float d_g = 0.0f;
        float acc = 0.0f;
        if (m_g != -INFINITY) {
            for (uint c = 0; c < simdgroups; ++c) {
                const float w = m_sg[c][h] != -INFINITY ? attn_softmax_exp(m_sg[c][h] - m_g) : 0.0f;
                d_g = attn_rounded_product(d_sg[c][h], w) + d_g;
                acc += o_sg[c * HD + lid] * w;
            }
        }
        const uint base = (first_head + h) * num_chunks + chunk;
        o_out[base * HD + lid] = acc;
        if (lid == 0u) { m_out[base] = m_g; d_out[base] = d_g; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Asymmetric K8/V4 counterpart to `attention_decode_partial_shared`: leaves the
// symmetric K8/V8 kernel untouched so default sparse decode stays bit-identical,
// while sharing K8 and packed V4 loads across 4 query heads per threadgroup.
[[kernel, max_total_threads_per_threadgroup(kAttnThreads)]]
void attention_decode_partial_shared_k8v4(
    device const half*  Q             [[buffer(0)]],
    device const uchar* K             [[buffer(1)]],
    device const uchar* V             [[buffer(2)]],
    device       float* m_out         [[buffer(3)]],
    device       float* d_out         [[buffer(4)]],
    device       float* o_out         [[buffer(5)]],
    constant     uint&  num_q_heads   [[buffer(7)]],
    constant     uint&  num_kv_heads  [[buffer(8)]],
    constant     uint&  seq_len       [[buffer(9)]],
    constant     uint&  kv_start      [[buffer(10)]],
    constant     uint&  chunk_len     [[buffer(11)]],
    constant     uint&  num_chunks    [[buffer(12)]],
    constant     float& scale         [[buffer(13)]],
    constant     uint&  kv_stride     [[buffer(15)]],
    constant     uint&  kv_value_bytes [[buffer(16)]],
    constant     uint&  kv_group_size [[buffer(17)]],
    device const uchar* keep          [[buffer(18)]],
    constant     uint&  v_stride      [[buffer(21)]],
    constant     uint&  v_value_bytes [[buffer(22)]],
    uint tg_id      [[threadgroup_position_in_grid]],
    uint lid        [[thread_position_in_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]],
    uint sg         [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    constexpr uint HD = kAttnSimdMaxHeadDim, DPL = kAttnSimdMaxDimsPerLane, HEADS = 4u;
    threadgroup float4 m_sg[kAttnMaxSimdGroups];
    threadgroup float4 d_sg[kAttnMaxSimdGroups];
    threadgroup float o_sg[kAttnMaxSimdGroups * kAttnSimdMaxHeadDim];
    const uint first_head = (tg_id / num_chunks) * HEADS;
    const uint chunk = tg_id % num_chunks;
    const uint p_start = kv_start + chunk * chunk_len;
    const uint p_end = min(p_start + chunk_len, seq_len);
    const uint kv_head = first_head / (num_q_heads / num_kv_heads);
    const uint d0 = lane * DPL;
    const float sc = attn_fc_scale(scale);

    half4 q_reg[DPL];
    float4 o_reg[DPL];
    device const half* q_row = Q + first_head * HD + d0;
    for (uint j = 0; j < DPL; ++j) {
        q_reg[j] = half4(q_row[j], q_row[HD + j], q_row[2u * HD + j], q_row[3u * HD + j]);
        o_reg[j] = 0.0f;
    }
    float4 m_run = -INFINITY;
    float4 d_run = 0.0f;

    const uint flat0 = kv_head * HD + d0;
    const uint groups = (num_kv_heads * HD + kv_group_size - 1u) / kv_group_size;
    const uint grp = flat0 / kv_group_size;
    for (uint p = p_start + sg; p < p_end; p += simdgroups) {
        if (keep[p] == 0u) { continue; }
        device const uchar* krow = K + p * kv_stride;
        device const half* ks = reinterpret_cast<device const half*>(krow + kv_value_bytes);
        const float kscale = float(ks[grp]);
        const float kbias = float(ks[groups + grp]);
        float4 partial = 0.0f;
        for (uint j = 0; j < DPL; ++j) {
            const float kval = float(krow[flat0 + j]) * kscale + kbias;
            partial = fma(float4(q_reg[j]), float4(kval), partial);
        }
        const float4 s = simd_sum(partial) * sc;
        const float4 m_new = max(m_run, s);
        const float4 alpha = fast::exp(m_run - m_new);
        const float4 p_exp = fast::exp(s - m_new);
        d_run = fma(d_run, alpha, p_exp);
        m_run = m_new;
        device const uchar* vrow = V + p * v_stride;
        device const half* vs = reinterpret_cast<device const half*>(vrow + v_value_bytes);
        const float vscale = float(vs[grp]);
        const float vbias = float(vs[groups + grp]);
        device const uchar* vpacked = vrow + (flat0 >> 1);
        for (uint j = 0; j < DPL / 2u; ++j) {
            const uchar byte = vpacked[j];
            const float v_lo = float(byte & 0x0fu) * vscale + vbias;
            const float v_hi = float(byte >> 4u) * vscale + vbias;
            o_reg[2u * j] = fma(p_exp, float4(v_lo), o_reg[2u * j] * alpha);
            o_reg[2u * j + 1u] = fma(p_exp, float4(v_hi), o_reg[2u * j + 1u] * alpha);
        }
    }
    if (lane == 0u) { m_sg[sg] = m_run; d_sg[sg] = d_run; }

    for (uint h = 0; h < HEADS; ++h) {
        for (uint j = 0; j < DPL; ++j) { o_sg[sg * HD + d0 + j] = o_reg[j][h]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_g = -INFINITY;
        for (uint c = 0; c < simdgroups; ++c) { m_g = max(m_g, m_sg[c][h]); }
        float d_g = 0.0f;
        float acc = 0.0f;
        if (m_g != -INFINITY) {
            for (uint c = 0; c < simdgroups; ++c) {
                const float w = m_sg[c][h] != -INFINITY ? attn_softmax_exp(m_sg[c][h] - m_g) : 0.0f;
                d_g = attn_rounded_product(d_sg[c][h], w) + d_g;
                acc += o_sg[c * HD + lid] * w;
            }
        }
        const uint base = (first_head + h) * num_chunks + chunk;
        o_out[base * HD + lid] = acc;
        if (lid == 0u) { m_out[base] = m_g; d_out[base] = d_g; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Split-KV pass 1, one threadgroup per (KV head, chunk) (attention_decode_partial_gqa).
//
// The per-query-head kernels above give each query head its own threadgroup,
// so the q_per_kv heads that share a KV head (8 on Qwen 3.6, 12 on Qwen3.8)
// each read the same K/V rows from device memory. At long context that read
// is the whole cost. Here the threadgroup stages 16 keys of its KV head in
// threadgroup memory (dequantized to half) once, and each simdgroup -- one per
// query head sharing it -- scores and accumulates those keys the way
// attention_decode_partial_simd does per key: a lane holds head_dim/32 dims,
// one simd_sum per dot, online softmax per simdgroup. Each simdgroup owns its
// query head for the whole chunk, so it writes the same (m, d, o) partial
// layout and attention_decode_combine is unchanged. Dense attention only (no
// selection), head_dim % 32 == 0 and <= 256, up to 16 query heads per KV head.
// ============================================================================
constant constexpr uint kAttnGQAKeys = 16u;

// MAXDPL: the most head dims one lane holds (head_dim / 32). 8 covers head
// dims up to 256 (Qwen); 16 covers Gemma 4's 512, in its own variant so the
// narrower kernel keeps its register budget. The K/V tiles hold the same
// 16 x 256 halves either way, so a 512-dim tile is 8 keys.
template <uint MAXDPL>
static inline void attention_decode_partial_gqa_impl(
    device const half*  Q,
    device const uchar* K,
    device const uchar* V,
    device       float* m_out,
    device       float* d_out,
    device       float* o_out,
    constant     uint&  head_dim,
    constant     uint&  num_q_heads,
    constant     uint&  num_kv_heads,
    constant     uint&  seq_len,
    constant     uint&  kv_start,
    constant     uint&  chunk_len,
    constant     uint&  num_chunks,
    constant     float& scale,
    constant     uint&  kv_bits,
    constant     uint&  kv_stride,
    constant     uint&  kv_value_bytes,
    constant     uint&  kv_group_size,
    constant     uint&  v_bits,
    constant     uint&  v_stride,
    constant     uint&  v_value_bytes,
    uint tg_id, uint lid, uint lsize, uint lane, uint sg,
    threadgroup half* k_tile,
    threadgroup half* v_tile
) {
    const uint HD = attn_fc_head_dim(head_dim);
    const uint NQ = attn_fc_num_q_heads(num_q_heads);
    const uint NKV = attn_fc_num_kv_heads(num_kv_heads);
    const uint NC = attn_fc_num_chunks(num_chunks);
    const uint q_per_kv = NQ / NKV;
    const uint kv_head = tg_id / NC;
    const uint chunk = tg_id % NC;
    const uint p_start = kv_start + chunk * chunk_len;
    uint p_end = p_start + chunk_len;
    if (p_end > seq_len) { p_end = seq_len; }
    const uint q_head = kv_head * q_per_kv + sg;
    const bool active = sg < q_per_kv;

    const uint dpl = HD / 32u;
    const uint d0 = lane * dpl;
    float q_reg[MAXDPL];
    float o_reg[MAXDPL];
    device const half* Q_row = Q + (active ? q_head : 0u) * HD;
    for (uint j = 0; j < MAXDPL; ++j) {
        q_reg[j] = (active && j < dpl) ? float(Q_row[d0 + j]) : 0.0f;
        o_reg[j] = 0.0f;
    }
    const float sc = attn_fc_scale(scale);
    float m_run = -INFINITY;
    float d_run = 0.0f;

    const uint row_elems = NKV * HD;
    const uint groups = (row_elems + kv_group_size - 1u) / kv_group_size;
    const bool fast8 = kv_bits == 8u && (kv_group_size % 4u) == 0u;
    // 16 keys up to 256 dims, exactly as before; fewer for wider heads so the
    // tile stays 16 x 256 halves.
    const uint tile_keys = HD > kAttnSimdMaxHeadDim
        ? kAttnGQAKeys * kAttnSimdMaxHeadDim / HD : kAttnGQAKeys;
    const uint quads = tile_keys * HD / 4u;

    for (uint block = p_start; block < p_end; block += tile_keys) {
        const uint keys = min(tile_keys, p_end - block);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint quad = lid; quad < quads; quad += lsize) {
            const uint r = quad / (HD / 4u);
            const uint d = (quad % (HD / 4u)) * 4u;
            if (r >= keys) { continue; }
            const uint phys = attn_ring_slot(block + r);
            const uint flat = kv_head * HD + d;
            threadgroup half* kd = k_tile + r * HD + d;
            threadgroup half* vd = v_tile + r * HD + d;
            if (kv_bits == 16u && v_bits == 16u) {
                device const half* ks = reinterpret_cast<device const half*>(K) + phys * row_elems + flat;
                device const half* vs = reinterpret_cast<device const half*>(V) + phys * row_elems + flat;
                for (uint i = 0; i < 4u; ++i) { kd[i] = ks[i]; vd[i] = vs[i]; }
            } else if (fast8 && v_bits == 8u) {
                device const uchar* krow = K + phys * kv_stride;
                device const uchar* vrow = V + phys * v_stride;
                device const half* kmeta = reinterpret_cast<device const half*>(krow + kv_value_bytes);
                device const half* vmeta = reinterpret_cast<device const half*>(vrow + v_value_bytes);
                const uint g = flat / kv_group_size;
                const float kscale = float(kmeta[g]), kbias = float(kmeta[groups + g]);
                const float vscale = float(vmeta[g]), vbias = float(vmeta[groups + g]);
                for (uint i = 0; i < 4u; ++i) {
                    kd[i] = half(float(krow[flat + i]) * kscale + kbias);
                    vd[i] = half(float(vrow[flat + i]) * vscale + vbias);
                }
            } else if (fast8 && v_bits == 4u) {
                device const uchar* krow = K + phys * kv_stride;
                device const uchar* vrow = V + phys * v_stride;
                device const half* kmeta = reinterpret_cast<device const half*>(krow + kv_value_bytes);
                device const half* vmeta = reinterpret_cast<device const half*>(vrow + v_value_bytes);
                const uint g = flat / kv_group_size;
                const float kscale = float(kmeta[g]), kbias = float(kmeta[groups + g]);
                const float vscale = float(vmeta[g]), vbias = float(vmeta[groups + g]);
                for (uint i = 0; i < 4u; ++i) {
                    kd[i] = half(float(krow[flat + i]) * kscale + kbias);
                }
                const uchar b0 = vrow[flat >> 1];
                const uchar b1 = vrow[(flat >> 1) + 1u];
                vd[0] = half(float(b0 & 0x0fu) * vscale + vbias);
                vd[1] = half(float(b0 >> 4u) * vscale + vbias);
                vd[2] = half(float(b1 & 0x0fu) * vscale + vbias);
                vd[3] = half(float(b1 >> 4u) * vscale + vbias);
            } else {
                for (uint i = 0; i < 4u; ++i) {
                    kd[i] = half(attn_load_kv(K, phys, flat + i, row_elems, kv_bits,
                                              kv_stride, kv_value_bytes, kv_group_size));
                    vd[i] = half(attn_load_kv(V, phys, flat + i, row_elems, v_bits,
                                              v_stride, v_value_bytes, kv_group_size));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active) { continue; }
        for (uint r = 0; r < keys; ++r) {
            threadgroup const half* kr = k_tile + r * HD + d0;
            float partial = 0.0f;
            for (uint j = 0; j < MAXDPL; ++j) {
                if (j < dpl) { partial = fma(q_reg[j], float(kr[j]), partial); }
            }
            const float s = simd_sum(partial) * sc;
            const float m_new = max(m_run, s);
            const float alpha = attn_softmax_exp(m_run - m_new);
            const float p_exp = attn_softmax_exp(s - m_new);
            d_run = d_run * alpha + p_exp;
            threadgroup const half* vr = v_tile + r * HD + d0;
            for (uint j = 0; j < MAXDPL; ++j) {
                if (j < dpl) { o_reg[j] = o_reg[j] * alpha + p_exp * float(vr[j]); }
            }
            m_run = m_new;
        }
    }
    if (!active) { return; }
    const uint base = q_head * NC + chunk;
    if (lane == 0u) { m_out[base] = m_run; d_out[base] = d_run; }
    device float* o_row = o_out + base * HD;
    for (uint j = 0; j < MAXDPL; ++j) {
        if (j < dpl) { o_row[d0 + j] = o_reg[j]; }
    }
}

#define ATTN_GQA_KERNEL_ARGS \
    device const half*  Q             [[buffer(0)]], \
    device const uchar* K             [[buffer(1)]], \
    device const uchar* V             [[buffer(2)]], \
    device       float* m_out         [[buffer(3)]], \
    device       float* d_out         [[buffer(4)]], \
    device       float* o_out         [[buffer(5)]], \
    constant     uint&  head_dim      [[buffer(6)]], \
    constant     uint&  num_q_heads   [[buffer(7)]], \
    constant     uint&  num_kv_heads  [[buffer(8)]], \
    constant     uint&  seq_len       [[buffer(9)]], \
    constant     uint&  kv_start      [[buffer(10)]], \
    constant     uint&  chunk_len     [[buffer(11)]], \
    constant     uint&  num_chunks    [[buffer(12)]], \
    constant     float& scale         [[buffer(13)]], \
    constant     uint&  kv_bits       [[buffer(14)]], \
    constant     uint&  kv_stride     [[buffer(15)]], \
    constant     uint&  kv_value_bytes [[buffer(16)]], \
    constant     uint&  kv_group_size [[buffer(17)]], \
    constant     uint&  v_bits        [[buffer(20)]], \
    constant     uint&  v_stride      [[buffer(21)]], \
    constant     uint&  v_value_bytes [[buffer(22)]], \
    uint tg_id           [[threadgroup_position_in_grid]], \
    uint lid             [[thread_position_in_threadgroup]], \
    uint lsize           [[threads_per_threadgroup]], \
    uint lane            [[thread_index_in_simdgroup]], \
    uint sg              [[simdgroup_index_in_threadgroup]]

#define ATTN_GQA_CALL(MAXDPL) \
    threadgroup half k_tile[kAttnGQAKeys * kAttnSimdMaxHeadDim]; \
    threadgroup half v_tile[kAttnGQAKeys * kAttnSimdMaxHeadDim]; \
    attention_decode_partial_gqa_impl<MAXDPL>(Q, K, V, m_out, d_out, o_out, \
        head_dim, num_q_heads, num_kv_heads, seq_len, kv_start, chunk_len, \
        num_chunks, scale, kv_bits, kv_stride, kv_value_bytes, kv_group_size, \
        v_bits, v_stride, v_value_bytes, \
        tg_id, lid, lsize, lane, sg, k_tile, v_tile)

[[kernel, max_total_threads_per_threadgroup(512)]]
void attention_decode_partial_gqa(ATTN_GQA_KERNEL_ARGS) { ATTN_GQA_CALL(8u); }

[[kernel, max_total_threads_per_threadgroup(512)]]
void attention_decode_partial_gqa_hd512(ATTN_GQA_KERNEL_ARGS) { ATTN_GQA_CALL(16u); }

// ============================================================================
// Barrier-free shared-KV SWA decode pass 1 (`attention_decode_partial_shared_swa`,
// gated behind `STOWAWAY_GEMMA4_FAST_SWA=1`).
//
// Targets Gemma 4's 25 sliding-window layers (`head_dim = 256`, `q_per_kv = 2`,
// `window = 1024`, optional ring buffer via `FC_ATTN_RING_CAP`). One 256-thread
// threadgroup (8 simdgroups) owns one `(kv_head, chunk)` pair and carries both
// query heads sharing that KV head in `half2` / `float2` registers. Each
// simdgroup walks every `simdgroups`-th key with zero threadgroup barriers
// inside the KV loop, loading K and V once for both query heads and mapping
// logical positions through `attn_ring_slot(p)`, then merges the 8 simdgroups
// once per head at the end into the same `(m_out, d_out, o_out)` layout read
// by `attention_decode_combine`.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(kAttnThreads)]]
void attention_decode_partial_shared_swa(
    device const half*  Q             [[buffer(0)]],
    device const uchar* K             [[buffer(1)]],
    device const uchar* V             [[buffer(2)]],
    device       float* m_out         [[buffer(3)]],
    device       float* d_out         [[buffer(4)]],
    device       float* o_out         [[buffer(5)]],
    constant     uint&  head_dim      [[buffer(6)]],
    constant     uint&  num_q_heads   [[buffer(7)]],
    constant     uint&  num_kv_heads  [[buffer(8)]],
    constant     uint&  seq_len       [[buffer(9)]],
    constant     uint&  kv_start      [[buffer(10)]],
    constant     uint&  chunk_len     [[buffer(11)]],
    constant     uint&  num_chunks    [[buffer(12)]],
    constant     float& scale         [[buffer(13)]],
    constant     uint&  kv_bits       [[buffer(14)]],
    constant     uint&  kv_stride     [[buffer(15)]],
    constant     uint&  kv_value_bytes [[buffer(16)]],
    constant     uint&  kv_group_size [[buffer(17)]],
    constant     uint&  v_bits        [[buffer(20)]],
    constant     uint&  v_stride      [[buffer(21)]],
    constant     uint&  v_value_bytes [[buffer(22)]],
    uint tg_id      [[threadgroup_position_in_grid]],
    uint lid        [[thread_position_in_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]],
    uint sg         [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    constexpr uint HD = kAttnSimdMaxHeadDim;
    constexpr uint DPL = kAttnSimdMaxDimsPerLane;
    constexpr uint HEADS = 2u;
    threadgroup float2 m_sg[kAttnMaxSimdGroups];
    threadgroup float2 d_sg[kAttnMaxSimdGroups];
    threadgroup float o_sg[kAttnMaxSimdGroups * kAttnSimdMaxHeadDim];

    const uint NKV = attn_fc_num_kv_heads(num_kv_heads);
    const uint NC = attn_fc_num_chunks(num_chunks);
    const uint kv_head = tg_id / NC;
    const uint chunk = tg_id % NC;
    const uint first_head = kv_head * HEADS;
    const uint p_start = kv_start + chunk * chunk_len;
    const uint p_end = min(p_start + chunk_len, seq_len);
    const uint d0 = lane * DPL;
    const float sc = attn_fc_scale(scale);

    half2 q_reg[DPL];
    float2 o_reg[DPL];
    device const half* q_row = Q + first_head * HD + d0;
    for (uint j = 0u; j < DPL; ++j) {
        q_reg[j] = half2(q_row[j], q_row[HD + j]);
        o_reg[j] = float2(0.0f);
    }
    float2 m_run = float2(-INFINITY);
    float2 d_run = float2(0.0f);

    const uint row_elems = NKV * HD;
    const uint flat0 = kv_head * HD + d0;
    const uint groups = (row_elems + kv_group_size - 1u) / kv_group_size;
    const uint grp = flat0 / kv_group_size;
    const bool k_fast8 = (kv_bits == 8u) && ((kv_group_size % DPL) == 0u);
    const bool v_fast8 = (v_bits == 8u) && ((kv_group_size % DPL) == 0u);
    const bool v_fast4 = (v_bits == 4u) && ((kv_group_size % DPL) == 0u);

    for (uint p = p_start + sg; p < p_end; p += simdgroups) {
        const uint phys_p = attn_ring_slot(p);
        float2 partial = float2(0.0f);
        if (k_fast8) {
            device const uchar* krow = K + phys_p * kv_stride;
            device const half* ks = reinterpret_cast<device const half*>(krow + kv_value_bytes);
            const float kscale = float(ks[grp]);
            const float kbias = float(ks[groups + grp]);
            for (uint j = 0u; j < DPL; ++j) {
                const float kval = float(krow[flat0 + j]) * kscale + kbias;
                partial = fma(float2(q_reg[j]), float2(kval), partial);
            }
        } else if (kv_bits == 16u) {
            device const half* kfp16 = reinterpret_cast<device const half*>(K)
                + phys_p * row_elems + flat0;
            for (uint j = 0u; j < DPL; ++j) {
                partial = fma(float2(q_reg[j]), float2(float(kfp16[j])), partial);
            }
        } else {
            for (uint j = 0u; j < DPL; ++j) {
                const float kval = attn_load_kv(K, phys_p, flat0 + j, row_elems,
                                                kv_bits, kv_stride, kv_value_bytes,
                                                kv_group_size);
                partial = fma(float2(q_reg[j]), float2(kval), partial);
            }
        }

        const float2 s = simd_sum(partial) * sc;
        const float2 m_new = max(m_run, s);
        const float2 alpha = select(float2(0.0f), fast::exp(m_run - m_new), m_run != float2(-INFINITY));
        const float2 p_exp = fast::exp(s - m_new);
        d_run = fma(d_run, alpha, p_exp);
        m_run = m_new;

        if (v_fast8) {
            device const uchar* vrow = V + phys_p * v_stride;
            device const half* vs = reinterpret_cast<device const half*>(vrow + v_value_bytes);
            const float vscale = float(vs[grp]);
            const float vbias = float(vs[groups + grp]);
            for (uint j = 0u; j < DPL; ++j) {
                const float vval = float(vrow[flat0 + j]) * vscale + vbias;
                o_reg[j] = fma(p_exp, float2(vval), o_reg[j] * alpha);
            }
        } else if (v_fast4) {
            device const uchar* vrow = V + phys_p * v_stride;
            device const half* vs = reinterpret_cast<device const half*>(vrow + v_value_bytes);
            const float vscale = float(vs[grp]);
            const float vbias = float(vs[groups + grp]);
            device const uchar* vpacked = vrow + (flat0 >> 1);
            for (uint j = 0u; j < DPL / 2u; ++j) {
                const uchar byte = vpacked[j];
                const float v_lo = float(byte & 0x0fu) * vscale + vbias;
                const float v_hi = float(byte >> 4u) * vscale + vbias;
                o_reg[2u * j] = fma(p_exp, float2(v_lo), o_reg[2u * j] * alpha);
                o_reg[2u * j + 1u] = fma(p_exp, float2(v_hi), o_reg[2u * j + 1u] * alpha);
            }
        } else if (v_bits == 16u) {
            device const half* vfp16 = reinterpret_cast<device const half*>(V)
                + phys_p * row_elems + flat0;
            for (uint j = 0u; j < DPL; ++j) {
                o_reg[j] = fma(p_exp, float2(float(vfp16[j])), o_reg[j] * alpha);
            }
        } else {
            for (uint j = 0u; j < DPL; ++j) {
                const float vval = attn_load_kv(V, phys_p, flat0 + j, row_elems,
                                                v_bits, v_stride, v_value_bytes,
                                                kv_group_size);
                o_reg[j] = fma(p_exp, float2(vval), o_reg[j] * alpha);
            }
        }
    }

    if (lane == 0u) { m_sg[sg] = m_run; d_sg[sg] = d_run; }

    for (uint h = 0u; h < HEADS; ++h) {
        for (uint j = 0u; j < DPL; ++j) { o_sg[sg * HD + d0 + j] = o_reg[j][h]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_g = -INFINITY;
        for (uint c = 0u; c < simdgroups; ++c) { m_g = max(m_g, m_sg[c][h]); }
        float d_g = 0.0f;
        float acc = 0.0f;
        if (m_g != -INFINITY) {
            for (uint c = 0u; c < simdgroups; ++c) {
                const float w = m_sg[c][h] != -INFINITY ? attn_softmax_exp(m_sg[c][h] - m_g) : 0.0f;
                d_g = fma(d_sg[c][h], w, d_g);
                acc = fma(o_sg[c * HD + lid], w, acc);
            }
        }
        const uint base = (first_head + h) * NC + chunk;
        o_out[base * HD + lid] = acc;
        if (lid == 0u) { m_out[base] = m_g; d_out[base] = d_g; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
